//! Python-free frontend contract for `examples/onnx2xla.py`.

use std::collections::HashMap;

use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use ndarray::{ArrayD, IxDyn};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Clone, Debug, PartialEq)]
pub struct OnnxTensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl OnnxTensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, CoreIrError> {
        let size = shape.iter().copied().try_fold(1usize, |size, dim| size.checked_mul(dim));
        if size != Some(data.len()) {
            return Err(value_error("ONNX tensor data does not match its shape"));
        }
        Ok(Self { data, shape })
    }

    fn array(&self) -> Result<ArrayD<f32>, CoreIrError> {
        ArrayD::from_shape_vec(IxDyn(&self.shape), self.data.clone())
            .map_err(|_| value_error("ONNX tensor cannot be reshaped"))
    }

    fn from_array(array: ArrayD<f32>) -> Self {
        Self {
            shape: array.shape().to_vec(),
            data: array.into_raw_vec_and_offset().0,
        }
    }
}

pub fn asarray(tensor: &OnnxTensor) -> OnnxTensor {
    tensor.clone()
}

#[derive(Clone, Debug, PartialEq)]
pub enum OnnxAttribute {
    Float(f32),
    Int(i64),
    String(Vec<u8>),
    Tensor(OnnxTensor),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<Vec<u8>>),
    Tensors(Vec<OnnxTensor>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum OnnxOp {
    Add { axis: Option<isize>, broadcast: bool },
    Constant(OnnxTensor),
    Conv {
        group: usize,
        kernel_shape: Option<Vec<usize>>,
        pads: Option<Vec<usize>>,
        strides: Option<Vec<usize>>,
        dilations: Option<Vec<usize>>,
        auto_pad: Option<Vec<u8>>,
    },
    MaxPool { kernel_shape: Vec<usize>, pads: Option<Vec<usize>>, strides: Option<Vec<usize>> },
    MatMul,
    Relu,
    Reshape(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct OnnxNode {
    pub op: OnnxOp,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OnnxGraph {
    pub inputs: Vec<String>,
    pub initializers: HashMap<String, OnnxTensor>,
    pub nodes: Vec<OnnxNode>,
    pub outputs: Vec<String>,
}

pub const ONNX_OPS: &[&str] = &["Add", "Constant", "Conv", "MaxPool", "MatMul", "Relu", "Reshape"];

pub fn onnx_add(
    a: &OnnxTensor,
    b: &OnnxTensor,
    axis: Option<isize>,
    broadcast: bool,
) -> Result<OnnxTensor, CoreIrError> {
    let left = a.array()?;
    let right = b.array()?;
    if !broadcast {
        if left.shape() != right.shape() {
            return Err(value_error("ONNX Add operands must have equal shapes"));
        }
        return Ok(OnnxTensor::from_array(&left + &right));
    }
    if right.ndim() > left.ndim() {
        return Err(value_error("ONNX Add cannot broadcast a higher-rank operand"));
    }
    let default_axis = left.ndim() as isize - right.ndim() as isize;
    let axis = axis.unwrap_or(default_axis);
    if axis < -(left.ndim() as isize) || axis >= left.ndim() as isize {
        return Err(value_error("ONNX Add axis is outside the input rank"));
    }
    let axis = if axis < 0 { axis + left.ndim() as isize } else { axis } as usize;
    if axis + right.ndim() > left.ndim() {
        return Err(value_error("ONNX Add axis is outside the input rank"));
    }
    let mut shape = vec![1; left.ndim()];
    for (offset, &dim) in right.shape().iter().enumerate() {
        shape[axis + offset] = dim;
        if dim != left.shape()[axis + offset] {
            return Err(value_error("ONNX Add operands have incompatible broadcast shapes"));
        }
    }
    let right = right
        .into_shape_with_order(IxDyn(&shape))
        .map_err(|_| value_error("ONNX Add broadcast shape is invalid"))?;
    let right = right
        .broadcast(left.raw_dim())
        .ok_or_else(|| value_error("ONNX Add broadcast failed"))?;
    Ok(OnnxTensor::from_array(&left + &right))
}

pub fn onnx_maxpool(
    x: &OnnxTensor,
    kernel_shape: &[usize],
    _pads: Option<&[usize]>,
    strides: Option<&[usize]>,
) -> Result<OnnxTensor, CoreIrError> {
    if kernel_shape.len() != 2 || x.shape.len() < 2 {
        return Err(value_error("ONNX MaxPool contract currently requires two spatial dimensions"));
    }
    let default_strides = [1, 1];
    let strides = strides.unwrap_or(&default_strides);
    if strides.len() != 2 || strides.iter().any(|&stride| stride == 0) {
        return Err(value_error("ONNX MaxPool strides must have two positive dimensions"));
    }
    let height = x.shape[x.shape.len() - 2];
    let width = x.shape[x.shape.len() - 1];
    let (kh, kw) = (kernel_shape[0], kernel_shape[1]);
    if kh == 0 || kw == 0 || kh > height || kw > width {
        return Err(value_error("ONNX MaxPool kernel is larger than its input"));
    }
    let oh = (height - kh) / strides[0] + 1;
    let ow = (width - kw) / strides[1] + 1;
    let outer = x.data.len() / (height * width);
    let mut out = Vec::with_capacity(outer * oh * ow);
    for batch in 0..outer {
        let base = batch * height * width;
        for row in 0..oh {
            for col in 0..ow {
                let mut value = f32::NEG_INFINITY;
                for kr in 0..kh {
                    for kc in 0..kw {
                        value = value.max(x.data[base + (row * strides[0] + kr) * width + col * strides[1] + kc]);
                    }
                }
                out.push(value);
            }
        }
    }
    let mut shape = x.shape[..x.shape.len() - 2].to_vec();
    shape.extend([oh, ow]);
    OnnxTensor::new(out, shape)
}

pub fn onnx_conv_descriptor(
    input_rank: usize,
    weight_shape: &[usize],
    group: usize,
    kernel_shape: Option<&[usize]>,
    strides: Option<&[usize]>,
    dilations: Option<&[usize]>,
) -> Result<usize, CoreIrError> {
    if group != 1 || input_rank < 3 || weight_shape.len() != input_rank {
        return Err(value_error("ONNX Conv supports only a single group with matching ranks"));
    }
    let spatial = input_rank - 2;
    for dims in [kernel_shape, strides, dilations].into_iter().flatten() {
        if dims.len() != spatial || dims.contains(&0) {
            return Err(value_error("ONNX Conv spatial attributes have the wrong shape"));
        }
    }
    Ok(spatial)
}

pub fn onnx_conv(
    x: &OnnxTensor,
    w: &OnnxTensor,
    b: &OnnxTensor,
    group: usize,
    kernel_shape: Option<&[usize]>,
    strides: Option<&[usize]>,
    dilations: Option<&[usize]>,
) -> Result<OnnxTensor, CoreIrError> {
    onnx_conv_descriptor(x.shape.len(), &w.shape, group, kernel_shape, strides, dilations)?;
    if b.data.is_empty() {
        return Err(value_error("ONNX Conv bias must not be empty"));
    }
    Err(CoreIrError::NotImplemented { method: "onnx_conv native lowering" })
}

fn execute_node(node: &OnnxNode, values: &HashMap<String, OnnxTensor>) -> Result<Vec<OnnxTensor>, CoreIrError> {
    let input = |index: usize| {
        node.inputs
            .get(index)
            .and_then(|name| values.get(name))
            .ok_or_else(|| value_error("ONNX node references a missing value"))
    };
    match &node.op {
        OnnxOp::Add { axis, broadcast } => Ok(vec![onnx_add(input(0)?, input(1)?, *axis, *broadcast)?]),
        OnnxOp::Constant(value) => Ok(vec![value.clone()]),
        OnnxOp::Conv { group, kernel_shape, strides, dilations, .. } => Ok(vec![onnx_conv(
            input(0)?, input(1)?, input(2)?, *group,
            kernel_shape.as_deref(), strides.as_deref(), dilations.as_deref(),
        )?]),
        OnnxOp::MaxPool { kernel_shape, pads, strides } => Ok(vec![onnx_maxpool(
            input(0)?, kernel_shape, pads.as_deref(), strides.as_deref(),
        )?]),
        OnnxOp::MatMul => {
            let left = input(0)?.array()?;
            let right = input(1)?.array()?;
            if left.ndim() != 2 || right.ndim() != 2 || left.shape()[1] != right.shape()[0] {
                return Err(value_error("ONNX MatMul requires compatible two-dimensional tensors"));
            }
            let left = left.into_dimensionality::<ndarray::Ix2>().unwrap();
            let right = right.into_dimensionality::<ndarray::Ix2>().unwrap();
            Ok(vec![OnnxTensor::from_array(left.dot(&right).into_dyn())])
        }
        OnnxOp::Relu => Ok(vec![OnnxTensor::new(
            input(0)?.data.iter().map(|&value| value.max(0.0)).collect(),
            input(0)?.shape.clone(),
        )?]),
        OnnxOp::Reshape(shape) => {
            let value = input(0)?;
            OnnxTensor::new(value.data.clone(), shape.clone()).map(|value| vec![value])
        }
    }
}

pub fn interpret_onnx(graph: &OnnxGraph, args: &[OnnxTensor]) -> Result<Vec<OnnxTensor>, CoreIrError> {
    if graph.inputs.len() != args.len() {
        return Err(value_error("ONNX graph inputs and arguments have different lengths"));
    }
    let mut values = graph.initializers.clone();
    values.extend(graph.inputs.iter().cloned().zip(args.iter().cloned()));
    for node in &graph.nodes {
        let outputs = execute_node(node, &values)?;
        if outputs.len() != node.outputs.len() {
            return Err(value_error("ONNX node output count does not match its contract"));
        }
        values.extend(node.outputs.iter().cloned().zip(outputs));
    }
    graph
        .outputs
        .iter()
        .map(|name| values.get(name).cloned().ok_or_else(|| value_error("ONNX graph output is missing")))
        .collect()
}

fn main() {
    println!("onnx2xla: supported frontend ops={ONNX_OPS:?}; native Conv lowering remains external");
}
