//! MLIR Triton dialect operation descriptors.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialectRegistration {
    pub namespace: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerType {
    pub element_type: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub element_type: String,
    pub encoding: Option<String>,
}

impl TensorType {
    pub fn scalar(element_type: impl Into<String>) -> Self {
        Self {
            shape: Vec::new(),
            element_type: element_type.into(),
            encoding: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Value {
    pub ty: TensorType,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TritonDialectError {
    AxisOutOfRange { axis: isize, rank: usize },
    FailedReduceEncodingInference,
}

impl fmt::Display for TritonDialectError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AxisOutOfRange { axis, rank } => {
                write!(formatter, "axis {axis} is out of range for rank {rank}")
            }
            Self::FailedReduceEncodingInference => {
                formatter.write_str("Failed to infer return type encoding for ReduceOp")
            }
        }
    }
}

impl std::error::Error for TritonDialectError {}

fn normalize_axis(axis: isize, rank: usize) -> Result<usize, TritonDialectError> {
    let normalized = if axis < 0 {
        rank as isize + axis
    } else {
        axis
    };
    if normalized < 0 || normalized >= rank as isize {
        return Err(TritonDialectError::AxisOutOfRange { axis, rank });
    }
    Ok(normalized as usize)
}

pub fn infer_reduce_op_return_types<F>(
    operands: &[Value],
    axis: isize,
    infer_encoding: F,
) -> Result<Vec<TensorType>, TritonDialectError>
where
    F: Fn(&str, usize) -> Option<String>,
{
    operands
        .iter()
        .map(|operand| {
            let axis = normalize_axis(axis, operand.ty.shape.len())?;
            let mut shape = operand.ty.shape.clone();
            shape.remove(axis);
            if shape.is_empty() {
                return Ok(TensorType::scalar(operand.ty.element_type.clone()));
            }
            let encoding = operand.ty.encoding.as_deref().and_then(|encoding| {
                infer_encoding(encoding, axis)
            });
            if operand.ty.encoding.is_some() && encoding.is_some() {
                return Err(TritonDialectError::FailedReduceEncodingInference);
            }
            Ok(TensorType {
                shape,
                element_type: operand.ty.element_type.clone(),
                encoding,
            })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReduceOp {
    pub return_types: Vec<TensorType>,
    pub operands: Vec<Value>,
    pub axis: isize,
}

impl ReduceOp {
    pub fn new(operands: &[Value], axis: isize) -> Result<Self, TritonDialectError> {
        Self::new_with_encoding_inference(operands, axis, |_, _| None)
    }

    pub fn new_with_encoding_inference<F>(
        operands: &[Value],
        axis: isize,
        infer_encoding: F,
    ) -> Result<Self, TritonDialectError>
    where
        F: Fn(&str, usize) -> Option<String>,
    {
        Ok(Self {
            return_types: infer_reduce_op_return_types(operands, axis, infer_encoding)?,
            operands: operands.to_vec(),
            axis,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanOp {
    pub return_types: Vec<TensorType>,
    pub operands: Vec<Value>,
    pub axis: isize,
    pub reverse: bool,
}

impl ScanOp {
    pub fn new(operands: &[Value], axis: isize, reverse: bool) -> Result<Self, TritonDialectError> {
        Ok(Self {
            return_types: operands.iter().map(|operand| operand.ty.clone()).collect(),
            operands: operands.to_vec(),
            axis,
            reverse,
        })
    }
}
