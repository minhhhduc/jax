//! Contract helpers for the documented Hijax value types.

use ndarray::{Array1, Array2, Axis};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedArray {
    pub qvalue: Vec<i8>,
    pub scale: Vec<f32>,
    pub shape: Vec<usize>,
}

impl QuantizedArray {
    pub fn dequantize(&self) -> Vec<f32> {
        let width = self.shape.last().copied().unwrap_or(1);
        self.qvalue
            .iter()
            .enumerate()
            .map(|(index, &value)| value as f32 * self.scale[index / width])
            .collect()
    }
}

pub fn quantize(values: &[f32], shape: &[usize]) -> Result<QuantizedArray, CoreIrError> {
    let width = shape.last().copied().ok_or_else(|| value_error("QArray shape must have a trailing axis"))?;
    let size = shape.iter().copied().try_fold(1usize, |size, dim| size.checked_mul(dim));
    if width == 0 || size != Some(values.len()) {
        return Err(value_error("QArray values do not match their shape"));
    }
    let mut qvalue = Vec::with_capacity(values.len());
    let mut scale = Vec::with_capacity(values.len() / width);
    for row in values.chunks_exact(width) {
        let max_abs = row.iter().map(|value| value.abs()).fold(0.0_f32, f32::max);
        let row_scale = max_abs / 127.0;
        scale.push(row_scale);
        qvalue.extend(row.iter().map(|&value| {
            if row_scale == 0.0 {
                0
            } else {
                (value / row_scale).round().clamp(-128.0, 127.0) as i8
            }
        }));
    }
    Ok(QuantizedArray { qvalue, scale, shape: shape.to_vec() })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedType {
    pub shape: Vec<usize>,
    pub sharding: Vec<Option<String>>,
}

impl QuantizedType {
    pub fn new(shape: &[usize], sharding: Vec<Option<String>>) -> Result<Self, CoreIrError> {
        if shape.is_empty() || shape.len() != sharding.len() {
            return Err(value_error("QArray shape and sharding must have the same nonzero rank"));
        }
        Ok(Self { shape: shape.to_vec(), sharding })
    }

    pub fn lowering_shapes(&self) -> (Vec<usize>, Vec<usize>) {
        (self.shape.clone(), self.shape[..self.shape.len() - 1].to_vec())
    }

    pub fn tangent_shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    pub fn str_short(&self) -> String {
        let dims = self.shape.iter().zip(&self.sharding).map(|(dim, axis)| match axis {
            Some(axis) => format!("{dim}@{axis}"),
            None => dim.to_string(),
        }).collect::<Vec<_>>().join(",");
        format!("q8[{dims}]")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rank1 {
    pub col: Vec<f32>,
    pub row: Vec<f32>,
}

impl Rank1 {
    pub fn shape(&self) -> (usize, usize) {
        (self.col.len(), self.row.len())
    }
}

pub fn outer(col: &[f32], row: &[f32]) -> Result<Rank1, CoreIrError> {
    if col.is_empty() || row.is_empty() {
        return Err(value_error("rank-1 factors must be non-empty"));
    }
    Ok(Rank1 { col: col.to_vec(), row: row.to_vec() })
}

pub fn matmul_rank1(
    x: &[f32],
    x_shape: (usize, usize),
    rank1: &Rank1,
) -> Result<Vec<f32>, CoreIrError> {
    if x.len() != x_shape.0 * x_shape.1 || x_shape.1 != rank1.col.len() {
        return Err(value_error("rank-1 matmul operand shapes do not match"));
    }
    let x = Array2::from_shape_vec(x_shape, x.to_vec()).map_err(|_| value_error("invalid rank-1 matmul input"))?;
    let col = Array1::from_vec(rank1.col.clone());
    let row = Array1::from_vec(rank1.row.clone());
    let projected = x.dot(&col).insert_axis(Axis(1));
    Ok(projected.dot(&row.insert_axis(Axis(0))).into_raw_vec_and_offset().0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TupleType {
    pub types: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HiTuple {
    pub elements: Vec<String>,
}

pub fn make_tuple(elements: impl IntoIterator<Item = impl Into<String>>) -> HiTuple {
    HiTuple { elements: elements.into_iter().map(Into::into).collect() }
}

pub fn tuple_type(types: impl IntoIterator<Item = impl Into<String>>) -> TupleType {
    TupleType { types: types.into_iter().map(Into::into).collect() }
}

pub fn get_tuple_element(tuple: &HiTuple, index: usize) -> Result<&str, CoreIrError> {
    tuple.elements.get(index).map(String::as_str).ok_or_else(|| value_error(format!("tuple index {index} is out of bounds")))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivativeRuleContract {
    pub name: String,
    pub input_count: usize,
    pub has_vjp: bool,
    pub has_jvp: bool,
    pub has_batch: bool,
    pub residual_count: usize,
}

impl DerivativeRuleContract {
    pub fn new(
        name: impl Into<String>,
        input_count: usize,
        has_vjp: bool,
        has_jvp: bool,
        has_batch: bool,
        residual_count: usize,
    ) -> Result<Self, CoreIrError> {
        if input_count == 0 || (!has_vjp && !has_jvp && !has_batch) {
            return Err(value_error("Hijax derivative rule must declare inputs and a transform rule"));
        }
        Ok(Self { name: name.into(), input_count, has_vjp, has_jvp, has_batch, residual_count })
    }
}

pub fn sin_times_y(x: f64, y: f64) -> f64 {
    x.sin() * y
}

pub fn sin_times_y_jvp(x: f64, y: f64, x_dot: f64, y_dot: f64) -> f64 {
    x.cos() * x_dot * y + x.sin() * y_dot
}

pub fn sin_times_y_vjp(x: f64, y: f64, cotangent: f64) -> (f64, f64) {
    (x.cos() * cotangent * y, x.sin() * cotangent)
}

pub fn stable_log1pexp(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

pub fn stable_log1pexp_derivative(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

pub fn positive_function_derivative(x: f64) -> Result<f64, CoreIrError> {
    if x < 0.0 {
        return Err(value_error("positive-domain derivative received a negative value"));
    }
    let root = x.sqrt();
    Ok((root + 2.0) / (2.0 * (root + 1.0).powi(2)))
}

pub fn clip_gradient(gradient: f64, lower: f64, upper: f64) -> Result<f64, CoreIrError> {
    if lower > upper {
        return Err(value_error("clip_gradient lower bound must not exceed upper bound"));
    }
    Ok(gradient.clamp(lower, upper))
}

pub fn fixed_point<F>(function: F, parameter: f64, mut guess: f64, max_steps: usize) -> Result<f64, CoreIrError>
where
    F: Fn(f64, f64) -> f64,
{
    for _ in 0..max_steps {
        let next = function(parameter, guess);
        if (guess - next).abs() <= 1e-6 {
            return Ok(next);
        }
        guess = next;
    }
    Err(value_error("fixed_point did not converge"))
}

pub fn newton_sqrt(value: f64) -> Result<f64, CoreIrError> {
    if value <= 0.0 {
        return Err(value_error("newton_sqrt requires a positive value"));
    }
    fixed_point(|a, x| 0.5 * (x + a / x), value, value, 64)
}
