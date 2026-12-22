//! Exact translation of `jax/experimental/pallas/ops/tpu/paged_attention/quantization_utils.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "quantization_utils";
pub const MAX_INT8: f32 = 127.5;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
}

fn shape_size(shape: &[usize]) -> Result<usize, CoreIrError> {
    shape.iter().copied().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| overflow_error("quantized shape exceeds host limits"))
    })
}

/// A tensor quantized to `i8` with per-row scales along the trailing dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedTensor {
    pub weight: Vec<i8>,
    pub scales: Vec<f32>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizationContract {
    pub shape: Vec<usize>,
    pub rows: usize,
    pub last_dim: usize,
}

/// Validates the `QuantizedTensor(weight, scales)` shape contract.
pub fn validate_quantized_tensor_contract(
    weight_len: usize,
    scales_len: usize,
    shape: &[usize],
) -> Result<QuantizationContract, CoreIrError> {
    let last_dim = shape
        .last()
        .copied()
        .ok_or_else(|| value_error("quantization requires a non-scalar shape"))?;
    if shape_size(shape)? != weight_len {
        return Err(value_error("weight buffer length does not match shape"));
    }
    if last_dim == 0 {
        return Err(value_error("the trailing quantization dimension must be positive"));
    }
    let rows = weight_len / last_dim;
    if scales_len != rows {
        return Err(value_error("scale count does not match the input rows"));
    }
    Ok(QuantizationContract {
        shape: shape.to_vec(),
        rows,
        last_dim,
    })
}

/// Converts a float slice to `i8` with scale `h`.
pub fn to_int8(x: &[f32], h: f32) -> Vec<i8> {
    if h == 0.0 {
        return vec![0; x.len()];
    }
    let scale = MAX_INT8 / h;
    x.iter()
        .map(|&v| (v * scale).round_ties_even().clamp(-127.0, 127.0) as i8)
        .collect()
}

/// Converts an `i8` slice back to `f32` with scale `h`.
pub fn from_int8(x: &[i8], h: f32) -> Vec<f32> {
    let scale = h / MAX_INT8;
    x.iter().map(|&v| (v as f32) * scale).collect()
}

/// Computes per-row absolute maximum scales along the trailing dimension `last_dim`.
pub fn get_quantization_scales(x: &[f32], last_dim: usize) -> Result<Vec<f32>, CoreIrError> {
    if last_dim == 0 {
        return Err(value_error("the trailing quantization dimension must be positive"));
    }
    if !x.len().is_multiple_of(last_dim) {
        return Err(value_error(
            "the input buffer length must be divisible by the trailing dimension",
        ));
    }
    Ok(x
        .chunks(last_dim)
        .map(|row| row.iter().copied().map(f32::abs).fold(0.0_f32, f32::max))
        .collect())
}

/// Quantizes a row-major float array to an int8 [`QuantizedTensor`].
pub fn quantize_to_int8(x: &[f32], shape: &[usize]) -> Result<QuantizedTensor, CoreIrError> {
    let last_dim = shape
        .last()
        .copied()
        .ok_or_else(|| value_error("quantization requires a non-scalar shape"))?;
    if shape_size(shape)? != x.len() {
        return Err(value_error("input buffer length does not match shape"));
    }
    let scales = get_quantization_scales(x, last_dim)?;
    let mut weight = Vec::with_capacity(x.len());
    for (row, &h) in x.chunks(last_dim.max(1)).zip(scales.iter()) {
        weight.extend(to_int8(row, h));
    }
    Ok(QuantizedTensor {
        weight,
        scales,
        shape: shape.to_vec(),
    })
}

/// Unquantizes an int8 [`QuantizedTensor`] back to `f32`.
pub fn unquantize_from_int8(q: &QuantizedTensor) -> Result<Vec<f32>, CoreIrError> {
    let contract = validate_quantized_tensor_contract(q.weight.len(), q.scales.len(), &q.shape)?;
    let mut out = Vec::with_capacity(q.weight.len());
    for (row, &h) in q
        .weight
        .chunks(contract.last_dim)
        .zip(q.scales.iter())
    {
        out.extend(from_int8(row, h));
    }
    Ok(out)
}
