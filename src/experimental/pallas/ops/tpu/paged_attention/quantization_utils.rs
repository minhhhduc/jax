//! Exact translation of `jax/experimental/pallas/ops/tpu/paged_attention/quantization_utils.py`.

pub const KERNEL_NAME: &str = "quantization_utils";
pub const MAX_INT8: f32 = 127.5;

/// A tensor quantized to `i8` with per-row scales along the trailing dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedTensor {
    pub weight: Vec<i8>,
    pub scales: Vec<f32>,
    pub shape: Vec<usize>,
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
pub fn get_quantization_scales(x: &[f32], last_dim: usize) -> Vec<f32> {
    if last_dim == 0 || x.is_empty() {
        return Vec::new();
    }
    x.chunks(last_dim)
        .map(|row| row.iter().copied().map(f32::abs).fold(0.0_f32, f32::max))
        .collect()
}

/// Quantizes a row-major float array to an int8 [`QuantizedTensor`].
pub fn quantize_to_int8(x: &[f32], shape: &[usize]) -> QuantizedTensor {
    let last_dim = shape.last().copied().unwrap_or(0);
    let scales = get_quantization_scales(x, last_dim);
    let mut weight = Vec::with_capacity(x.len());
    for (row, &h) in x.chunks(last_dim.max(1)).zip(scales.iter()) {
        weight.extend(to_int8(row, h));
    }
    QuantizedTensor {
        weight,
        scales,
        shape: shape.to_vec(),
    }
}

/// Unquantizes an int8 [`QuantizedTensor`] back to `f32`.
pub fn unquantize_from_int8(q: &QuantizedTensor) -> Vec<f32> {
    let last_dim = q.shape.last().copied().unwrap_or(0);
    let mut out = Vec::with_capacity(q.weight.len());
    for (row, &h) in q.weight.chunks(last_dim.max(1)).zip(q.scales.iter()) {
        out.extend(from_int8(row, h));
    }
    out
}
