//! Port of `jax/example_libraries/stax.py` (minimal composable neural-network layers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Parameters for a [`dense_apply`] linear layer: `(weights, bias)` where
/// `weights` has row-major shape `[in_dim, out_dim]` and `bias` has length `out_dim`.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseParams {
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl DenseParams {
    /// Construct validated dense layer parameters.
    pub fn new(
        weights: Vec<f64>,
        bias: Vec<f64>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, CoreIrError> {
        if weights.len() != in_dim * out_dim {
            return Err(value_error("Dense weights length must equal in_dim * out_dim"));
        }
        if bias.len() != out_dim {
            return Err(value_error("Dense bias length must equal out_dim"));
        }
        Ok(Self {
            weights,
            bias,
            in_dim,
            out_dim,
        })
    }
}

/// Apply a dense affine layer `x @ W + b` to a 2-D row-major `[batch, in_dim]` input.
pub fn dense_apply(params: &DenseParams, inputs: &[f64], batch: usize) -> Result<Vec<f64>, CoreIrError> {
    if inputs.len() != batch * params.in_dim {
        return Err(value_error("Dense input length must equal batch * in_dim"));
    }
    let mut out = vec![0.0; batch * params.out_dim];
    for b in 0..batch {
        for o in 0..params.out_dim {
            let mut sum = params.bias[o];
            for i in 0..params.in_dim {
                sum += inputs[b * params.in_dim + i] * params.weights[i * params.out_dim + o];
            }
            out[b * params.out_dim + o] = sum;
        }
    }
    Ok(out)
}

/// Elementwise ReLU layer (`stax.Relu`).
pub fn relu(inputs: &[f64]) -> Vec<f64> {
    inputs.iter().map(|&v| v.max(0.0)).collect()
}

/// Elementwise sigmoid layer (`stax.Sigmoid`).
pub fn sigmoid(inputs: &[f64]) -> Vec<f64> {
    inputs
        .iter()
        .map(|&v| {
            if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let e = v.exp();
                e / (1.0 + e)
            }
        })
        .collect()
}

/// Elementwise tanh layer (`stax.Tanh`).
pub fn tanh(inputs: &[f64]) -> Vec<f64> {
    inputs.iter().map(|&v| v.tanh()).collect()
}

/// Stable `log_softmax` over a 1-D slice (`stax.LogSoftmax`).
pub fn log_softmax(inputs: &[f64]) -> Vec<f64> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let max_v = inputs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = inputs.iter().map(|&v| (v - max_v).exp()).sum::<f64>().ln() + max_v;
    inputs.iter().map(|&v| v - lse).collect()
}

/// Stable `softmax` over a 1-D slice (`stax.Softmax`).
pub fn softmax(inputs: &[f64]) -> Vec<f64> {
    log_softmax(inputs).into_iter().map(f64::exp).collect()
}

/// Layer normalization over a 1-D feature slice (`stax.LayerNorm`).
pub fn layer_norm(inputs: &[f64], eps: f64) -> Vec<f64> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let mean = inputs.iter().sum::<f64>() / inputs.len() as f64;
    let var = inputs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / inputs.len() as f64;
    let inv_std = 1.0 / (var + eps).sqrt();
    inputs.iter().map(|&x| (x - mean) * inv_std).collect()
}

/// 1-D max pooling with window size `window` and stride `stride`.
pub fn max_pool_1d(inputs: &[f64], window: usize, stride: usize) -> Vec<f64> {
    if window == 0 || stride == 0 || inputs.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start + window <= inputs.len() {
        let m = inputs[start..start + window]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        out.push(m);
        start += stride;
    }
    out
}

/// Average pooling in 1-D with window size `window` and stride `stride`.
pub fn avg_pool_1d(inputs: &[f64], window: usize, stride: usize) -> Vec<f64> {
    if window == 0 || stride == 0 || inputs.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start + window <= inputs.len() {
        let avg = inputs[start..start + window].iter().sum::<f64>() / window as f64;
        out.push(avg);
        start += stride;
    }
    out
}

/// Single-channel 2-D valid cross-correlation on row-major `[h, w]` input and `[kh, kw]` kernel.
pub fn conv2d_valid(
    input: &[f64],
    in_shape: (usize, usize),
    kernel: &[f64],
    k_shape: (usize, usize),
) -> Result<Vec<f64>, CoreIrError> {
    let (h, w) = in_shape;
    let (kh, kw) = k_shape;
    if input.len() != h * w || kernel.len() != kh * kw {
        return Err(value_error("input or kernel buffer length does not match shape"));
    }
    if kh == 0 || kw == 0 || kh > h || kw > w {
        return Err(value_error("invalid kernel dimensions for valid conv2d"));
    }
    use rayon::prelude::*;
    let oh = h - kh + 1;
    let ow = w - kw + 1;
    let rows: Vec<Vec<f64>> = (0..oh)
        .into_par_iter()
        .map(|r| {
            let mut row = vec![0.0; ow];
            for c in 0..ow {
                let mut sum = 0.0;
                for kr in 0..kh {
                    for kc in 0..kw {
                        sum += input[(r + kr) * w + (c + kc)] * kernel[kr * kw + kc];
                    }
                }
                row[c] = sum;
            }
            row
        })
        .collect();
    Ok(rows.into_iter().flatten().collect())
}

/// 2-D max pooling on row-major `[h, w]` input.
pub fn max_pool_2d(
    input: &[f64],
    in_shape: (usize, usize),
    window: (usize, usize),
    stride: (usize, usize),
) -> Vec<f64> {
    let (h, w) = in_shape;
    let (wh, ww) = window;
    let (sh, sw) = stride;
    if wh == 0 || ww == 0 || sh == 0 || sw == 0 || h < wh || w < ww || input.len() != h * w {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut r = 0;
    while r + wh <= h {
        let mut c = 0;
        while c + ww <= w {
            let mut m = f64::NEG_INFINITY;
            for kr in 0..wh {
                for kc in 0..ww {
                    m = m.max(input[(r + kr) * w + (c + kc)]);
                }
            }
            out.push(m);
            c += sw;
        }
        r += sh;
    }
    out
}

/// 2-D average pooling on row-major `[h, w]` input.
pub fn avg_pool_2d(
    input: &[f64],
    in_shape: (usize, usize),
    window: (usize, usize),
    stride: (usize, usize),
) -> Vec<f64> {
    let (h, w) = in_shape;
    let (wh, ww) = window;
    let (sh, sw) = stride;
    if wh == 0 || ww == 0 || sh == 0 || sw == 0 || h < wh || w < ww || input.len() != h * w {
        return Vec::new();
    }
    let area = (wh * ww) as f64;
    let mut out = Vec::new();
    let mut r = 0;
    while r + wh <= h {
        let mut c = 0;
        while c + ww <= w {
            let mut s = 0.0;
            for kr in 0..wh {
                for kc in 0..ww {
                    s += input[(r + kr) * w + (c + kc)];
                }
            }
            out.push(s / area);
            c += sw;
        }
        r += sh;
    }
    out
}

/// Numerically stable softmax cross-entropy loss `-sum(target * log_softmax(logits))`.
pub fn softmax_cross_entropy(logits: &[f64], targets: &[f64]) -> Result<f64, CoreIrError> {
    if logits.is_empty() || logits.len() != targets.len() {
        return Err(value_error("logits and targets must be non-empty and equal length"));
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max + logits.iter().map(|&x| (x - max).exp()).sum::<f64>().ln();
    Ok(-logits
        .iter()
        .zip(targets.iter())
        .map(|(&l, &t)| t * (l - lse))
        .sum::<f64>())
}

/// Numerically stable binary cross-entropy with logits.
pub fn binary_cross_entropy_with_logits(logits: &[f64], targets: &[f64]) -> Result<f64, CoreIrError> {
    if logits.is_empty() || logits.len() != targets.len() {
        return Err(value_error("logits and targets must be non-empty and equal length"));
    }
    let sum: f64 = logits
        .iter()
        .zip(targets.iter())
        .map(|(&x, &y)| x.max(0.0) - x * y + (-x.abs()).exp().ln_1p())
        .sum();
    Ok(sum / logits.len() as f64)
}
