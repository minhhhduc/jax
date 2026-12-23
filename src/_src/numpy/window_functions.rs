//! Port of `jax/_src/numpy/window_functions.py`.
//!
//! Preserves the upstream mirrored-index trick so symmetric cosine windows
//! produce identical endpoints and exact odd-size midpoints.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::HostArray;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn vec_to_value(data: Vec<f64>) -> CoreIrValue {
    let out: Vec<f32> = data.into_iter().map(|v| v as f32).collect();
    Arc::new(HostArray::from_vec_f32(out)) as CoreIrValue
}

fn cospi(x: f64) -> f64 {
    (PI * x).cos()
}

fn mirrored_iota(m: usize) -> Vec<usize> {
    (0..m).map(|n| n.min(m - 1 - n)).collect()
}

fn validate_m(m: isize) -> Result<usize, CoreIrError> {
    if m < 0 {
        return Err(value_error(format!("window length M must be non-negative, got {m}")));
    }
    Ok(m as usize)
}

/// `jax.numpy.blackman`.
pub fn blackman(m: isize) -> Result<CoreIrValue, CoreIrError> {
    let m = validate_m(m)?;
    if m <= 1 {
        return Ok(vec_to_value(vec![1.0; m]));
    }
    let denom = (m - 1) as f64;
    let out = mirrored_iota(m)
        .into_iter()
        .map(|n| {
            let nf = n as f64;
            (0.42 + 0.08 * cospi(4.0 * nf / denom)) - 0.5 * cospi(2.0 * nf / denom)
        })
        .collect();
    Ok(vec_to_value(out))
}

/// `jax.numpy.bartlett`.
pub fn bartlett(m: isize) -> Result<CoreIrValue, CoreIrError> {
    let m = validate_m(m)?;
    if m <= 1 {
        return Ok(vec_to_value(vec![1.0; m]));
    }
    let denom = (m - 1) as f64;
    let mf = m as f64;
    let out = (0..m)
        .map(|n| 1.0 - (2.0 * n as f64 + 1.0 - mf).abs() / denom)
        .collect();
    Ok(vec_to_value(out))
}

/// `jax.numpy.hamming`.
pub fn hamming(m: isize) -> Result<CoreIrValue, CoreIrError> {
    let m = validate_m(m)?;
    if m <= 1 {
        return Ok(vec_to_value(vec![1.0; m]));
    }
    let denom = (m - 1) as f64;
    let out = mirrored_iota(m)
        .into_iter()
        .map(|n| 0.54 - 0.46 * cospi(2.0 * n as f64 / denom))
        .collect();
    Ok(vec_to_value(out))
}

/// `jax.numpy.hanning`.
pub fn hanning(m: isize) -> Result<CoreIrValue, CoreIrError> {
    let m = validate_m(m)?;
    if m <= 1 {
        return Ok(vec_to_value(vec![1.0; m]));
    }
    let denom = (m - 1) as f64;
    let out = mirrored_iota(m)
        .into_iter()
        .map(|n| 0.5 * (1.0 - cospi(2.0 * n as f64 / denom)))
        .collect();
    Ok(vec_to_value(out))
}

fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    so_special::bessel_i0e(ax) * ax.exp()
}

/// `jax.numpy.kaiser`.
pub fn kaiser(m: isize, beta: f64) -> Result<CoreIrValue, CoreIrError> {
    let m = validate_m(m)?;
    if m <= 1 {
        return Ok(vec_to_value(vec![1.0; m]));
    }
    let alpha = 0.5 * (m - 1) as f64;
    let denom = bessel_i0(beta);
    let out = (0..m)
        .map(|n| {
            let t = (n as f64 - alpha) / alpha;
            let inner = (1.0 - t * t).max(0.0).sqrt();
            bessel_i0(beta * inner) / denom
        })
        .collect();
    Ok(vec_to_value(out))
}
