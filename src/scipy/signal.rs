//! Port of `jax/_src/scipy/signal.py` (1-D `convolve` and `correlate`).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, Num, num_to_f64, nums_to_storage, numpy_promote, storage_to_nums,
};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn to_f64_vec(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn convolve_1d(a: &[f64], v: &[f64], mode: &str) -> Result<Vec<f64>, CoreIrError> {
    if a.is_empty() || v.is_empty() {
        return Err(value_error("inputs to convolve/correlate must be non-empty"));
    }
    let full_len = a.len() + v.len() - 1;
    let full = if a.len() * v.len() >= 1024 {
        use num_complex::Complex64;
        use rustfft::FftPlanner;

        let fft_len = full_len.next_power_of_two();
        let mut fa = vec![Complex64::new(0.0, 0.0); fft_len];
        let mut fv = vec![Complex64::new(0.0, 0.0); fft_len];
        for (i, &ai) in a.iter().enumerate() {
            fa[i].re = ai;
        }
        for (j, &vj) in v.iter().enumerate() {
            fv[j].re = vj;
        }
        let mut planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(fft_len);
        fwd.process(&mut fa);
        fwd.process(&mut fv);
        for (ai, vj) in fa.iter_mut().zip(fv.iter()) {
            *ai *= *vj;
        }
        planner.plan_fft_inverse(fft_len).process(&mut fa);
        let inv_n = 1.0 / fft_len as f64;
        fa.into_iter().take(full_len).map(|c| c.re * inv_n).collect()
    } else {
        let mut buf = vec![0.0; full_len];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &vj) in v.iter().enumerate() {
                buf[i + j] += ai * vj;
            }
        }
        buf
    };
    match mode {
        "full" => Ok(full),
        "same" => {
            let target = a.len().max(v.len());
            let start = (full_len - target) / 2;
            Ok(full[start..start + target].to_vec())
        }
        "valid" => {
            let target = a.len().max(v.len()) - a.len().min(v.len()) + 1;
            let start = a.len().min(v.len()) - 1;
            Ok(full[start..start + target].to_vec())
        }
        other => Err(value_error(format!(
            "unsupported mode {other:?}; expected 'full', 'same', or 'valid'"
        ))),
    }
}

/// `jax.scipy.signal.convolve` (1-D host arrays).
pub fn convolve(
    in1: &CoreIrValue,
    in2: &CoreIrValue,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let a_host = host(in1)?;
    let b_host = host(in2)?;
    if a_host.shape().len() != 1 || b_host.shape().len() != 1 {
        return Err(value_error("scipy.signal.convolve currently supports 1-D arrays"));
    }
    let out_dtype = numpy_promote(a_host.dtype(), b_host.dtype())
        .map_err(|e| value_error(e.to_string()))?;
    let dtype = if matches!(out_dtype, DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    let values = convolve_1d(&to_f64_vec(a_host), &to_f64_vec(b_host), mode)?;
    let nums: Vec<Num> = values.into_iter().map(Num::F).collect();
    let len = nums.len();
    Ok(Arc::new(
        HostArray::from_storage(vec![len], nums_to_storage(&nums, dtype))
            .expect("convolve result shape matches buffer"),
    ) as CoreIrValue)
}

/// `jax.scipy.signal.correlate` (1-D host arrays).
pub fn correlate(
    in1: &CoreIrValue,
    in2: &CoreIrValue,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let a_host = host(in1)?;
    let b_host = host(in2)?;
    if a_host.shape().len() != 1 || b_host.shape().len() != 1 {
        return Err(value_error("scipy.signal.correlate currently supports 1-D arrays"));
    }
    let out_dtype = numpy_promote(a_host.dtype(), b_host.dtype())
        .map_err(|e| value_error(e.to_string()))?;
    let dtype = if matches!(out_dtype, DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    let mut b_rev = to_f64_vec(b_host);
    b_rev.reverse();
    let values = convolve_1d(&to_f64_vec(a_host), &b_rev, mode)?;
    let nums: Vec<Num> = values.into_iter().map(Num::F).collect();
    let len = nums.len();
    Ok(Arc::new(
        HostArray::from_storage(vec![len], nums_to_storage(&nums, dtype))
            .expect("correlate result shape matches buffer"),
    ) as CoreIrValue)
}

/// Linearly detrends a 1-D slice by subtracting its ordinary least-squares line.
pub fn detrend_linear(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n <= 1 {
        return vec![0.0; n];
    }
    let nf = n as f64;
    let mean_x = 0.5 * (nf - 1.0);
    let mean_y = y.iter().sum::<f64>() / nf;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let dx = i as f64 - mean_x;
        num += dx * (yi - mean_y);
        den += dx * dx;
    }
    let slope = if den == 0.0 { 0.0 } else { num / den };
    let intercept = mean_y - slope * mean_x;
    y.iter()
        .enumerate()
        .map(|(i, &yi)| yi - (intercept + slope * i as f64))
        .collect()
}

/// Symmetric Hann window of length `m`.
pub fn hann_window(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / denom).cos())
        .collect()
}

/// Symmetric Hamming window of length `m`.
pub fn hamming_window(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|n| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / denom).cos())
        .collect()
}

/// Symmetric Blackman window of length `m`.
pub fn blackman_window(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|n| {
            let t = 2.0 * std::f64::consts::PI * n as f64 / denom;
            0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos()
        })
        .collect()
}
