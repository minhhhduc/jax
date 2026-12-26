//! Port of `jax/_src/scipy/signal.py` (1-D `convolve` and `correlate`).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, Num, num_to_f64, nums_to_storage, numpy_promote, python_shape, row_major_strides,
    storage_to_nums,
};
use crate::numpy::NumpyOperand;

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

fn convolve_1d_full(a: &[f64], v: &[f64]) -> Vec<f64> {
    let full_len = a.len() + v.len() - 1;
    if a.len() * v.len() >= 1024 {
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
    }
}

fn convolve_nd(
    in1: &CoreIrValue,
    in2: &CoreIrValue,
    mode: &str,
    flip_in2: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(mode, "full" | "same" | "valid") {
        return Err(value_error("mode must be one of ['full', 'same', 'valid']"));
    }
    let a_host = host(in1)?;
    let b_host = host(in2)?;
    let a_shape = a_host.shape();
    let b_shape = b_host.shape();
    if a_shape.len() != b_shape.len() {
        return Err(value_error(
            "in1 and in2 must have the same number of dimensions",
        ));
    }
    if a_host.size() == 0 || b_host.size() == 0 {
        return Err(value_error(format!(
            "zero-size arrays not supported in convolutions, got shapes {} and {}.",
            python_shape(a_shape),
            python_shape(b_shape),
        )));
    }
    let no_swap = a_shape.iter().zip(b_shape).all(|(&s1, &s2)| s1 >= s2);
    let swap = a_shape.iter().zip(b_shape).all(|(&s1, &s2)| s1 <= s2);
    if mode == "valid" && !(no_swap || swap) {
        return Err(value_error(
            "One input must be smaller than the other in every dimension.",
        ));
    }
    let out_dtype =
        numpy_promote(a_host.dtype(), b_host.dtype()).map_err(|e| value_error(e.to_string()))?;
    let dtype = if matches!(out_dtype, DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    let a_vals = to_f64_vec(a_host);
    let mut b_vals = to_f64_vec(b_host);
    if flip_in2 {
        b_vals.reverse();
    }
    let ndim = a_shape.len();
    let full_shape: Vec<usize> = a_shape
        .iter()
        .zip(b_shape)
        .map(|(&s1, &s2)| s1 + s2 - 1)
        .collect();
    let full = if ndim == 1 {
        convolve_1d_full(&a_vals, &b_vals)
    } else {
        let a_strides = row_major_strides(a_shape);
        let b_strides = row_major_strides(b_shape);
        let f_strides = row_major_strides(&full_shape);
        let mut buf = vec![0.0; full_shape.iter().product()];
        let mut a_coord = vec![0usize; ndim];
        let mut b_coord = vec![0usize; ndim];
        for (ai, &av) in a_vals.iter().enumerate() {
            let mut rem = ai;
            for d in 0..ndim {
                a_coord[d] = rem / a_strides[d];
                rem %= a_strides[d];
            }
            for (bi, &bv) in b_vals.iter().enumerate() {
                let mut rem = bi;
                let mut fi = 0usize;
                for d in 0..ndim {
                    b_coord[d] = rem / b_strides[d];
                    rem %= b_strides[d];
                    fi += (a_coord[d] + b_coord[d]) * f_strides[d];
                }
                buf[fi] += av * bv;
            }
        }
        buf
    };
    let (out_shape, start): (Vec<usize>, Vec<usize>) = match mode {
        "full" => (full_shape.clone(), vec![0; ndim]),
        "same" => (
            a_shape.to_vec(),
            b_shape.iter().map(|&s2| (s2 - 1) / 2).collect(),
        ),
        "valid" => (
            a_shape
                .iter()
                .zip(b_shape)
                .map(|(&s1, &s2)| s1.max(s2) - s1.min(s2) + 1)
                .collect(),
            a_shape
                .iter()
                .zip(b_shape)
                .map(|(&s1, &s2)| s1.min(s2) - 1)
                .collect(),
        ),
        _ => unreachable!("mode validated above"),
    };
    let values = if mode == "full" {
        full
    } else {
        let f_strides = row_major_strides(&full_shape);
        let o_strides = row_major_strides(&out_shape);
        let out_size: usize = out_shape.iter().product();
        let mut out = Vec::with_capacity(out_size);
        for oi in 0..out_size {
            let mut rem = oi;
            let mut fi = 0usize;
            for d in 0..ndim {
                let c = rem / o_strides[d];
                rem %= o_strides[d];
                fi += (start[d] + c) * f_strides[d];
            }
            out.push(full[fi]);
        }
        out
    };
    let nums: Vec<Num> = values.into_iter().map(Num::F).collect();
    Ok(Arc::new(
        HostArray::from_storage(out_shape, nums_to_storage(&nums, dtype))
            .expect("convolve result shape matches buffer"),
    ) as CoreIrValue)
}

/// `jax.scipy.signal.convolve` (N-D host arrays).
pub fn convolve<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    in1: &A,
    in2: &B,
    mode: &str,
) -> A::Output {
    A::finish((|| convolve_nd(&in1.core_value()?, &in2.core_value()?, mode, false))())
}

/// `jax.scipy.signal.correlate` (N-D host arrays).
pub fn correlate<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    in1: &A,
    in2: &B,
    mode: &str,
) -> A::Output {
    A::finish((|| convolve_nd(&in1.core_value()?, &in2.core_value()?, mode, true))())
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
