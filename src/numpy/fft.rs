//! Port of `jax/_src/numpy/fft.py` (1-D FFT family over host arrays).

use std::sync::Arc;

use num_complex::Complex64;
use rustfft::FftPlanner;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn to_complex_vec(array: &HostArray) -> Vec<Complex64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(|n| match n {
            Num::C(re, im) => Complex64::new(re, im),
            other => Complex64::new(num_to_f64(other), 0.0),
        })
        .collect()
}

fn complex_array(values: Vec<Complex64>, dtype: DType) -> CoreIrValue {
    let out_dtype = match dtype {
        DType::Float64 | DType::Complex128 => DType::Complex128,
        _ => DType::Complex64,
    };
    let nums: Vec<Num> = values.into_iter().map(|c| Num::C(c.re, c.im)).collect();
    let len = nums.len();
    Arc::new(
        HostArray::from_storage(vec![len], nums_to_storage(&nums, out_dtype))
            .expect("fft result shape matches buffer"),
    ) as CoreIrValue
}

fn real_array(values: Vec<f64>, dtype: DType) -> CoreIrValue {
    let out_dtype = match dtype {
        DType::Float64 | DType::Complex128 => DType::Float64,
        _ => DType::Float32,
    };
    let nums: Vec<Num> = values.into_iter().map(Num::F).collect();
    let len = nums.len();
    Arc::new(
        HostArray::from_storage(vec![len], nums_to_storage(&nums, out_dtype))
            .expect("irfft result shape matches buffer"),
    ) as CoreIrValue
}

fn dft(input: &[Complex64], inverse: bool, norm: &str) -> Result<Vec<Complex64>, CoreIrError> {
    let n = input.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let scale = match (norm, inverse) {
        ("backward", false) | ("forward", true) => 1.0,
        ("backward", true) | ("forward", false) => 1.0 / n as f64,
        ("ortho", _) => 1.0 / (n as f64).sqrt(),
        (other, _) => {
            return Err(value_error(format!(
                "invalid norm {other:?}; expected 'backward', 'ortho', or 'forward'"
            )));
        }
    };
    let mut buf = input.to_vec();
    let mut planner = FftPlanner::<f64>::new();
    let fft = if inverse {
        planner.plan_fft_inverse(n)
    } else {
        planner.plan_fft_forward(n)
    };
    fft.process(&mut buf);
    if scale != 1.0 {
        for slot in &mut buf {
            *slot *= scale;
        }
    }
    Ok(buf)
}

fn resize_complex(mut input: Vec<Complex64>, n: Option<usize>) -> Vec<Complex64> {
    if let Some(target) = n {
        input.resize(target, Complex64::new(0.0, 0.0));
    }
    input
}

/// `jax.numpy.fft.fft` (1-D host array).
pub fn fft(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("jnp.fft.fft currently supports 1-D arrays"));
    }
    let data = resize_complex(to_complex_vec(h), n);
    Ok(complex_array(dft(&data, false, norm)?, h.dtype()))
}

/// `jax.numpy.fft.ifft` (1-D host array).
pub fn ifft(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("jnp.fft.ifft currently supports 1-D arrays"));
    }
    let data = resize_complex(to_complex_vec(h), n);
    Ok(complex_array(dft(&data, true, norm)?, h.dtype()))
}

/// `jax.numpy.fft.rfft` (1-D real host array).
pub fn rfft(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("jnp.fft.rfft currently supports 1-D arrays"));
    }
    let data = resize_complex(to_complex_vec(h), n);
    let len = data.len();
    let full = dft(&data, false, norm)?;
    let kept = if len == 0 { 0 } else { len / 2 + 1 };
    Ok(complex_array(full[..kept].to_vec(), h.dtype()))
}

/// `jax.numpy.fft.irfft` (1-D Hermitian-symmetric spectrum).
pub fn irfft(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("jnp.fft.irfft currently supports 1-D arrays"));
    }
    let half = to_complex_vec(h);
    if half.is_empty() {
        return Ok(real_array(Vec::new(), h.dtype()));
    }
    let out_len = n.unwrap_or(2 * (half.len() - 1));
    if out_len == 0 {
        return Ok(real_array(Vec::new(), h.dtype()));
    }
    let mut full = vec![Complex64::new(0.0, 0.0); out_len];
    let copy_len = half.len().min(out_len / 2 + 1);
    full[..copy_len].copy_from_slice(&half[..copy_len]);
    for k in 1..(out_len + 1) / 2 {
        if k < copy_len {
            full[out_len - k] = full[k].conj();
        }
    }
    let time = dft(&full, true, norm)?;
    Ok(real_array(time.into_iter().map(|c| c.re).collect(), h.dtype()))
}

/// `jax.numpy.fft.fftfreq`.
pub fn fftfreq(n: usize, d: f64) -> Vec<f64> {
    let val = 1.0 / (n as f64 * d);
    let mut out = Vec::with_capacity(n);
    let pos_end = (n + 1) / 2;
    for k in 0..pos_end {
        out.push(k as f64 * val);
    }
    let neg_start = -((n / 2) as isize);
    for k in neg_start..0 {
        out.push(k as f64 * val);
    }
    out
}

/// `jax.numpy.fft.rfftfreq`.
pub fn rfftfreq(n: usize, d: f64) -> Vec<f64> {
    let val = 1.0 / (n as f64 * d);
    (0..=(n / 2)).map(|k| k as f64 * val).collect()
}

fn rotate_1d(a: &CoreIrValue, shift: usize) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("fftshift/ifftshift currently support 1-D arrays"));
    }
    let mut nums = storage_to_nums(h.storage());
    let len = nums.len();
    if len > 0 {
        let s = shift % len;
        nums.rotate_right(s);
    }
    Ok(Arc::new(
        HostArray::from_storage(vec![len], nums_to_storage(&nums, h.dtype()))
            .expect("shift result shape matches buffer"),
    ) as CoreIrValue)
}

/// `jax.numpy.fft.fftshift` (1-D host array).
pub fn fftshift(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("fftshift currently supports 1-D arrays"));
    }
    let len = h.shape()[0];
    rotate_1d(a, len / 2)
}

/// `jax.numpy.fft.ifftshift` (1-D host array).
pub fn ifftshift(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    if h.shape().len() != 1 {
        return Err(value_error("ifftshift currently supports 1-D arrays"));
    }
    let len = h.shape()[0];
    rotate_1d(a, (len + 1) / 2)
}
