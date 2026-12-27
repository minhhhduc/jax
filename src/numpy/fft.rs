//! Port of `jax/_src/numpy/fft.py` (1-D FFT family over host arrays).

use std::sync::Arc;

use num_complex::Complex64;
use rustfft::FftPlanner;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};

fn last_dim(value: &CoreIrValue) -> Option<usize> {
    crate::_src::lax::eval::host_shape(value).ok()?.last().copied()
}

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

fn complex_array_shaped(values: Vec<Complex64>, shape: Vec<usize>, dtype: DType) -> CoreIrValue {
    let out_dtype = match dtype {
        DType::Float64 | DType::Complex128 => DType::Complex128,
        _ => DType::Complex64,
    };
    let nums: Vec<Num> = values.into_iter().map(|c| Num::C(c.re, c.im)).collect();
    Arc::new(
        HostArray::from_storage(shape, nums_to_storage(&nums, out_dtype))
            .expect("fft result shape matches buffer"),
    ) as CoreIrValue
}

fn real_array_shaped(values: Vec<f64>, shape: Vec<usize>, dtype: DType) -> CoreIrValue {
    let out_dtype = match dtype {
        DType::Float64 | DType::Complex128 => DType::Float64,
        _ => DType::Float32,
    };
    let nums: Vec<Num> = values.into_iter().map(Num::F).collect();
    Arc::new(
        HostArray::from_storage(shape, nums_to_storage(&nums, out_dtype))
            .expect("irfft result shape matches buffer"),
    ) as CoreIrValue
}

fn check_length(n: Option<usize>) -> Result<(), CoreIrError> {
    if n == Some(0) {
        return Err(value_error("Shape should be positive."));
    }
    Ok(())
}

fn dft(input: &[Complex64], inverse: bool, norm: &str) -> Result<Vec<Complex64>, CoreIrError> {
    let n = input.len();
    let scale = match (norm, inverse) {
        ("backward", false) | ("forward", true) => 1.0,
        ("backward", true) | ("forward", false) => {
            if n == 0 {
                1.0
            } else {
                1.0 / n as f64
            }
        }
        ("ortho", _) => {
            if n == 0 {
                1.0
            } else {
                1.0 / (n as f64).sqrt()
            }
        }
        (other, _) => {
            return Err(value_error(format!(
                "Invalid norm value {other}; should be \"backward\",\"ortho\" or \"forward\"."
            )));
        }
    };
    if n == 0 {
        return Ok(Vec::new());
    }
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

fn fft_batched(
    h: &HostArray,
    n: Option<usize>,
    inverse: bool,
    norm: &str,
) -> Result<CoreIrValue, CoreIrError> {
    check_length(n)?;
    let shape = h.shape();
    if shape.is_empty() {
        return Err(value_error("FFT requires at least 1-D input"));
    }
    let last = shape[shape.len() - 1];
    let target = n.unwrap_or(last);
    if target == 0 {
        return Err(value_error("Shape should be positive."));
    }
    let batch: usize = shape[..shape.len() - 1].iter().product();
    let data = to_complex_vec(h);
    let mut out = Vec::with_capacity(batch * target);
    for row in 0..batch {
        let slice = data[row * last..(row + 1) * last].to_vec();
        let resized = resize_complex(slice, Some(target));
        out.extend(dft(&resized, inverse, norm)?);
    }
    let mut out_shape = shape[..shape.len() - 1].to_vec();
    out_shape.push(target);
    Ok(complex_array_shaped(out, out_shape, h.dtype()))
}

/// `jax.numpy.fft.fft` (along the last axis).
fn fft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if true {
        if norm != "backward" {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("fft norm '{norm}' is not yet lowered"),
            )));
        }
        let lengths = vec![n.unwrap_or_else(|| last_dim(a).unwrap_or(0))];
        return crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::FFT, &lengths);
    }
    fft_batched(host(a)?, n, false, norm)
}

/// `jax.numpy.fft.ifft` (along the last axis).
fn ifft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if true {
        if norm != "backward" {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("traced ifft norm '{norm}' is not yet lowered"),
            )));
        }
        let lengths = vec![n.unwrap_or_else(|| last_dim(a).unwrap_or(0))];
        return crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::IFFT, &lengths);
    }
    fft_batched(host(a)?, n, true, norm)
}

/// `jax.numpy.fft.rfft` (along the last axis of a real array).
fn rfft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if matches!(
        crate::_src::numpy::lax_numpy::value_dtype(a)?,
        DType::Complex64 | DType::Complex128
    ) {
        return Err(value_error("only real valued inputs supported for rfft"));
    }
    if true {
        if norm != "backward" {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("traced rfft norm '{norm}' is not yet lowered"),
            )));
        }
        let lengths = vec![n.unwrap_or_else(|| last_dim(a).unwrap_or(0))];
        return crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::RFFT, &lengths);
    }
    check_length(n)?;
    let h = host(a)?;
    if matches!(h.dtype(), DType::Complex64 | DType::Complex128) {
        return Err(value_error("only real valued inputs supported for rfft"));
    }
    let shape = h.shape();
    if shape.is_empty() {
        return Err(value_error("FFT requires at least 1-D input"));
    }
    let last = shape[shape.len() - 1];
    let target = n.unwrap_or(last);
    if target == 0 {
        return Err(value_error("Shape should be positive."));
    }
    let kept = target / 2 + 1;
    let batch: usize = shape[..shape.len() - 1].iter().product();
    let data = to_complex_vec(h);
    let mut out = Vec::with_capacity(batch * kept);
    for row in 0..batch {
        let slice = data[row * last..(row + 1) * last].to_vec();
        let resized = resize_complex(slice, Some(target));
        let full = dft(&resized, false, norm)?;
        out.extend_from_slice(&full[..kept]);
    }
    let mut out_shape = shape[..shape.len() - 1].to_vec();
    out_shape.push(kept);
    Ok(complex_array_shaped(out, out_shape, h.dtype()))
}

/// `jax.numpy.fft.irfft` (Hermitian-symmetric inverse transform along the last axis).
fn irfft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if true {
        if norm != "backward" {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("traced irfft norm '{norm}' is not yet lowered"),
            )));
        }
        let default_len = last_dim(a).map(|last| 2 * (last.saturating_sub(1))).unwrap_or(0);
        let lengths = vec![n.unwrap_or(default_len)];
        return crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::IRFFT, &lengths);
    }
    check_length(n)?;
    let h = host(a)?;
    let shape = h.shape();
    if shape.is_empty() {
        return Err(value_error("FFT requires at least 1-D input"));
    }
    let last = shape[shape.len() - 1];
    let out_len = match (last, n) {
        (_, Some(target)) => target,
        (0, None) => 0,
        (m, None) => 2 * (m - 1),
    };
    let batch: usize = shape[..shape.len() - 1].iter().product();
    let mut out_shape = shape[..shape.len() - 1].to_vec();
    out_shape.push(out_len);
    if last == 0 {
        // Validate norm before returning zeros.
        dft(&[], true, norm)?;
        return Ok(real_array_shaped(
            vec![0.0; batch * out_len],
            out_shape,
            h.dtype(),
        ));
    }
    if out_len == 0 {
        return Ok(real_array_shaped(Vec::new(), out_shape, h.dtype()));
    }
    let data = to_complex_vec(h);
    let copy_len = last.min(out_len / 2 + 1);
    let mut out = Vec::with_capacity(batch * out_len);
    for row in 0..batch {
        let half = &data[row * last..(row + 1) * last];
        let mut full = vec![Complex64::new(0.0, 0.0); out_len];
        full[..copy_len].copy_from_slice(&half[..copy_len]);
        for k in 1..(out_len + 1) / 2 {
            if k < copy_len {
                full[out_len - k] = full[k].conj();
            }
        }
        let time = dft(&full, true, norm)?;
        out.extend(time.into_iter().map(|c| c.re));
    }
    Ok(real_array_shaped(out, out_shape, h.dtype()))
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

/// `jax.numpy.fft.fftfreq` returning a `jax::Array`.
pub fn fftfreq_array(n: usize, d: f64) -> crate::Array {
    crate::numpy::array(fftfreq(n, d))
}

/// `jax.numpy.fft.rfftfreq` returning a `jax::Array`.
pub fn rfftfreq_array(n: usize, d: f64) -> crate::Array {
    crate::numpy::array(rfftfreq(n, d))
}

fn shift_all_axes(a: &CoreIrValue, inverse: bool) -> Result<CoreIrValue, CoreIrError> {
    let h = host(a)?;
    let shape = h.shape();
    let nums = storage_to_nums(h.storage());
    let total = nums.len();
    if shape.is_empty() || total == 0 {
        return Ok(Arc::new(h.clone()) as CoreIrValue);
    }
    let strides = crate::_src::host_array::row_major_strides(shape);
    let shifts: Vec<usize> = shape
        .iter()
        .map(|&dim| if inverse { (dim + 1) / 2 } else { dim / 2 })
        .collect();
    let mut out = vec![Num::I(0); total];
    for (flat, &val) in nums.iter().enumerate() {
        let mut rem = flat;
        let mut dst = 0usize;
        for d in 0..shape.len() {
            let coord = rem / strides[d];
            rem %= strides[d];
            let shifted = (coord + shifts[d]) % shape[d];
            dst += shifted * strides[d];
        }
        out[dst] = val;
    }
    Ok(Arc::new(
        HostArray::from_storage(shape.to_vec(), nums_to_storage(&out, h.dtype()))
            .expect("shift result shape matches buffer"),
    ) as CoreIrValue)
}

/// `jax.numpy.fft.fftshift` (shifts all axes).
pub fn fftshift<A: crate::numpy::NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|v| shift_all_axes(&v, false)))
}

/// `jax.numpy.fft.ifftshift` (inverse shift on all axes).
pub fn ifftshift<A: crate::numpy::NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|v| shift_all_axes(&v, true)))
}

pub fn fft<A: crate::numpy::NumpyOperand + ?Sized>(a: &A, n: Option<usize>, norm: &str) -> A::Output {
    A::finish(a.core_value().and_then(|v| fft_core(&v, n, norm)))
}
pub fn ifft<A: crate::numpy::NumpyOperand + ?Sized>(a: &A, n: Option<usize>, norm: &str) -> A::Output {
    A::finish(a.core_value().and_then(|v| ifft_core(&v, n, norm)))
}
pub fn rfft<A: crate::numpy::NumpyOperand + ?Sized>(a: &A, n: Option<usize>, norm: &str) -> A::Output {
    A::finish(a.core_value().and_then(|v| rfft_core(&v, n, norm)))
}
pub fn irfft<A: crate::numpy::NumpyOperand + ?Sized>(a: &A, n: Option<usize>, norm: &str) -> A::Output {
    A::finish(a.core_value().and_then(|v| irfft_core(&v, n, norm)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fftfreq_array_and_rfftfreq_array_match_vec_helpers() {
        let f = fftfreq_array(4, 0.25);
        assert_eq!(f.shape(), &[4]);
        assert_eq!(f.as_f32_vec().unwrap(), vec![0.0, 1.0, -2.0, -1.0]);

        let rf = rfftfreq_array(4, 0.25);
        assert_eq!(rf.shape(), &[3]);
        assert_eq!(rf.as_f32_vec().unwrap(), vec![0.0, 1.0, 2.0]);

        assert_eq!(fftfreq(4, 0.25), vec![0.0, 1.0, -2.0, -1.0]);
        assert_eq!(rfftfreq(4, 0.25), vec![0.0, 1.0, 2.0]);
    }
}
