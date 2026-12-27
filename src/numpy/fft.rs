//! Port of `jax/_src/numpy/fft.py` (1-D FFT family over host arrays).

use std::sync::Arc;


use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, nums_to_storage, storage_to_nums};

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn last_dim(value: &CoreIrValue) -> Option<usize> {
    crate::_src::lax::eval::host_shape(value).ok()?.last().copied()
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}









/// `jax.numpy.fft.fft` (along the last axis).
fn fft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if norm != "backward" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("fft norm '{norm}' is not yet lowered"),
        )));
    }
    let lengths = vec![n.unwrap_or_else(|| last_dim(a).unwrap_or(0))];
    crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::FFT, &lengths)
}

/// `jax.numpy.fft.ifft` (along the last axis).
fn ifft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if norm != "backward" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("fft norm '{norm}' is not yet lowered"),
        )));
    }
    let lengths = vec![n.unwrap_or_else(|| last_dim(a).unwrap_or(0))];
    crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::IFFT, &lengths)
}

/// `jax.numpy.fft.rfft` (along the last axis of a real array).
fn rfft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if matches!(
        crate::_src::numpy::lax_numpy::value_dtype(a)?,
        DType::Complex64 | DType::Complex128
    ) {
        return Err(value_error("only real valued inputs supported for rfft"));
    }
    if norm != "backward" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("fft norm '{norm}' is not yet lowered"),
        )));
    }
    let lengths = vec![n.unwrap_or_else(|| last_dim(a).unwrap_or(0))];
    crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::RFFT, &lengths)
}

/// `jax.numpy.fft.irfft` (Hermitian-symmetric inverse transform along the last axis).
fn irfft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    if norm != "backward" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("fft norm '{norm}' is not yet lowered"),
        )));
    }
    let lengths = vec![n.unwrap_or_else(|| last_dim(a).map(|l| l.saturating_sub(1) * 2).unwrap_or(0))];
    crate::_src::lax::fft::fft(a, crate::_src::lax::fft::FftType::IRFFT, &lengths)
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
