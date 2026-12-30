//! Port of `jax/_src/numpy/fft.py` (1-D FFT family composing `lax.fft` and `jnp.roll`).

use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;

fn last_dim(value: &CoreIrValue) -> Option<usize> {
    crate::_src::numpy::lax_numpy::host_shape(value).ok()?.last().copied()
}










/// Port of `_fft_norm` from `jax/_src/numpy/fft.py:34-46`.
fn apply_fft_norm(
    transformed: CoreIrValue,
    n: usize,
    is_inverse: bool,
    norm: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let scale = match norm {
        "backward" => return Ok(transformed),
        "ortho" => {
            if n == 0 {
                return Ok(transformed);
            }
            if is_inverse {
                (n as f64).sqrt()
            } else {
                1.0 / (n as f64).sqrt()
            }
        }
        "forward" => {
            if n == 0 {
                return Ok(transformed);
            }
            if is_inverse {
                n as f64
            } else {
                1.0 / (n as f64)
            }
        }
        other => {
            return Err(value_error(format!(
                "Invalid norm value {other}; should be \"backward\",\"ortho\" or \"forward\"."
            )));
        }
    };
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&transformed)?;
    let factor = if matches!(dtype, DType::Float64 | DType::Complex128) {
        crate::_src::numpy::lax_numpy::scalar_f64(scale)?
    } else {
        crate::_src::numpy::lax_numpy::scalar_f32(scale as f32)?
    };
    crate::_src::numpy::ufuncs::multiply(&transformed, &factor)
}

fn validate_fft_norm(norm: &str) -> Result<(), CoreIrError> {
    match norm {
        "backward" | "ortho" | "forward" => Ok(()),
        other => Err(value_error(format!(
            "Invalid norm value {other}; should be \"backward\",\"ortho\" or \"forward\"."
        ))),
    }
}

/// Match `jax/_src/numpy/fft.py:55-96`: check positive lengths before dtype/lowering,
/// then crop or zero-pad the last axis using `lax` primitives.
fn fft_core_1d(
    a: &CoreIrValue,
    fft_type: crate::_src::lax::fft::FftType,
    n: Option<usize>,
    is_inverse: bool,
    norm: &str,
) -> Result<CoreIrValue, CoreIrError> {
    if let Some(len) = n
        && len == 0
    {
        return Err(value_error("Shape should be positive."));
    }
    if fft_type == crate::_src::lax::fft::FftType::RFFT
        && matches!(
            crate::_src::numpy::lax_numpy::value_dtype(a)?,
            DType::Complex64 | DType::Complex128
        )
    {
        return Err(value_error("only real valued inputs supported for rfft"));
    }
    validate_fft_norm(norm)?;

    let mut arr = a.clone();
    let shape = crate::_src::numpy::lax_numpy::host_shape(&arr)?;
    let rank = shape.len();
    let len = if let Some(target_n) = n {
        if rank > 0 {
            let mut in_last = target_n;
            if fft_type == crate::_src::lax::fft::FftType::IRFFT {
                in_last = target_n / 2 + 1;
            }
            let cur_last = shape[rank - 1];
            if cur_last > in_last {
                let starts = vec![0usize; rank];
                let mut limits = shape.clone();
                limits[rank - 1] = in_last;
                arr = crate::_src::lax::lax::slice(&arr, &starts, &limits, None)?;
            } else if cur_last < in_last {
                let mut pad_shape = shape.clone();
                pad_shape[rank - 1] = in_last - cur_last;
                let dtype = crate::_src::numpy::lax_numpy::value_dtype(&arr)?;
                let zeros = crate::_src::numpy::array_creation::zeros(&pad_shape, dtype)?;
                arr = crate::_src::lax::lax::concatenate(&[arr, zeros], rank - 1)?;
            }
        }
        target_n
    } else if fft_type == crate::_src::lax::fft::FftType::IRFFT {
        last_dim(&arr).map(|l| l.saturating_sub(1) * 2).unwrap_or(0)
    } else {
        last_dim(&arr).unwrap_or(0)
    };
    let out = crate::_src::lax::fft::fft(&arr, fft_type, &[len])?;
    apply_fft_norm(out, len, is_inverse, norm)
}

/// `jax.numpy.fft.fft` (along the last axis).
fn fft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    fft_core_1d(a, crate::_src::lax::fft::FftType::FFT, n, false, norm)
}

/// `jax.numpy.fft.ifft` (along the last axis).
fn ifft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    fft_core_1d(a, crate::_src::lax::fft::FftType::IFFT, n, true, norm)
}

/// `jax.numpy.fft.rfft` (along the last axis of a real array).
fn rfft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    fft_core_1d(a, crate::_src::lax::fft::FftType::RFFT, n, false, norm)
}

/// `jax.numpy.fft.irfft` (Hermitian-symmetric inverse transform along the last axis).
fn irfft_core(a: &CoreIrValue, n: Option<usize>, norm: &str) -> Result<CoreIrValue, CoreIrError> {
    fft_core_1d(a, crate::_src::lax::fft::FftType::IRFFT, n, true, norm)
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
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.is_empty() || shape.iter().any(|&dim| dim == 0) {
        return Ok(a.clone());
    }
    let axes: Vec<isize> = (0..shape.len() as isize).collect();
    let shifts: Vec<isize> = shape
        .iter()
        .map(|&dim| {
            let half = (dim / 2) as isize;
            if inverse { -half } else { half }
        })
        .collect();
    crate::_src::numpy::indexing::roll(a, &shifts, Some(&axes))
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
    use num_complex::{Complex32, Complex64};

    fn real_parts(arr: &crate::Array) -> Vec<f64> {
        match arr.dtype() {
            DType::Float64 => arr.to_host::<f64>().unwrap().iter().copied().collect(),
            DType::Float32 => arr
                .to_host::<f32>()
                .unwrap()
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
            DType::Complex128 => arr
                .to_host::<Complex64>()
                .unwrap()
                .iter()
                .map(|c| c.re)
                .collect(),
            DType::Complex64 => arr
                .to_host::<Complex32>()
                .unwrap()
                .iter()
                .map(|c| f64::from(c.re))
                .collect(),
            other => panic!("unexpected numeric type: {other}"),
        }
    }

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

    #[test]
    fn fft_norm_modes_and_invalid_norm() {
        let x = crate::numpy::array(vec![1.0_f64, 2.0, 3.0, 4.0]);

        let fwd_ortho = fft(&x, None, "ortho");
        let rt_ortho = ifft(&fwd_ortho, None, "ortho");
        let rt_ortho_vals = real_parts(&rt_ortho);
        for (a, b) in rt_ortho_vals.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!((a - b).abs() < 1e-6, "ortho roundtrip mismatch: {a} vs {b}");
        }

        let fwd_forward = fft(&x, None, "forward");
        let rt_forward = ifft(&fwd_forward, None, "forward");
        let vals_f = real_parts(&rt_forward);
        for (a, b) in vals_f.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!((a - b).abs() < 1e-6, "forward roundtrip mismatch: {a} vs {b}");
        }

        let err = fft_core(&x.to_core().unwrap(), None, "bogus").unwrap_err();
        assert!(
            err.to_string()
                .contains("Invalid norm value bogus; should be \"backward\",\"ortho\" or \"forward\"."),
            "unexpected error: {err}"
        );
    }
}
