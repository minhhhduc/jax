//! Front-end contract for `jax._src.third_party.scipy.linalg`.

use std::sync::Arc;

use num_complex::Complex64;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::linalg_adapter;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage, Num, storage_to_nums};


fn host(array: &CoreIrValue) -> Result<&NdArrayValue, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .ok_or_else(|| value_error("expected a square array_like input"))
}

fn complex_data(array: &NdArrayValue) -> Vec<Complex64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(|value| match value {
            Num::C(re, im) => Complex64::new(re, im),
            Num::F(value) => Complex64::new(value, 0.0),
            Num::I(value) => Complex64::new(value as f64, 0.0),
            Num::U(value) => Complex64::new(value as f64, 0.0),
        })
        .collect()
}

/// Result of the source `disp` switch. `error` is present only when
/// `disp=False`.
#[derive(Clone, Debug)]
pub struct FunmResult {
    pub value: CoreIrValue,
    pub error: Option<f64>,
}

/// Algorithm 11.1.1 from Golub and Van Loan, applied to row-major complex
/// Schur factors. It is kept separate so the native boundary can reuse the
/// descriptor without depending on Python callable machinery.
pub fn _algorithm_11_1_1(
    f: &mut [Complex64],
    t: &[Complex64],
    n: usize,
) -> Result<f64, CoreIrError> {
    if f.len() != n * n || t.len() != n * n {
        return Err(value_error("funm Schur factors must be square"));
    }
    if n == 0 {
        return Ok(0.0);
    }
    let mut min_denominator = t[0].norm();
    for offset in 1..n {
        for i in 0..(n - offset) {
            let j = i + offset;
            let mut numerator = t[i * n + j] * (f[j * n + j] - f[i * n + i]);
            for k in (i + 1)..j {
                numerator += t[i * n + k] * f[k * n + j] - f[i * n + k] * t[k * n + j];
            }
            let denominator = t[j * n + j] - t[i * n + i];
            if denominator != Complex64::new(0.0, 0.0) {
                numerator /= denominator;
            }
            f[i * n + j] = numerator;
            min_denominator = min_denominator.min(denominator.norm());
        }
    }
    Ok(min_denominator)
}

/// Evaluates a scalar callable on a square host matrix using a complex Schur
/// decomposition, matching JAX's source-level shape and `disp` contract.
pub fn funm<F>(a: &CoreIrValue, func: F, disp: bool) -> Result<FunmResult, CoreIrError>
where
    F: Fn(Complex64) -> Complex64,
{
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(value_error("expected square array_like input"));
    }
    let n = shape[0];
    if n == 0 {
        let empty = NdArrayValue::from_storage(vec![0, 0], NdArrayStorage::C128(Vec::new()))
            .map_err(|error| value_error(error.to_string()))?;
        return Ok(FunmResult {
            value: Arc::new(empty) as CoreIrValue,
            error: (!disp).then_some(0.0),
        });
    }
    let (q_vals, t) = linalg_adapter::complex_schur(&complex_data(array), n)
        .ok_or_else(|| value_error("Schur decomposition did not converge"))?;
    let mut f = vec![Complex64::new(0.0, 0.0); n * n];
    for i in 0..n {
        f[i * n + i] = func(t[i * n + i]);
    }
    let min_denominator = _algorithm_11_1_1(&mut f, &t, n)?;
    // Q * F * Q^H via row-major complex matrix multiplication.
    let q_ref = q_vals.as_slice();
    let f_ref = f.as_slice();
    let mut qf = vec![Complex64::new(0.0, 0.0); n * n];
    for r in 0..n {
        for c in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..n {
                acc += q_ref[r * n + k] * f_ref[k * n + c];
            }
            qf[r * n + c] = acc;
        }
    }
    let mut values = vec![Complex64::new(0.0, 0.0); n * n];
    for r in 0..n {
        for c in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..n {
                acc += qf[r * n + k] * q_ref[c * n + k].conj();
            }
            values[r * n + c] = acc;
        }
    }
    let has_infinite = values
        .iter()
        .any(|value| value.re.is_infinite() || value.im.is_infinite());
    let output = NdArrayValue::from_storage(vec![n, n], NdArrayStorage::C128(values))
        .map_err(|error| value_error(error.to_string()))?;
    if disp {
        return Ok(FunmResult {
            value: Arc::new(output) as CoreIrValue,
            error: None,
        });
    }
    let upper_norm = (0..n)
        .map(|column| {
            (0..column)
                .map(|row| t[row * n + column].norm())
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    let tolerance = f64::EPSILON;
    let error = if has_infinite {
        f64::INFINITY
    } else {
        (tolerance / min_denominator.max(tolerance) * upper_norm)
            .max(tolerance)
            .min(1.0)
    };
    Ok(FunmResult {
        value: Arc::new(output) as CoreIrValue,
        error: Some(error),
    })
}

/// Source-compatible default form of `funm`, where `disp=True`.
pub fn funm_default<F>(a: &CoreIrValue, func: F) -> Result<FunmResult, CoreIrError>
where
    F: Fn(Complex64) -> Complex64,
{
    funm(a, func, true)
}

pub use crate::scipy::linalg::*;
