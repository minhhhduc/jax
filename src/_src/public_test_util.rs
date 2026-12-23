//! Port of `jax/_src/public_test_util.py` (re-exporting core test utilities).

use ndarray::ArrayView1;

use crate::_src::core::{SourceError, SourceErrorClass};

pub use crate::_src::test_util::*;

pub const EPS: f64 = 1e-4;

pub fn default_tolerance(dtype: &str) -> Result<f64, SourceError> {
    match dtype {
        "bool" | "int" | "uint" => Ok(0.0),
        "float16" => Ok(1e-3),
        "bfloat16" => Ok(1e-2),
        "float32" | "complex64" => Ok(1e-6),
        "float64" | "complex128" => Ok(1e-15),
        _ => Err(SourceError::new(
            SourceErrorClass::KeyError,
            format!("unknown dtype: {dtype}"),
        )),
    }
}

pub fn default_gradient_tolerance(dtype: &str) -> Result<f64, SourceError> {
    match dtype {
        "float16" => Ok(1e-2),
        "bfloat16" => Ok(1e-1),
        "float32" => Ok(2e-3),
        "float64" => Ok(1e-5),
        "complex64" => Ok(1e-3),
        "complex128" => Ok(1e-5),
        _ => default_tolerance(dtype),
    }
}

pub fn tolerance(dtype: &str, requested: Option<f64>) -> Result<f64, SourceError> {
    requested.map_or_else(|| default_tolerance(dtype), Ok)
}

pub fn safe_subtract(x: &[f64], y: &[f64]) -> Result<Vec<f64>, SourceError> {
    if x.len() != y.len() {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "safe_subtract inputs must have matching lengths",
        ));
    }
    Ok(x.iter()
        .zip(y)
        .map(|(left, right)| if left == right { 0.0 } else { left - right })
        .collect())
}

pub fn scalar_mul(values: &[f64], scalar: f64) -> Vec<f64> {
    values.iter().map(|value| value * scalar).collect()
}

pub fn inner_prod(x: &[f64], y: &[f64]) -> Result<f64, SourceError> {
    if x.len() != y.len() {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "inner_prod inputs must have matching lengths",
        ));
    }
    Ok(ArrayView1::from(x).dot(&ArrayView1::from(y)))
}

pub fn check_close(
    x: &[f64],
    y: &[f64],
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<(), SourceError> {
    if x.len() != y.len() {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "arrays have different lengths",
        ));
    }
    let atol = atol.unwrap_or(EPS);
    let rtol = rtol.unwrap_or(EPS);
    if x.iter().zip(y).any(|(left, right)| {
        *left != *right
            && (!left.is_finite()
                || !right.is_finite()
                || (left - right).abs() > atol + rtol * right.abs())
    }) {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "arrays are not close",
        ));
    }
    Ok(())
}

/// Check a scalar-vector JVP against the finite-difference contract.
pub fn check_jvp_scalar<F, J>(
    f: F,
    f_jvp: J,
    args: &[f64],
    tangent: &[f64],
    atol: Option<f64>,
    rtol: Option<f64>,
    eps: f64,
) -> Result<(), SourceError>
where
    F: Fn(&[f64]) -> Vec<f64>,
    J: Fn(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>),
{
    let (value, tangent_value) = f_jvp(args, tangent);
    check_close(&value, &f(args), atol, rtol)?;
    check_close(&tangent_value, &numerical_jvp(&f, args, tangent, eps)?, atol, rtol)
}

pub fn numerical_jvp(
    f: impl Fn(&[f64]) -> Vec<f64>,
    primals: &[f64],
    tangents: &[f64],
    eps: f64,
) -> Result<Vec<f64>, SourceError> {
    if primals.len() != tangents.len() {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "primals and tangents must have matching lengths",
        ));
    }
    let delta = scalar_mul(tangents, eps);
    let positive: Vec<f64> = primals.iter().zip(&delta).map(|(x, d)| x + d).collect();
    let negative: Vec<f64> = primals.iter().zip(&delta).map(|(x, d)| x - d).collect();
    let positive = f(&positive);
    let negative = f(&negative);
    safe_subtract(&positive, &negative).map(|values| scalar_mul(&values, 0.5 / eps))
}
