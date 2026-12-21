//! Port of `jax/_src/scipy/gamma.py`.
//!
//! The upstream module owns the real-valued gamma contract.  The numerical
//! approximation stays in `so-special`; this layer performs JAX's inexact
//! promotion and restores the sign/reflection behavior that `lgamma` alone
//! cannot provide.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::HostArrayError;
use crate::_src::lax::eval::value_as_host_array;

pub use crate::scipy::special::{beta, betainc, betaln, gammainc, gammaincc, gammaln};

fn host_error(error: HostArrayError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

fn real_gamma(value: f64) -> f64 {
    if value.is_nan() || (value.is_infinite() && value.is_sign_negative()) {
        return f64::NAN;
    }
    if value.is_infinite() {
        return f64::INFINITY;
    }
    if value == 0.0 {
        return 1.0 / value;
    }
    if value < 0.0 && value.fract() == 0.0 {
        return f64::NAN;
    }

    let magnitude = so_special::lgamma(value).exp();
    if value < 0.0 && value.floor().rem_euclid(2.0) == 1.0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Source `gamma_real`: real gamma with integer promotion and signed poles.
pub fn gamma_real(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let input = value_as_host_array(x)?;
    if matches!(
        input.dtype(),
        crate::_src::dtypes::DType::Complex32 | crate::_src::dtypes::DType::Complex128
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "gamma_real does not support complex-valued inputs.",
        )));
    }
    let dtype = if input.dtype() == crate::_src::dtypes::DType::Float64 {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    };
    let result = input
        .cast(dtype)
        .map_err(host_error)?
        .map_float(real_gamma)
        .map_err(host_error)?;
    Ok(Arc::new(result) as CoreIrValue)
}

/// Compatibility entry point matching `jax.scipy.special.gamma`.
pub fn gamma(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    gamma_real(x)
}
