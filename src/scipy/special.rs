//! Special functions from `jax/_src/scipy/special.py`.
//!
//! The numerical kernels are the translated `lax_reference` implementations
//! (backed by `so-special`); these functions apply them to host-array values.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostArrayError};
use crate::_src::lax::eval::value_as_host_array;
use crate::_src::lax_reference as reference;

fn host_error(error: HostArrayError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

fn wrap(array: HostArray) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

fn unary(
    x: &CoreIrValue,
    apply: fn(&HostArray) -> Result<HostArray, HostArrayError>,
) -> Result<CoreIrValue, CoreIrError> {
    Ok(wrap(apply(&value_as_host_array(x)?).map_err(host_error)?))
}

fn binary(
    a: &CoreIrValue,
    b: &CoreIrValue,
    apply: fn(&HostArray, &HostArray) -> Result<HostArray, HostArrayError>,
) -> Result<CoreIrValue, CoreIrError> {
    Ok(wrap(
        apply(&value_as_host_array(a)?, &value_as_host_array(b)?).map_err(host_error)?,
    ))
}

/// `jax.scipy.special.gammaln`.
pub fn gammaln(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::lgamma)
}

/// `jax.scipy.special.digamma`.
pub fn digamma(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::digamma)
}

/// `jax.scipy.special.erf`.
pub fn erf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::erf)
}

/// `jax.scipy.special.erfc`.
pub fn erfc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::erfc)
}

/// `jax.scipy.special.erfinv`.
pub fn erfinv(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::erf_inv)
}

/// `jax.scipy.special.betainc`.
pub fn betainc(
    a: &CoreIrValue,
    b: &CoreIrValue,
    x: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    Ok(wrap(
        reference::betainc(
            &value_as_host_array(a)?,
            &value_as_host_array(b)?,
            &value_as_host_array(x)?,
        )
        .map_err(host_error)?,
    ))
}

/// `jax.scipy.special.gammainc`.
pub fn gammainc(a: &CoreIrValue, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    binary(a, x, reference::igamma)
}

/// `jax.scipy.special.gammaincc`.
pub fn gammaincc(a: &CoreIrValue, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    binary(a, x, reference::igammac)
}

/// `jax.scipy.special.gamma` for real operands (`exp(gammaln(x))`).
pub fn gamma(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = value_as_host_array(x)?;
    let log = reference::lgamma(&array).map_err(host_error)?;
    Ok(wrap(
        log.unary(crate::_src::host_array::UnOp::Exp)
            .map_err(host_error)?,
    ))
}

/// `jax.scipy.special.betaln`.
pub fn betaln(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let lhs = value_as_host_array(a)?;
    let rhs = value_as_host_array(b)?;
    let lhs_log = reference::lgamma(&lhs).map_err(host_error)?;
    let rhs_log = reference::lgamma(&rhs).map_err(host_error)?;
    let sum = lhs
        .binary(&rhs, crate::_src::host_array::BinOp::Add)
        .map_err(host_error)?;
    let sum_log = reference::lgamma(&sum).map_err(host_error)?;
    let partial = lhs_log
        .binary(&rhs_log, crate::_src::host_array::BinOp::Add)
        .map_err(host_error)?;
    Ok(wrap(
        partial
            .binary(&sum_log, crate::_src::host_array::BinOp::Subtract)
            .map_err(host_error)?,
    ))
}

/// `jax.scipy.special.beta` for real operands (`exp(betaln(a, b))`).
pub fn beta(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let log = betaln(a, b)?;
    let array = value_as_host_array(&log)?;
    Ok(wrap(
        array
            .unary(crate::_src::host_array::UnOp::Exp)
            .map_err(host_error)?,
    ))
}

/// `jax.scipy.special.bessel_i0e`.
pub fn bessel_i0e(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::bessel_i0e)
}

/// `jax.scipy.special.bessel_i1e`.
pub fn bessel_i1e(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::bessel_i1e)
}
