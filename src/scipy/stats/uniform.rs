//! `jax._src.scipy.stats.uniform`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::numpy::lax_numpy as jnp;

fn scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(
        Arc::new(HostArray::scalar(HostScalar::F32(value)).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?) as CoreIrValue,
    )
}

fn typed(value: f32, dtype: crate::_src::dtypes::DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

/// `uniform.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let log_probs = jnp::negative(&jnp::log(scale)?)?;
    let outside = jnp::logical_or(
        &jnp::less(&z, &typed(0.0, dtype)?)?,
        &jnp::greater(&z, &typed(1.0, dtype)?)?,
    )?;
    let inside = jnp::logical_and(
        &jnp::greater_equal(&z, &typed(0.0, dtype)?)?,
        &jnp::less_equal(&z, &typed(1.0, dtype)?)?,
    )?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::select(&[outside, inside], &[neg_inf, log_probs], &nan)
}

/// `uniform.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `uniform.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    jnp::clip(&z, Some(&typed(0.0, dtype)?), Some(&typed(1.0, dtype)?))
}

/// `uniform.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(q)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let invalid = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(q)?, &jnp::less(q, &zero)?)?,
        &jnp::greater(q, &one)?,
    )?;
    let result = jnp::add(loc, &jnp::multiply(scale, q)?)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&invalid, &nan, &result)
}
