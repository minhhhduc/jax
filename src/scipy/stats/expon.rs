//! `jax._src.scipy.stats.expon`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::_src::nn::functions::log1mexp;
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

fn zeros_like(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::lax::eval::host_shape(x)?;
    jnp::zeros(
        &shape,
        crate::_src::lax::eval::value_as_host_array(x)?.dtype(),
    )
}

/// `expon.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let log_scale = jnp::log(scale)?;
    let linear_term = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let log_probs = jnp::negative(&jnp::add(&linear_term, &log_scale)?)?;
    let condition = jnp::less(x, loc)?;
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let neg_inf = jnp::astype(&scalar(f32::NEG_INFINITY)?, dtype)?;
    jnp::where_(&condition, &neg_inf, &log_probs)
}

/// `expon.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `expon.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let neg_scaled_x = jnp::divide(&jnp::subtract(loc, x)?, scale)?;
    let below = jnp::less(x, loc)?;
    let zeros = zeros_like(&neg_scaled_x)?;
    let tail = jnp::negative(&jnp::expm1(&neg_scaled_x)?)?;
    jnp::where_(&below, &zeros, &tail)
}

/// `expon.logcdf`.
pub fn logcdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let scaled_x = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let below = jnp::less(x, loc)?;
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let safe_x = jnp::where_(&below, &jnp::astype(&scalar(1.0)?, dtype)?, &scaled_x)?;
    let log1m = log1mexp(&safe_x).map_err(CoreIrError::Source)?;
    let neg_inf = jnp::astype(&scalar(f32::NEG_INFINITY)?, dtype)?;
    jnp::where_(&below, &neg_inf, &log1m)
}

/// `expon.logsf`.
pub fn logsf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let neg_scaled_x = jnp::divide(&jnp::subtract(loc, x)?, scale)?;
    let below = jnp::less(x, loc)?;
    let zeros = zeros_like(&neg_scaled_x)?;
    jnp::where_(&below, &zeros, &neg_scaled_x)
}

/// `expon.sf`.
pub fn sf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logsf(x, loc, scale)?)
}

/// `expon.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(q)?.dtype();
    let zero = jnp::astype(&scalar(0.0)?, dtype)?;
    let one = jnp::astype(&scalar(1.0)?, dtype)?;
    let invalid = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(q)?, &jnp::less(q, &zero)?)?,
        &jnp::greater(q, &one)?,
    )?;
    let result = jnp::subtract(
        loc,
        &jnp::multiply(scale, &jnp::log1p(&jnp::negative(q)?)?)?,
    )?;
    let nan = jnp::astype(&scalar(f32::NAN)?, dtype)?;
    jnp::where_(&invalid, &nan, &result)
}
