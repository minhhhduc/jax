//! `jax._src.scipy.stats.expon`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::nn::functions::log1mexp;
use crate::_src::scipy::stats::promote_args_inexact;
use crate::numpy::lax_numpy as jnp;

fn scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(
        Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(value)).map_err(|error| {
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
        crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype(),
    )
}

super::wrap_stats_ops! {
    /// `expon.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `expon.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `expon.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `expon.logcdf`.
    logcdf => logcdf_core(x: X, loc: L, scale: S),
    /// `expon.logsf`.
    logsf => logsf_core(x: X, loc: L, scale: S),
    /// `expon.sf`.
    sf => sf_core(x: X, loc: L, scale: S),
    /// `expon.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let log_scale = jnp::log(&promoted[2])?;
    let linear_term = jnp::divide(&jnp::subtract(&promoted[0], &promoted[1])?, &promoted[2])?;
    let log_probs = jnp::negative(&jnp::add(&linear_term, &log_scale)?)?;
    let condition = jnp::less(&promoted[0], &promoted[1])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let neg_inf = jnp::astype(&scalar(f32::NEG_INFINITY)?, dtype)?;
    jnp::where_(&condition, &neg_inf, &log_probs)
}

fn pdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

fn cdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let neg_scaled_x = jnp::divide(&jnp::subtract(&promoted[1], &promoted[0])?, &promoted[2])?;
    let below = jnp::less(&promoted[0], &promoted[1])?;
    let zeros = zeros_like(&neg_scaled_x)?;
    let tail = jnp::negative(&jnp::expm1(&neg_scaled_x)?)?;
    jnp::where_(&below, &zeros, &tail)
}

fn logcdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let scaled_x = jnp::divide(&jnp::subtract(&promoted[0], &promoted[1])?, &promoted[2])?;
    let below = jnp::less(&promoted[0], &promoted[1])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let safe_x = jnp::where_(&below, &jnp::astype(&scalar(1.0)?, dtype)?, &scaled_x)?;
    let log1m = log1mexp(&safe_x).map_err(CoreIrError::Source)?;
    let neg_inf = jnp::astype(&scalar(f32::NEG_INFINITY)?, dtype)?;
    jnp::where_(&below, &neg_inf, &log1m)
}

fn logsf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let neg_scaled_x = jnp::divide(&jnp::subtract(&promoted[1], &promoted[0])?, &promoted[2])?;
    let below = jnp::less(&promoted[0], &promoted[1])?;
    let zeros = zeros_like(&neg_scaled_x)?;
    jnp::where_(&below, &zeros, &neg_scaled_x)
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logsf(x, loc, scale)?)
}

fn ppf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let zero = jnp::astype(&scalar(0.0)?, dtype)?;
    let one = jnp::astype(&scalar(1.0)?, dtype)?;
    let invalid = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(&promoted[0])?, &jnp::less(&promoted[0], &zero)?)?,
        &jnp::greater(&promoted[0], &one)?,
    )?;
    let result = jnp::subtract(
        &promoted[1],
        &jnp::multiply(&promoted[2], &jnp::log1p(&jnp::negative(&promoted[0])?)?)?,
    )?;
    let nan = jnp::astype(&scalar(f32::NAN)?, dtype)?;
    jnp::where_(&invalid, &nan, &result)
}
