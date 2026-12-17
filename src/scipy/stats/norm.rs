//! `jax._src.scipy.stats.norm`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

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

/// `norm.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let two_pi = scalar(2.0 * std::f32::consts::PI)?;
    let scale_sqrd = jnp::multiply(scale, scale)?;
    let log_normalizer = jnp::log(&jnp::multiply(&two_pi, &scale_sqrd)?)?;
    let quadratic = jnp::divide(
        &jnp::multiply(&jnp::subtract(x, loc)?, &jnp::subtract(x, loc)?)?,
        &scale_sqrd,
    )?;
    jnp::divide(&jnp::add(&log_normalizer, &quadratic)?, &scalar(-2.0)?)
}

/// `norm.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `norm.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    special::ndtr(&jnp::divide(&jnp::subtract(x, loc)?, scale)?)
}

/// `norm.logcdf`.
pub fn logcdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    special::log_ndtr(&jnp::divide(&jnp::subtract(x, loc)?, scale)?)
}

/// `norm.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::add(&jnp::multiply(&special::ndtri(q)?, scale)?, loc)
}

/// `norm.logsf` (source `logcdf(-x, -loc, scale)`).
pub fn logsf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    logcdf(&jnp::negative(x)?, &jnp::negative(loc)?, scale)
}

/// `norm.sf` (source `cdf(-x, -loc, scale)`).
pub fn sf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    cdf(&jnp::negative(x)?, &jnp::negative(loc)?, scale)
}

/// `norm.isf` (source `-ppf(q, -loc, scale)`).
pub fn isf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::negative(&ppf(q, &jnp::negative(loc)?, scale)?)
}
