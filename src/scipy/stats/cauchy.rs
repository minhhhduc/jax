//! `jax._src.scipy.stats.cauchy` (density and CDF family).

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

fn scaled(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::divide(&jnp::subtract(x, loc)?, scale)
}

/// `cauchy.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let y = scaled(x, loc, scale)?;
    let normalize_term = jnp::log(&jnp::multiply(&typed(std::f32::consts::PI, dtype)?, scale)?)?;
    jnp::negative(&jnp::add(
        &normalize_term,
        &jnp::log1p(&jnp::multiply(&y, &y)?)?,
    )?)
}

/// `cauchy.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `cauchy.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let y = scaled(x, loc, scale)?;
    let half = typed(0.5, dtype)?;
    let inv_pi = typed(1.0 / std::f32::consts::PI, dtype)?;
    jnp::add(&half, &jnp::multiply(&inv_pi, &jnp::arctan(&y)?)?)
}

/// `cauchy.logcdf`.
pub fn logcdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&cdf(x, loc, scale)?)
}

/// `cauchy.sf` (source `cdf(-x, -loc, scale)`).
pub fn sf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    cdf(&jnp::negative(x)?, &jnp::negative(loc)?, scale)
}

/// `cauchy.logsf` (source `logcdf(-x, -loc, scale)`).
pub fn logsf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    logcdf(&jnp::negative(x)?, &jnp::negative(loc)?, scale)
}
