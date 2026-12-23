//! `jax._src.scipy.stats.cauchy` (density and CDF family).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::_src::scipy::stats::promote_args_inexact;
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
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_host_array(&promoted[0])?.dtype();
    let y = scaled(&promoted[0], &promoted[1], &promoted[2])?;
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
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_host_array(&promoted[0])?.dtype();
    let y = scaled(&promoted[0], &promoted[1], &promoted[2])?;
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
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    cdf(
        &jnp::negative(&promoted[0])?,
        &jnp::negative(&promoted[1])?,
        &promoted[2],
    )
}

/// `cauchy.logsf` (source `logcdf(-x, -loc, scale)`).
pub fn logsf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    logcdf(
        &jnp::negative(&promoted[0])?,
        &jnp::negative(&promoted[1])?,
        &promoted[2],
    )
}

/// `cauchy.isf`.
pub fn isf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    ppf(&promoted[0], &jnp::negative(&promoted[1])?, &promoted[2])
        .and_then(|value| jnp::negative(&value))
}

/// `cauchy.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_host_array(&promoted[0])?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let half = typed(0.5, dtype)?;
    let pi = typed(std::f32::consts::PI, dtype)?;
    let upper = jnp::greater(&promoted[0], &half)?;
    let is_mid = jnp::equal(&promoted[0], &half)?;
    let arg = jnp::where_(
        &is_mid,
        &jnp::subtract(&promoted[0], &half)?,
        &jnp::where_(
            &upper,
            &jnp::subtract(&one, &promoted[0])?,
            &jnp::abs(&promoted[0])?,
        )?,
    )?;
    let tangent = jnp::tan(&jnp::multiply(&pi, &arg)?)?;
    let signed_one = jnp::where_(&upper, &one, &jnp::negative(&one)?)?;
    let unscaled = jnp::where_(
        &is_mid,
        &tangent,
        &jnp::divide(&signed_one, &jnp::where_(&is_mid, &one, &tangent)?)?,
    )?;
    let invalid = jnp::logical_or(
        &jnp::less(&promoted[0], &zero)?,
        &jnp::greater(&promoted[0], &one)?,
    )?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(
        &invalid,
        &nan,
        &jnp::add(&jnp::multiply(&unscaled, &promoted[2])?, &promoted[1])?,
    )
}
