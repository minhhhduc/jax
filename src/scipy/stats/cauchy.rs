//! `jax._src.scipy.stats.cauchy` (density and CDF family).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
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

super::wrap_stats_ops! {
    /// `cauchy.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `cauchy.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `cauchy.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `cauchy.logcdf`.
    logcdf => logcdf_core(x: X, loc: L, scale: S),
    /// `cauchy.sf` (source `cdf(-x, -loc, scale)`).
    sf => sf_core(x: X, loc: L, scale: S),
    /// `cauchy.logsf` (source `logcdf(-x, -loc, scale)`).
    logsf => logsf_core(x: X, loc: L, scale: S),
    /// `cauchy.isf`.
    isf => isf_core(q: Q, loc: L, scale: S),
    /// `cauchy.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let y = scaled(&promoted[0], &promoted[1], &promoted[2])?;
    let normalize_term = jnp::log(&jnp::multiply(&typed(std::f32::consts::PI, dtype)?, scale)?)?;
    jnp::negative(&jnp::add(
        &normalize_term,
        &jnp::log1p(&jnp::multiply(&y, &y)?)?,
    )?)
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
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let y = scaled(&promoted[0], &promoted[1], &promoted[2])?;
    let half = typed(0.5, dtype)?;
    let inv_pi = typed(1.0 / std::f32::consts::PI, dtype)?;
    jnp::add(&half, &jnp::multiply(&inv_pi, &jnp::arctan(&y)?)?)
}

fn logcdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&cdf(x, loc, scale)?)
}

fn sf_core(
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

fn logsf_core(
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

fn isf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    ppf(&promoted[0], &jnp::negative(&promoted[1])?, &promoted[2])
        .and_then(|value| jnp::negative(&value))
}

fn ppf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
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
