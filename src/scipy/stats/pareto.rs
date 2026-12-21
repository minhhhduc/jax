//! `jax._src.scipy.stats.pareto`.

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

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::lax::eval::value_as_host_array(x)?.dtype())
}

fn scaled(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::divide(&jnp::subtract(x, loc)?, scale)
}

/// `pareto.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, b, loc, scale])?;
    let x = &promoted[0];
    let b = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let one = typed(1.0, dtype)?;
    let scaled_x = scaled(x, loc, scale)?;
    let safe = jnp::where_(&jnp::less(&scaled_x, &one)?, &one, &scaled_x)?;
    let normalize_term = jnp::log(&jnp::divide(scale, b)?)?;
    let log_probs = jnp::negative(&jnp::add(
        &normalize_term,
        &jnp::multiply(&jnp::add(b, &one)?, &jnp::log(&safe)?)?,
    )?)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&jnp::less(&scaled_x, &one)?, &neg_inf, &log_probs)
}

/// `pareto.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, b, loc, scale)?)
}

/// `pareto.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, b, loc, scale])?;
    let x = &promoted[0];
    let b = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let one = typed(1.0, dtype)?;
    let scaled_x = scaled(x, loc, scale)?;
    let safe = jnp::where_(&jnp::less(&scaled_x, &one)?, &one, &scaled_x)?;
    let cdf = jnp::subtract(&one, &jnp::power(&safe, &jnp::negative(b)?)?)?;
    jnp::where_(&jnp::less(&scaled_x, &one)?, &typed(0.0, dtype)?, &cdf)
}

/// `pareto.logcdf`.
pub fn logcdf(
    x: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, b, loc, scale])?;
    let x = &promoted[0];
    let b = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let scaled_x = scaled(x, loc, scale)?;
    let safe = jnp::where_(
        &jnp::less(&scaled_x, &typed(1.0, dtype)?)?,
        &typed(2.0, dtype)?,
        &scaled_x,
    )?;
    let logcdf = jnp::log1p(&jnp::negative(&jnp::power(&safe, &jnp::negative(b)?)?)?)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(
        &jnp::less(&scaled_x, &typed(1.0, dtype)?)?,
        &neg_inf,
        &logcdf,
    )
}

/// `pareto.logsf`.
pub fn logsf(
    x: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, b, loc, scale])?;
    let x = &promoted[0];
    let b = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let one = typed(1.0, dtype)?;
    let scaled_x = scaled(x, loc, scale)?;
    let safe = jnp::where_(&jnp::less(&scaled_x, &one)?, &one, &scaled_x)?;
    let logsf = jnp::negative(&jnp::multiply(b, &jnp::log(&safe)?)?)?;
    jnp::where_(&jnp::less(&scaled_x, &one)?, &typed(0.0, dtype)?, &logsf)
}

/// `pareto.sf`.
pub fn sf(
    x: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logsf(x, b, loc, scale)?)
}

/// `pareto.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, b, loc, scale])?;
    let q = &promoted[0];
    let b = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(q)?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let out_of_bounds = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(q)?, &jnp::less(q, &zero)?)?,
        &jnp::greater(q, &one)?,
    )?;
    let safe = jnp::where_(&out_of_bounds, &typed(0.5, dtype)?, q)?;
    let ppf = jnp::add(
        loc,
        &jnp::multiply(
            scale,
            &jnp::power(
                &jnp::subtract(&one, &safe)?,
                &jnp::negative(&jnp::divide(&one, b)?)?,
            )?,
        )?,
    )?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&out_of_bounds, &nan, &ppf)
}
