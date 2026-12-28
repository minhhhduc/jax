//! `jax._src.scipy.stats.beta`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::scipy::stats::promote_args_inexact;
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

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

fn scaled_unit(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::divide(&jnp::subtract(x, loc)?, scale)
}

super::wrap_stats_ops! {
    /// `beta.logpdf`.
    logpdf => logpdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `beta.pdf`.
    pdf => pdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `beta.cdf`.
    cdf => cdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `beta.logcdf`.
    logcdf => logcdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `beta.sf` (source swaps `a`/`b` and uses `1 - clamp`).
    sf => sf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `beta.logsf`.
    logsf => logsf_core(x: X, a: A, b: B, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, a, b, loc, scale])?;
    let x = &promoted[0];
    let a = &promoted[1];
    let b = &promoted[2];
    let loc = &promoted[3];
    let scale = &promoted[4];
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let shape_term = jnp::negative(&special::betaln(a, b)?)?;
    let y = scaled_unit(x, loc, scale)?;
    let log_linear_term = jnp::add(
        &special::xlogy(&jnp::subtract(a, &one)?, &y)?,
        &special::xlog1py(&jnp::subtract(b, &one)?, &jnp::negative(&y)?)?,
    )?;
    let log_probs = jnp::subtract(&jnp::add(&shape_term, &log_linear_term)?, &jnp::log(scale)?)?;
    let upper = jnp::add(loc, scale)?;
    let outside = jnp::logical_or(&jnp::greater(x, &upper)?, &jnp::less(x, loc)?)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    let result = jnp::where_(&outside, &neg_inf, &log_probs)?;
    let invalid_constants = jnp::logical_or(
        &jnp::logical_or(&jnp::less_equal(a, &zero)?, &jnp::less_equal(b, &zero)?)?,
        &jnp::less_equal(scale, &zero)?,
    )?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&invalid_constants, &nan, &result)
}

fn pdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, a, b, loc, scale)?)
}

fn cdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, a, b, loc, scale])?;
    let x = &promoted[0];
    let a = &promoted[1];
    let b = &promoted[2];
    let loc = &promoted[3];
    let scale = &promoted[4];
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype();
    let y = scaled_unit(x, loc, scale)?;
    let clamped = jnp::clip(&y, Some(&typed(0.0, dtype)?), Some(&typed(1.0, dtype)?))?;
    special::betainc(a, b, &clamped)
}

fn logcdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&cdf(x, a, b, loc, scale)?)
}

fn sf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, a, b, loc, scale])?;
    let x = &promoted[0];
    let a = &promoted[1];
    let b = &promoted[2];
    let loc = &promoted[3];
    let scale = &promoted[4];
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype();
    let y = scaled_unit(x, loc, scale)?;
    let clamped = jnp::clip(&y, Some(&typed(0.0, dtype)?), Some(&typed(1.0, dtype)?))?;
    let complement = jnp::subtract(&typed(1.0, dtype)?, &clamped)?;
    special::betainc(b, a, &complement)
}

fn logsf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&sf(x, a, b, loc, scale)?)
}
