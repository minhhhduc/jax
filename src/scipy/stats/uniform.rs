//! `jax._src.scipy.stats.uniform`.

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

super::wrap_stats_ops! {
    /// `uniform.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `uniform.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `uniform.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `uniform.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let z = jnp::divide(&jnp::subtract(&promoted[0], &promoted[1])?, &promoted[2])?;
    let log_probs = jnp::negative(&jnp::log(&promoted[2])?)?;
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
    let z = jnp::divide(&jnp::subtract(&promoted[0], &promoted[1])?, &promoted[2])?;
    jnp::clip(&z, Some(&typed(0.0, dtype)?), Some(&typed(1.0, dtype)?))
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
    let invalid = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(&promoted[0])?, &jnp::less(&promoted[0], &zero)?)?,
        &jnp::greater(&promoted[0], &one)?,
    )?;
    let result = jnp::add(&promoted[1], &jnp::multiply(&promoted[2], &promoted[0])?)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&invalid, &nan, &result)
}
