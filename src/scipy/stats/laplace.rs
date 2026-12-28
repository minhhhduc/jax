//! `jax._src.scipy.stats.laplace`.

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
    /// `laplace.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `laplace.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `laplace.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(&promoted[0])?.dtype();
    let linear_term = jnp::divide(
        &jnp::abs(&jnp::subtract(&promoted[0], &promoted[1])?)?,
        &promoted[2],
    )?;
    let normalizer = jnp::log(&jnp::multiply(&typed(2.0, dtype)?, &promoted[2])?)?;
    jnp::negative(&jnp::add(&linear_term, &normalizer)?)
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
    let half = typed(0.5, dtype)?;
    let one = typed(1.0, dtype)?;
    let diff = jnp::divide(&jnp::subtract(&promoted[0], &promoted[1])?, &promoted[2])?;
    let half_exp = jnp::multiply(&half, &jnp::exp(&jnp::negative(&jnp::abs(&diff)?)?)?)?;
    let negative = jnp::less(&diff, &typed(0.0, dtype)?)?;
    jnp::where_(&negative, &half_exp, &jnp::subtract(&one, &half_exp)?)
}
