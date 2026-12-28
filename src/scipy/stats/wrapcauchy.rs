//! `jax._src.scipy.stats.wrapcauchy` (logpdf and pdf).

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

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype())
}

super::wrap_stats_ops! {
    /// `wrapcauchy.logpdf`.
    logpdf => logpdf_core(x: X, c: C),
    /// `wrapcauchy.pdf`.
    pdf => pdf_core(x: X, c: C),
}

fn logpdf_core(x: &CoreIrValue, c: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, c])?;
    let x = &promoted[0];
    let c = &promoted[1];
    let dtype = dtype_of(x)?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let valid_c = jnp::logical_and(&jnp::greater(c, &zero)?, &jnp::less(c, &one)?)?;
    let valid_x = jnp::logical_and(
        &jnp::greater_equal(x, &zero)?,
        &jnp::less_equal(x, &typed(2.0 * std::f32::consts::PI, dtype)?)?,
    )?;
    let c_squared = jnp::multiply(c, c)?;
    let numerator = jnp::log(&jnp::subtract(&one, &c_squared)?)?;
    let denominator = jnp::log(&jnp::subtract(
        &jnp::add(&one, &c_squared)?,
        &jnp::multiply(&typed(2.0, dtype)?, &jnp::multiply(c, &jnp::cos(x)?)?)?,
    )?)?;
    let log_probs = jnp::subtract(
        &jnp::subtract(
            &numerator,
            &typed((2.0 * std::f32::consts::PI).ln(), dtype)?,
        )?,
        &denominator,
    )?;
    let in_domain = jnp::where_(&valid_x, &log_probs, &typed(f32::NEG_INFINITY, dtype)?)?;
    jnp::where_(&valid_c, &in_domain, &typed(f32::NAN, dtype)?)
}

fn pdf_core(x: &CoreIrValue, c: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, c)?)
}
