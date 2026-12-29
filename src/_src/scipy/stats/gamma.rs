//! `jax._src.scipy.stats.gamma`.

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

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::numpy::lax_numpy::value_dtype(x)?)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `gamma.logpdf`.
    logpdf => logpdf_core(x: X, a: A, loc: L, scale: S),
    /// `gamma.pdf`.
    pdf => pdf_core(x: X, a: A, loc: L, scale: S),
    /// `gamma.cdf`.
    cdf => cdf_core(x: X, a: A, loc: L, scale: S),
    /// `gamma.logcdf`.
    logcdf => logcdf_core(x: X, a: A, loc: L, scale: S),
    /// `gamma.sf`.
    sf => sf_core(x: X, a: A, loc: L, scale: S),
    /// `gamma.logsf`.
    logsf => logsf_core(x: X, a: A, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, a, loc, scale])?;
    let x = &promoted[0];
    let a = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let one = typed(1.0, dtype)?;
    let ok = jnp::greater_equal(x, loc)?;
    let raw = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let y = jnp::where_(&ok, &raw, &one)?;
    let log_linear_term = jnp::subtract(&special::xlogy(&jnp::subtract(a, &one)?, &y)?, &y)?;
    let shape_terms = jnp::add(&special::gammaln(a)?, &jnp::log(scale)?)?;
    let log_probs = jnp::subtract(&log_linear_term, &shape_terms)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&ok, &log_probs, &neg_inf)
}

fn pdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, a, loc, scale)?)
}

fn cdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, a, loc, scale])?;
    let x = &promoted[0];
    let a = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let y = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let bounded = jnp::clip(
        &y,
        Some(&typed(0.0, dtype)?),
        Some(&typed(f32::INFINITY, dtype)?),
    )?;
    special::gammainc(a, &bounded)
}

fn logcdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&cdf(x, a, loc, scale)?)
}

fn sf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, a, loc, scale])?;
    let x = &promoted[0];
    let a = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let y = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let tail = special::gammaincc(a, &y)?;
    let one = typed(1.0, dtype)?;
    let zero = typed(0.0, dtype)?;
    jnp::where_(&jnp::less(&y, &zero)?, &one, &tail)
}

fn logsf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&sf(x, a, loc, scale)?)
}
