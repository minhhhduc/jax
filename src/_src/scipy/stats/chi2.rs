//! `jax._src.scipy.stats.chi2`.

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
    /// `chi2.logpdf`.
    logpdf => logpdf_core(x: X, df: D, loc: L, scale: S),
    /// `chi2.pdf`.
    pdf => pdf_core(x: X, df: D, loc: L, scale: S),
    /// `chi2.cdf`.
    cdf => cdf_core(x: X, df: D, loc: L, scale: S),
    /// `chi2.logcdf`.
    logcdf => logcdf_core(x: X, df: D, loc: L, scale: S),
    /// `chi2.sf`.
    sf => sf_core(x: X, df: D, loc: L, scale: S),
    /// `chi2.logsf`.
    logsf => logsf_core(x: X, df: D, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, df, loc, scale])?;
    let x = &promoted[0];
    let df = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let one = typed(1.0, dtype)?;
    let two = typed(2.0, dtype)?;
    let y = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let df_on_two = jnp::divide(df, &two)?;
    let kernel = jnp::subtract(
        &special::xlogy(&jnp::subtract(&df_on_two, &one)?, &y)?,
        &jnp::divide(&y, &two)?,
    )?;
    let nrml_cnst = jnp::negative(&jnp::add(
        &special::gammaln(&df_on_two)?,
        &jnp::divide(&jnp::multiply(&jnp::log(&two)?, df)?, &two)?,
    )?)?;
    let log_probs = jnp::add(&jnp::subtract(&nrml_cnst, &jnp::log(scale)?)?, &kernel)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&jnp::less(x, loc)?, &neg_inf, &log_probs)
}

fn pdf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, df, loc, scale)?)
}

fn cdf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, df, loc, scale])?;
    let x = &promoted[0];
    let df = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let two = typed(2.0, dtype)?;
    let y = jnp::divide(&jnp::subtract(x, loc)?, &jnp::multiply(scale, &two)?)?;
    let bounded = jnp::clip(
        &y,
        Some(&typed(0.0, dtype)?),
        Some(&typed(f32::INFINITY, dtype)?),
    )?;
    special::gammainc(&jnp::divide(df, &two)?, &bounded)
}

fn logcdf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&cdf(x, df, loc, scale)?)
}

fn sf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, df, loc, scale])?;
    let x = &promoted[0];
    let df = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = dtype_of(x)?;
    let two = typed(2.0, dtype)?;
    let y = jnp::divide(&jnp::subtract(x, loc)?, &jnp::multiply(scale, &two)?)?;
    let bounded = jnp::clip(
        &y,
        Some(&typed(0.0, dtype)?),
        Some(&typed(f32::INFINITY, dtype)?),
    )?;
    special::gammaincc(&jnp::divide(df, &two)?, &bounded)
}

fn logsf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::log(&sf(x, df, loc, scale)?)
}
