//! `jax._src.scipy.stats.gumbel_r`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::nn::functions::log1mexp;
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
    Ok(crate::_src::numpy::lax_numpy::value_dtype(x)?)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `gumbel_r.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `gumbel_r.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `gumbel_r.logcdf`.
    logcdf => logcdf_core(x: X, loc: L, scale: S),
    /// `gumbel_r.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `gumbel_r.ppf`.
    ppf => ppf_core(p: P, loc: L, scale: S),
    /// `gumbel_r.sf`.
    sf => sf_core(x: X, loc: L, scale: S),
    /// `gumbel_r.logsf`.
    logsf => logsf_core(x: X, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let x = &promoted[0];
    let loc = &promoted[1];
    let scale = &promoted[2];
    let dtype = dtype_of(x)?;
    let ok = jnp::greater(scale, &typed(0.0, dtype)?)?;
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let neg_log_scale = jnp::negative(&jnp::log(scale)?)?;
    let t2 = jnp::negative(&jnp::add(&z, &jnp::exp(&jnp::negative(&z)?)?)?)?;
    let log_pdf = jnp::add(&neg_log_scale, &t2)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&ok, &log_pdf, &nan)
}

fn pdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

fn logcdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let x = &promoted[0];
    let loc = &promoted[1];
    let scale = &promoted[2];
    let dtype = dtype_of(x)?;
    let ok = jnp::greater(scale, &typed(0.0, dtype)?)?;
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let log_cdf = jnp::negative(&jnp::exp(&jnp::negative(&z)?)?)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&ok, &log_cdf, &nan)
}

fn cdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logcdf(x, loc, scale)?)
}

fn ppf_core(
    p: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[p, loc, scale])?;
    let p = &promoted[0];
    let loc = &promoted[1];
    let scale = &promoted[2];
    let dtype = dtype_of(p)?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let ok = jnp::logical_and(&jnp::greater(p, &zero)?, &jnp::less(p, &one)?)?;
    let t1 = jnp::log(&jnp::negative(&jnp::log(p)?)?)?;
    let t = jnp::multiply(scale, &t1)?;
    let quantile = jnp::subtract(loc, &t)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&ok, &quantile, &nan)
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let x = &promoted[0];
    let loc = &promoted[1];
    let scale = &promoted[2];
    let dtype = dtype_of(x)?;
    let ok = jnp::greater(scale, &typed(0.0, dtype)?)?;
    let neg_z = jnp::divide(&jnp::subtract(loc, x)?, scale)?;
    let t1 = jnp::exp(&jnp::negative(&jnp::exp(&neg_z)?)?)?;
    let surv = jnp::subtract(&typed(1.0, dtype)?, &t1)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&ok, &surv, &nan)
}

fn logsf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let x = &promoted[0];
    let loc = &promoted[1];
    let scale = &promoted[2];
    let dtype = dtype_of(x)?;
    let ok = jnp::greater(scale, &typed(0.0, dtype)?)?;
    let neg_z = jnp::divide(&jnp::subtract(loc, x)?, scale)?;
    let log_sf = log1mexp(&jnp::exp(&neg_z)?).map_err(CoreIrError::Source)?;
    let nan = typed(f32::NAN, dtype)?;
    jnp::where_(&ok, &log_sf, &nan)
}
