//! `jax._src.scipy.stats.truncnorm`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::scipy::stats::promote_args_inexact;
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;
use crate::scipy::stats::norm;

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

/// Source `_log_diff`: `log(exp(x) - exp(y))` for `x > y`.
fn log_diff(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let diff = jnp::subtract(y, x)?;
    jnp::add(x, &jnp::log1p(&jnp::negative(&jnp::exp(&diff)?)?)?)
}

/// Source `_log_gauss_mass`.
fn log_gauss_mass(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = dtype_of(a)?;
    let zero = typed(0.0, dtype)?;
    let case_left = jnp::less_equal(b, &zero)?;
    let case_right = jnp::greater(a, &zero)?;
    let case_central = jnp::logical_not(&jnp::logical_or(&case_left, &case_right)?)?;

    let a_tail = jnp::where_(&case_right, &jnp::negative(b)?, a)?;
    let b_tail = jnp::where_(&case_right, &jnp::negative(a)?, b)?;
    let mass_tail = log_diff(&special::log_ndtr(&b_tail)?, &special::log_ndtr(&a_tail)?)?;
    let mass_central = jnp::log1p(&jnp::subtract(
        &jnp::subtract(
            &jnp::negative(&special::ndtr(a)?)?,
            &special::ndtr(&jnp::negative(b)?)?,
        )?,
        &zero,
    )?)?;
    jnp::where_(&case_central, &mass_central, &mass_tail)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `truncnorm.logpdf`.
    logpdf => logpdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `truncnorm.pdf`.
    pdf => pdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `truncnorm.logcdf`.
    logcdf => logcdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `truncnorm.cdf`.
    cdf => cdf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `truncnorm.logsf` (source `logcdf(-x, -b, -a, -loc, scale)`).
    logsf => logsf_core(x: X, a: A, b: B, loc: L, scale: S),
    /// `truncnorm.sf`.
    sf => sf_core(x: X, a: A, b: B, loc: L, scale: S),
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
    let dtype = dtype_of(x)?;
    let val = jnp::subtract(&norm::logpdf(x, loc, scale)?, &log_gauss_mass(a, b)?)?;
    let x_scaled = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let outside = jnp::logical_or(&jnp::less(&x_scaled, a)?, &jnp::greater(&x_scaled, b)?)?;
    let val = jnp::where_(&outside, &typed(f32::NEG_INFINITY, dtype)?, &val)?;
    let invalid = jnp::logical_not(&jnp::less(a, b)?)?;
    jnp::where_(&invalid, &typed(f32::NAN, dtype)?, &val)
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

fn logcdf_core(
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
    let dtype = dtype_of(x)?;
    let zero = typed(0.0, dtype)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    let nan = typed(f32::NAN, dtype)?;
    let scaled = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let lgm_ab = log_gauss_mass(a, b)?;
    let logcdf_mass = jnp::subtract(&log_gauss_mass(a, &scaled)?, &lgm_ab)?;
    let logsf_mass = jnp::subtract(&log_gauss_mass(&scaled, b)?, &lgm_ab)?;

    let ge_b = jnp::greater_equal(&scaled, b)?;
    let le_a = jnp::less_equal(&scaled, a)?;
    let cancellation = jnp::greater(&logcdf_mass, &typed(-0.1, dtype)?)?;
    let gt_a = jnp::greater(&scaled, a)?;
    let corrected = jnp::log1p(&jnp::negative(&jnp::exp(&logsf_mass)?)?)?;
    let logcdf = jnp::select(
        &[ge_b, le_a, cancellation, gt_a],
        &[zero, neg_inf, corrected, logcdf_mass],
        &nan,
    )?;
    let invalid = jnp::logical_not(&jnp::less(a, b)?)?;
    jnp::where_(&invalid, &nan, &logcdf)
}

fn cdf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logcdf(x, a, b, loc, scale)?)
}

fn logsf_core(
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
    logcdf(
        &jnp::negative(x)?,
        &jnp::negative(b)?,
        &jnp::negative(a)?,
        &jnp::negative(loc)?,
        scale,
    )
}

fn sf_core(
    x: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logsf(x, a, b, loc, scale)?)
}
