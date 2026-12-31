//! `jax._src.scipy.stats.gumbel_l`.

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    crate::_src::numpy::lax_numpy::value_dtype(x)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `gumbel_l.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `gumbel_l.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `gumbel_l.logcdf`.
    logcdf => logcdf_core(x: X, loc: L, scale: S),
    /// `gumbel_l.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `gumbel_l.ppf`.
    ppf => ppf_core(p: P, loc: L, scale: S),
    /// `gumbel_l.logsf`.
    logsf => logsf_core(x: X, loc: L, scale: S),
    /// `gumbel_l.sf`.
    sf => sf_core(x: X, loc: L, scale: S),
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
    let ok = jnp::greater(scale, &typed_scalar(0.0, dtype)?)?;
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let neg_log_scale = jnp::negative(&jnp::log(scale)?)?;
    let t2 = jnp::subtract(&z, &jnp::exp(&z)?)?;
    let log_pdf = jnp::add(&neg_log_scale, &t2)?;
    let nan = typed_scalar(f64::NAN, dtype)?;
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
    let ok = jnp::greater(scale, &typed_scalar(0.0, dtype)?)?;
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let neg_exp_z = jnp::negative(&jnp::exp(&z)?)?;
    let log_cdf = jnp::log(&jnp::negative(&jnp::expm1(&neg_exp_z)?)?)?;
    let nan = typed_scalar(f64::NAN, dtype)?;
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
    let zero = typed_scalar(0.0, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let ok = jnp::logical_and(&jnp::greater(p, &zero)?, &jnp::less(p, &one)?)?;
    let t1 = special::xlog1py(&typed_scalar(-1.0, dtype)?, &jnp::negative(p)?)?;
    let t = jnp::multiply(scale, &jnp::log(&t1)?)?;
    let quantile = jnp::add(loc, &t)?;
    let nan = typed_scalar(f64::NAN, dtype)?;
    jnp::where_(&ok, &quantile, &nan)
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
    let ok = jnp::greater(scale, &typed_scalar(0.0, dtype)?)?;
    let z = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let log_sf = jnp::negative(&jnp::exp(&z)?)?;
    let nan = typed_scalar(f64::NAN, dtype)?;
    jnp::where_(&ok, &log_sf, &nan)
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logsf(x, loc, scale)?)
}
