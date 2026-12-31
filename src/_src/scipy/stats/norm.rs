//! `jax._src.scipy.stats.norm`.

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

crate::scipy::stats::wrap_stats_ops! {
    /// `norm.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `norm.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `norm.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `norm.logcdf`.
    logcdf => logcdf_core(x: X, loc: L, scale: S),
    /// `norm.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
    /// `norm.logsf` (source `logcdf(-x, -loc, scale)`).
    logsf => logsf_core(x: X, loc: L, scale: S),
    /// `norm.sf` (source `cdf(-x, -loc, scale)`).
    sf => sf_core(x: X, loc: L, scale: S),
    /// `norm.isf` (source `-ppf(q, -loc, scale)`).
    isf => isf_core(q: Q, loc: L, scale: S),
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
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let two_pi = typed_scalar(std::f64::consts::TAU, dtype)?;
    let scale_sqrd = jnp::multiply(scale, scale)?;
    let log_normalizer = jnp::log(&jnp::multiply(&two_pi, &scale_sqrd)?)?;
    let diff = jnp::subtract(x, loc)?;
    let quadratic = jnp::divide(&jnp::multiply(&diff, &diff)?, &scale_sqrd)?;
    jnp::divide(
        &jnp::add(&log_normalizer, &quadratic)?,
        &typed_scalar(-2.0, dtype)?,
    )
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
    special::ndtr(&jnp::divide(
        &jnp::subtract(&promoted[0], &promoted[1])?,
        &promoted[2],
    )?)
}

fn logcdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    special::log_ndtr(&jnp::divide(
        &jnp::subtract(&promoted[0], &promoted[1])?,
        &promoted[2],
    )?)
}

fn ppf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    jnp::add(
        &jnp::multiply(&special::ndtri(&promoted[0])?, &promoted[2])?,
        &promoted[1],
    )
}

fn logsf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    logcdf(
        &jnp::negative(&promoted[0])?,
        &jnp::negative(&promoted[1])?,
        &promoted[2],
    )
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    cdf(
        &jnp::negative(&promoted[0])?,
        &jnp::negative(&promoted[1])?,
        &promoted[2],
    )
}

fn isf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    jnp::negative(&ppf(
        &promoted[0],
        &jnp::negative(&promoted[1])?,
        &promoted[2],
    )?)
}
