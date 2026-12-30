//! Source-shaped implementation of `jax._src.scipy.stats.logistic`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

/// The source's weak integer defaults, materialized for the distribution seam.
#[doc(hidden)]
pub fn default_integer(value: i64) -> CoreIrValue {
    Arc::new(value)
}

fn standardized(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::divide(&jnp::subtract(x, loc)?, scale)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `logistic.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `logistic.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `logistic.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `logistic.sf`.
    sf => sf_core(x: X, loc: L, scale: S),
    /// `logistic.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
    /// `logistic.isf`.
    isf => isf_core(q: Q, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    let z = standardized(&promoted[0], &promoted[1], &promoted[2])?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&z)?;
    let two = typed_scalar(2.0, dtype)?;
    let half_z = jnp::divide(&z, &two)?;
    let logaddexp = jnp::logaddexp(&half_z, &jnp::negative(&half_z)?)?;
    jnp::subtract(
        &jnp::multiply(&jnp::negative(&two)?, &logaddexp)?,
        &jnp::log(&promoted[2])?,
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
    special::expit(&standardized(&promoted[0], &promoted[1], &promoted[2])?)
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, loc, scale])?;
    special::expit(&jnp::negative(&standardized(
        &promoted[0],
        &promoted[1],
        &promoted[2],
    )?)?)
}

fn ppf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    jnp::add(
        &jnp::multiply(&special::logit(&promoted[0])?, &promoted[2])?,
        &promoted[1],
    )
}

fn isf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, loc, scale])?;
    jnp::add(
        &jnp::multiply(&jnp::negative(&special::logit(&promoted[0])?)?, &promoted[2])?,
        &promoted[1],
    )
}
