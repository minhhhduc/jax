//! `jax._src.scipy.stats.geom` (logpmf and pmf).

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

super::wrap_stats_ops! {
    /// `geom.logpmf`.
    logpmf => logpmf_core(k: K, p: P, loc: L),
    /// `geom.pmf`.
    pmf => pmf_core(k: K, p: P, loc: L),
}

fn logpmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, p, loc])?;
    let k = &promoted[0];
    let p = &promoted[1];
    let loc = &promoted[2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(k)?;
    let zero = typed_scalar(0.0, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let x = jnp::subtract(k, loc)?;
    let log_probs = jnp::add(
        &special::xlog1py(&jnp::subtract(&x, &one)?, &jnp::negative(p)?)?,
        &jnp::log(p)?,
    )?;
    let invalid = jnp::logical_or(
        &jnp::less_equal(&x, &zero)?,
        &jnp::not_equal(&jnp::remainder(&x, &one)?, &zero)?,
    )?;
    let neg_inf = typed_scalar(f64::NEG_INFINITY, dtype)?;
    jnp::where_(&invalid, &neg_inf, &log_probs)
}

fn pmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, p, loc)?)
}
