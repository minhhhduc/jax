//! `jax._src.scipy.stats.nbinom` (logpmf and pmf).

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

super::wrap_stats_ops! {
    /// `nbinom.logpmf`.
    logpmf => logpmf_core(k: K, n: N, p: P, loc: L),
    /// `nbinom.pmf`.
    pmf => pmf_core(k: K, n: N, p: P, loc: L),
}

fn logpmf_core(
    k: &CoreIrValue,
    n: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, n, p, loc])?;
    let k = &promoted[0];
    let n = &promoted[1];
    let p = &promoted[2];
    let loc = &promoted[3];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(k)?;
    let zero = typed_scalar(0.0, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let y = jnp::subtract(k, loc)?;
    let y_gt_zero = jnp::greater(&y, &zero)?;
    let y_pos = jnp::where_(&y_gt_zero, &y, &one)?;
    let comb_term = jnp::where_(
        &y_gt_zero,
        &jnp::negative(&jnp::add(&special::betaln(n, &y_pos)?, &jnp::log(&y_pos)?)?)?,
        &zero,
    )?;
    let log_linear_term = jnp::add(
        &special::xlogy(n, p)?,
        &special::xlog1py(&y, &jnp::negative(p)?)?,
    )?;
    let log_probs = jnp::add(&comb_term, &log_linear_term)?;
    let invalid = jnp::logical_or(
        &jnp::less(k, loc)?,
        &jnp::not_equal(&jnp::remainder(&y, &one)?, &zero)?,
    )?;
    let neg_inf = typed_scalar(f64::NEG_INFINITY, dtype)?;
    jnp::where_(&invalid, &neg_inf, &log_probs)
}

fn pmf_core(
    k: &CoreIrValue,
    n: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, n, p, loc)?)
}
