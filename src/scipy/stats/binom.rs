//! `jax._src.scipy.stats.binom`.

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

super::wrap_stats_ops! {
    /// `binom.logpmf`.
    logpmf => logpmf_core(k: K, n: N, p: P, loc: L),
    /// `binom.pmf`.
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
    let comb_term = jnp::subtract(
        &special::gammaln(&jnp::add(n, &one)?)?,
        &jnp::add(
            &special::gammaln(&jnp::add(&y, &one)?)?,
            &special::gammaln(&jnp::add(&jnp::subtract(n, &y)?, &one)?)?,
        )?,
    )?;
    let log_linear_term = jnp::add(
        &special::xlogy(&y, p)?,
        &special::xlog1py(&jnp::subtract(n, &y)?, &jnp::negative(p)?)?,
    )?;
    let log_probs = jnp::add(&comb_term, &log_linear_term)?;
    let y_n_cond = jnp::logical_or(
        &jnp::logical_and(&jnp::equal(&y, &zero)?, &jnp::equal(n, &zero)?)?,
        &jnp::equal(&log_linear_term, &zero)?,
    )?;
    let adjusted = jnp::where_(&y_n_cond, &zero, &log_probs)?;
    let upper = jnp::add(&jnp::add(loc, n)?, &one)?;
    let in_support = jnp::logical_and(
        &jnp::greater_equal(k, loc)?,
        &jnp::logical_and(
            &jnp::less(k, &upper)?,
            &jnp::equal(&jnp::remainder(&y, &one)?, &zero)?,
        )?,
    )?;
    let neg_inf = typed_scalar(f64::NEG_INFINITY, dtype)?;
    jnp::where_(&in_support, &adjusted, &neg_inf)
}

fn pmf_core(
    k: &CoreIrValue,
    n: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, n, p, loc)?)
}
