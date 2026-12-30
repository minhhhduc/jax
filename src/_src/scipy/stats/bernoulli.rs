//! `jax._src.scipy.stats.bernoulli`.

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

crate::scipy::stats::wrap_stats_ops! {
    /// `bernoulli.logpmf`.
    logpmf => logpmf_core(k: K, p: P, loc: L),
    /// `bernoulli.pmf`.
    pmf => pmf_core(k: K, p: P, loc: L),
    /// `bernoulli.cdf`.
    cdf => cdf_core(k: K, p: P),
    /// `bernoulli.ppf`.
    ppf => ppf_core(q: Q, p: P),
}

fn logpmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, p, loc])?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted[0])?;
    let zero = typed_scalar(0.0, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let x = jnp::subtract(&promoted[0], &promoted[2])?;
    let log_probs = jnp::add(
        &special::xlogy(&x, &promoted[1])?,
        &special::xlog1py(&jnp::subtract(&one, &x)?, &jnp::negative(&promoted[1])?)?,
    )?;
    let condition = jnp::logical_or(
        &jnp::logical_or(&jnp::less(&x, &zero)?, &jnp::greater(&x, &one)?)?,
        &jnp::not_equal(&jnp::remainder(&x, &one)?, &zero)?,
    )?;
    let neg_inf = typed_scalar(f64::NEG_INFINITY, dtype)?;
    jnp::where_(&condition, &neg_inf, &log_probs)
}

fn pmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, p, loc)?)
}

fn cdf_core(k: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, p])?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted[0])?;
    let zero = typed_scalar(0.0, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let nan = typed_scalar(f64::NAN, dtype)?;
    let nan_cond = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(&promoted[0])?, &jnp::isnan(&promoted[1])?)?,
        &jnp::logical_or(
            &jnp::less(&promoted[1], &zero)?,
            &jnp::greater(&promoted[1], &one)?,
        )?,
    )?;
    let conds = vec![
        nan_cond,
        jnp::less(&promoted[0], &zero)?,
        jnp::logical_and(
            &jnp::greater_equal(&promoted[0], &zero)?,
            &jnp::less(&promoted[0], &one)?,
        )?,
        jnp::greater_equal(&promoted[0], &one)?,
    ];
    let vals = vec![
        nan,
        typed_scalar(0.0, dtype)?,
        jnp::subtract(&one, &promoted[1])?,
        typed_scalar(1.0, dtype)?,
    ];
    jnp::select(&conds, &vals, &zero)
}

fn ppf_core(q: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[q, p])?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted[0])?;
    let nan = typed_scalar(f64::NAN, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let zero = typed_scalar(0.0, dtype)?;
    let condition = jnp::logical_or(
        &jnp::logical_or(
            &jnp::logical_or(&jnp::isnan(&promoted[0])?, &jnp::isnan(&promoted[1])?)?,
            &jnp::logical_or(
                &jnp::less(&promoted[1], &zero)?,
                &jnp::greater(&promoted[1], &one)?,
            )?,
        )?,
        &jnp::logical_or(
            &jnp::less(&promoted[0], &zero)?,
            &jnp::greater(&promoted[0], &one)?,
        )?,
    )?;
    let inner = jnp::where_(
        &jnp::less_equal(&promoted[0], &jnp::subtract(&one, &promoted[1])?)?,
        &zero,
        &one,
    )?;
    jnp::where_(&condition, &nan, &inner)
}
