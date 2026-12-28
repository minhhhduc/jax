//! `jax._src.scipy.stats.betabinom` (logpmf and pmf).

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

super::wrap_stats_ops! {
    /// `betabinom.logpmf`.
    logpmf => logpmf_core(k: K, n: N, a: A, b: B, loc: L),
    /// `betabinom.pmf`.
    pmf => pmf_core(k: K, n: N, a: A, b: B, loc: L),
}

fn logpmf_core(
    k: &CoreIrValue,
    n: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, n, a, b, loc])?;
    let k = &promoted[0];
    let n = &promoted[1];
    let a = &promoted[2];
    let b = &promoted[3];
    let loc = &promoted[4];
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(k)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let y = jnp::subtract(k, loc)?;
    let combiln = jnp::negative(&jnp::add(
        &jnp::log1p(n)?,
        &special::betaln(
            &jnp::add(&jnp::subtract(n, &y)?, &one)?,
            &jnp::add(&y, &one)?,
        )?,
    )?)?;
    let beta_lns = jnp::subtract(
        &special::betaln(&jnp::add(&y, a)?, &jnp::add(&jnp::subtract(n, &y)?, b)?)?,
        &special::betaln(a, b)?,
    )?;
    let log_probs = jnp::add(&combiln, &beta_lns)?;
    let zero_case = jnp::logical_and(&jnp::equal(&y, &zero)?, &jnp::equal(n, &zero)?)?;
    let log_probs = jnp::where_(&zero_case, &zero, &log_probs)?;

    let support = jnp::logical_or(
        &jnp::logical_or(&jnp::less(&y, &zero)?, &jnp::greater(&y, n)?)?,
        &jnp::not_equal(&jnp::floor(&y)?, &y)?,
    )?;
    let log_probs = jnp::where_(&support, &typed(f32::NEG_INFINITY, dtype)?, &log_probs)?;

    let invalid = jnp::logical_or(
        &jnp::logical_or(&jnp::less(n, &zero)?, &jnp::less_equal(a, &zero)?)?,
        &jnp::less_equal(b, &zero)?,
    )?;
    jnp::where_(&invalid, &typed(f32::NAN, dtype)?, &log_probs)
}

fn pmf_core(
    k: &CoreIrValue,
    n: &CoreIrValue,
    a: &CoreIrValue,
    b: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, n, a, b, loc)?)
}
