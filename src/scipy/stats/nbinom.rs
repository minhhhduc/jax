//! `jax._src.scipy.stats.nbinom` (logpmf and pmf).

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
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(k)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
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
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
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
