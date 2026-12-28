//! `jax._src.scipy.stats.geom` (logpmf and pmf).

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
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(k)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let x = jnp::subtract(k, loc)?;
    let log_probs = jnp::add(
        &special::xlog1py(&jnp::subtract(&x, &one)?, &jnp::negative(p)?)?,
        &jnp::log(p)?,
    )?;
    let invalid = jnp::logical_or(
        &jnp::less_equal(&x, &zero)?,
        &jnp::not_equal(&jnp::remainder(&x, &one)?, &zero)?,
    )?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&invalid, &neg_inf, &log_probs)
}

fn pmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, p, loc)?)
}
