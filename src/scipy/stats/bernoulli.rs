//! `jax._src.scipy.stats.bernoulli`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::lax::eval::value_as_host_array(x)?.dtype())
}

fn typed(value: f32, dtype: crate::_src::dtypes::DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

fn scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(
        Arc::new(HostArray::scalar(HostScalar::F32(value)).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?) as CoreIrValue,
    )
}

/// `bernoulli.logpmf`.
pub fn logpmf(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let zero = scalar(0.0)?;
    let one = scalar(1.0)?;
    let x = jnp::subtract(k, loc)?;
    let log_probs = jnp::add(
        &special::xlogy(&x, p)?,
        &special::xlog1py(&jnp::subtract(&one, &x)?, &jnp::negative(p)?)?,
    )?;
    let condition = jnp::logical_or(
        &jnp::logical_or(&jnp::less(&x, &zero)?, &jnp::greater(&x, &one)?)?,
        &jnp::not_equal(&jnp::remainder(&x, &one)?, &zero)?,
    )?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype_of(k)?)?;
    jnp::where_(&condition, &neg_inf, &log_probs)
}

/// `bernoulli.pmf`.
pub fn pmf(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, p, loc)?)
}

/// `bernoulli.cdf`.
pub fn cdf(k: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = scalar(0.0)?;
    let one = scalar(1.0)?;
    let dtype = dtype_of(k)?;
    let nan = typed(f32::NAN, dtype)?;
    let nan_cond = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(k)?, &jnp::isnan(p)?)?,
        &jnp::logical_or(&jnp::less(p, &zero)?, &jnp::greater(p, &one)?)?,
    )?;
    let conds = vec![
        nan_cond,
        jnp::less(k, &zero)?,
        jnp::logical_and(&jnp::greater_equal(k, &zero)?, &jnp::less(k, &one)?)?,
        jnp::greater_equal(k, &one)?,
    ];
    let vals = vec![
        nan,
        typed(0.0, dtype)?,
        jnp::subtract(&one, p)?,
        typed(1.0, dtype)?,
    ];
    jnp::select(&conds, &vals, &scalar(0.0)?)
}

/// `bernoulli.ppf`.
pub fn ppf(q: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = dtype_of(q)?;
    let nan = typed(f32::NAN, dtype)?;
    let one = typed(1.0, dtype)?;
    let zero = typed(0.0, dtype)?;
    let condition = jnp::logical_or(
        &jnp::logical_or(
            &jnp::logical_or(&jnp::isnan(q)?, &jnp::isnan(p)?)?,
            &jnp::logical_or(&jnp::less(p, &zero)?, &jnp::greater(p, &one)?)?,
        )?,
        &jnp::logical_or(&jnp::less(q, &zero)?, &jnp::greater(q, &one)?)?,
    )?;
    let inner = jnp::where_(&jnp::less_equal(q, &jnp::subtract(&one, p)?)?, &zero, &one)?;
    jnp::where_(&condition, &nan, &inner)
}
