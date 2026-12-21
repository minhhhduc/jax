//! `jax._src.scipy.stats.poisson` (logpmf, pmf, cdf).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::_src::scipy::stats::promote_args_inexact;
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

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

fn typed(value: f32, dtype: crate::_src::dtypes::DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

/// `poisson.logpmf`.
///
/// The source's integrality test uses `round(x) != x`; here `floor(x) == x`
/// is the equivalent support predicate for the same values.
pub fn logpmf(
    k: &CoreIrValue,
    mu: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, mu, loc])?;
    let k = &promoted[0];
    let mu = &promoted[1];
    let loc = &promoted[2];
    let dtype = crate::_src::lax::eval::value_as_host_array(k)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let x = jnp::subtract(k, loc)?;
    let log_probs = jnp::subtract(
        &jnp::subtract(
            &special::xlogy(&x, mu)?,
            &special::gammaln(&jnp::add(&x, &one)?)?,
        )?,
        mu,
    )?;
    let integral = jnp::equal(&jnp::floor(&x)?, &x)?;
    let in_support = jnp::logical_and(&jnp::greater_equal(&x, &zero)?, &integral)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&in_support, &log_probs, &neg_inf)
}

/// `poisson.pmf`.
pub fn pmf(
    k: &CoreIrValue,
    mu: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, mu, loc)?)
}

/// `poisson.cdf`.
pub fn cdf(
    k: &CoreIrValue,
    mu: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, mu, loc])?;
    let k = &promoted[0];
    let mu = &promoted[1];
    let loc = &promoted[2];
    let dtype = crate::_src::lax::eval::value_as_host_array(k)?.dtype();
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let x = jnp::subtract(k, loc)?;
    let shape = jnp::floor(&jnp::add(&one, &x)?)?;
    let p = special::gammaincc(&shape, mu)?;
    jnp::where_(&jnp::less(&x, &zero)?, &zero, &p)
}
