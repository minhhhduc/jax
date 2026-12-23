//! `jax._src.scipy.stats.gennorm` (logpdf, cdf, pdf).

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

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::lax::eval::value_as_host_array(x)?.dtype())
}

/// `gennorm.logpdf`: `log(beta/2) - lgamma(1/beta) - |x|**beta`.
pub fn logpdf(x: &CoreIrValue, beta: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, beta])?;
    let x = &promoted[0];
    let beta = &promoted[1];
    let dtype = dtype_of(x)?;
    let half_beta = jnp::multiply(&typed(0.5, dtype)?, beta)?;
    let reciprocal_beta = jnp::divide(&typed(1.0, dtype)?, beta)?;
    let abs_power = jnp::power(&jnp::abs(x)?, beta)?;
    jnp::subtract(
        &jnp::subtract(&jnp::log(&half_beta)?, &special::gammaln(&reciprocal_beta)?)?,
        &abs_power,
    )
}

/// `gennorm.cdf`: `0.5 * (1 + sign(x) * igamma(1/beta, |x|**beta))`.
pub fn cdf(x: &CoreIrValue, beta: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, beta])?;
    let x = &promoted[0];
    let beta = &promoted[1];
    let dtype = dtype_of(x)?;
    let reciprocal_beta = jnp::divide(&typed(1.0, dtype)?, beta)?;
    let abs_power = jnp::power(&jnp::abs(x)?, beta)?;
    let tail = jnp::multiply(
        &jnp::sign(x)?,
        &special::gammainc(&reciprocal_beta, &abs_power)?,
    )?;
    jnp::multiply(&typed(0.5, dtype)?, &jnp::add(&typed(1.0, dtype)?, &tail)?)
}

/// `gennorm.pdf`.
pub fn pdf(x: &CoreIrValue, beta: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, beta)?)
}
