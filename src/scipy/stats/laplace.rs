//! `jax._src.scipy.stats.laplace`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::numpy::lax_numpy as jnp;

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

/// `laplace.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let linear_term = jnp::divide(&jnp::abs(&jnp::subtract(x, loc)?)?, scale)?;
    let normalizer = jnp::log(&jnp::multiply(&typed(2.0, dtype)?, scale)?)?;
    jnp::negative(&jnp::add(&linear_term, &normalizer)?)
}

/// `laplace.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `laplace.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::lax::eval::value_as_host_array(x)?.dtype();
    let half = typed(0.5, dtype)?;
    let one = typed(1.0, dtype)?;
    let diff = jnp::divide(&jnp::subtract(x, loc)?, scale)?;
    let half_exp = jnp::multiply(&half, &jnp::exp(&jnp::negative(&jnp::abs(&diff)?)?)?)?;
    let negative = jnp::less(&diff, &typed(0.0, dtype)?)?;
    jnp::where_(&negative, &half_exp, &jnp::subtract(&one, &half_exp)?)
}
