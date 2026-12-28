//! `jax._src.scipy.stats.vonmises` (density).
//!
//! The source calls `lax.bessel_i0e`; at this layer the translated reference
//! kernel from `jax.scipy.special` is the same exponentially scaled Bessel
//! function.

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
    /// `vonmises.logpdf`.
    logpdf => logpdf_core(x: X, kappa: K),
    /// `vonmises.pdf`.
    pdf => pdf_core(x: X, kappa: K),
}

fn logpdf_core(x: &CoreIrValue, kappa: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, kappa])?;
    let x = &promoted[0];
    let kappa = &promoted[1];
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype();
    let zero = typed(0.0, dtype)?;
    let valid = jnp::greater_equal(kappa, &zero)?;
    let linear = jnp::multiply(kappa, &jnp::subtract(&jnp::cos(x)?, &jnp::sign(kappa)?)?)?;
    let normalizer = jnp::add(
        &typed((2.0 * std::f32::consts::PI).ln(), dtype)?,
        &jnp::log(&special::bessel_i0e(kappa)?)?,
    )?;
    let log_probs = jnp::subtract(&linear, &normalizer)?;
    jnp::where_(&valid, &log_probs, &typed(f32::NAN, dtype)?)
}

fn pdf_core(x: &CoreIrValue, kappa: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, kappa)?)
}
