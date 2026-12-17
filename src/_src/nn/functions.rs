//! Numerically stable activation helpers from `jax/_src/nn/functions.py`.

use crate::_src::core::{CoreIrValue, SourceError};
use crate::numpy::lax_numpy as jnp;

fn scalar(value: f32) -> Result<CoreIrValue, SourceError> {
    let array =
        crate::_src::host_array::HostArray::scalar(crate::_src::host_array::HostScalar::F32(value))
            .map_err(|error| {
                SourceError::new(
                    crate::_src::core::SourceErrorClass::ValueError,
                    error.to_string(),
                )
            })?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// Source `log1mexp`: stable `log(1 - exp(-x))`, undefined for `x < 0`.
pub fn log1mexp(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    let threshold = scalar(std::f32::consts::LN_2)?;
    let below = jnp::less(x, &threshold).map_err(source_error)?;
    let neg_x = jnp::negative(x).map_err(source_error)?;
    let expm1 = jnp::expm1(&neg_x).map_err(source_error)?;
    let branch_low =
        jnp::log(&jnp::negative(&expm1).map_err(source_error)?).map_err(source_error)?;
    let exp = jnp::exp(&neg_x).map_err(source_error)?;
    let branch_high =
        jnp::log1p(&jnp::negative(&exp).map_err(source_error)?).map_err(source_error)?;
    jnp::where_(&below, &branch_low, &branch_high).map_err(source_error)
}

fn source_error(error: crate::_src::core::CoreIrError) -> SourceError {
    match error {
        crate::_src::core::CoreIrError::Source(error) => error,
        other => SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            other.to_string(),
        ),
    }
}
