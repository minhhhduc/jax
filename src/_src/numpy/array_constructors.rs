//! Array constructors from `jax/_src/numpy/array_constructors.py`.

use ndarray::{ArrayViewD, IxDyn};

use super::lax_numpy::device_put_core;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};

/// `jnp.array` for an already-materialized host view.
///
/// The transfer boundary is the only construction path: this returns the
/// placed device array's native handle, never a host-side value or facade.
pub fn array(values: ArrayViewD<'_, f32>) -> Result<CoreIrValue, CoreIrError> {
    device_put_core(values)
}

/// Constructs an array with an explicit shape, matching `jnp.array`'s
/// shape-size validation before the element reinterpretation reaches the
/// device boundary.
pub fn array_with_shape(
    values: ArrayViewD<'_, f32>,
    shape: Vec<usize>,
) -> Result<CoreIrValue, CoreIrError> {
    let expected = super::util::checked_shape_size(&shape)?;
    if expected != values.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "cannot reshape array of size {} into shape {shape:?}",
                values.len()
            ),
        )));
    }
    let host = ndarray::ArrayD::from_shape_vec(IxDyn(&shape), values.iter().copied().collect())
        .map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?;
    device_put_core(host.view())
}
