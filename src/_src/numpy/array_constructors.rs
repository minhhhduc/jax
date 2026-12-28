//! Array constructors from `jax/_src/numpy/array_constructors.py`.

use crate::_src::core::CoreIrValue;
use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::NdArrayValue;

pub fn array(values: Vec<f32>) -> CoreIrValue {
    std::sync::Arc::new(NdArrayValue::from_vec_f32(values)) as CoreIrValue
}

/// Constructs a host array with an explicit shape, matching `jnp.array`'s
/// shape-size validation before lowering to the native boundary.
pub fn array_with_shape(values: Vec<f32>, shape: Vec<usize>) -> Result<CoreIrValue, CoreIrError> {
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
    let array = NdArrayValue::from_storage(shape, crate::_src::ndarray_host::NdArrayStorage::F32(values))
        .map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}
