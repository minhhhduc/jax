//! Source translation of `jax/_src/pallas/mosaic/sc_primitives.py`
//! (`load` primitive metadata and mask validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const LOAD_PRIMITIVE_NAME: &str = "load";

/// Validates a SparseCore masked load's `mask` dtype and shape against `ref_shape`.
pub fn validate_load_mask(
    ref_shape: &[usize],
    mask_shape: &[usize],
    mask_dtype: DType,
) -> Result<(), CoreIrError> {
    if mask_dtype != DType::Bool {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Mask must be a boolean array, got {mask_dtype:?}"),
        )));
    }
    if mask_shape != ref_shape {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Mask must have shape {ref_shape:?}, got {mask_shape:?}"),
        )));
    }
    Ok(())
}
