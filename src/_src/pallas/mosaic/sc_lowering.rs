//! Source translation of `jax/_src/pallas/mosaic/sc_lowering.py`
//! (SparseCore kernel type registration constants).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::pallas::mosaic::core::CoreType;

/// Kernel types registered for SparseCore lowering rules.
pub const SC_KERNEL_TYPES: [CoreType; 2] = [CoreType::ScScalarSubcore, CoreType::ScVectorSubcore];

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Source `_check_aval_is_supported`, before SparseCore native lowering.
pub fn validate_aval_is_supported(
    caller: &str,
    dtype: DType,
    shape: &[usize],
    supported_shapes: &[Vec<usize>],
) -> Result<(), CoreIrError> {
    if supported_shapes.iter().any(|candidate| candidate == shape) {
        return Ok(());
    }
    if supported_shapes.is_empty() {
        return Err(not_implemented(format!(
            "{caller} does not support {dtype} arrays"
        )));
    }
    let shapes = supported_shapes
        .iter()
        .map(|value| format!("{value:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(not_implemented(format!(
        "{caller} only supports {dtype} arrays of shapes [{shapes}], got {shape:?}"
    )))
}

/// Native SparseCore lowering remains a provider boundary.
pub fn lowering_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
