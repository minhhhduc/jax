//! Source translation of `jax/_src/pallas/mosaic_gpu/primitives.py`
//! (`WARP_SIZE`, `WARPGROUP_SIZE`, and `check_ref_is_abstract_ref`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const WARP_SIZE: usize = 32;
pub const WARPGROUP_SIZE: usize = 128;

/// Matches `_check_ref` reference-type validation.
pub fn check_ref_is_abstract_ref(is_ref: bool, name: &str, aval_repr: &str) -> Result<(), CoreIrError> {
    if !is_ref {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("{name} must be a reference, got {aval_repr}"),
        )));
    }
    Ok(())
}
