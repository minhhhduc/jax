//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/jaxpr_interpret.py`
//! (`validate_gpu_memory_space`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Matches `_raise_if_unsupported_memory_space`.
pub fn validate_gpu_memory_space(space: Option<&str>) -> Result<(), CoreIrError> {
    match space {
        None | Some("gmem" | "smem" | "tmem" | "regs") => Ok(()),
        Some(other) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported memory space: {other}"),
        ))),
    }
}
