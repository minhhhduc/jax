//! Source translation of `jax/experimental/mosaic/gpu/constraints.py`
//! (`MemorySpace`, `Swizzle`, `SmemTransforms`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_KIND: &str = "mosaic_gpu_constraints";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    Reg,
    Smem,
    Tmem,
}

/// Shared-memory transforms matching `SMEMTransforms`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmemTransforms {
    pub tiling: Option<Vec<usize>>,
    pub swizzle: Option<usize>,
}

impl SmemTransforms {
    pub fn new(tiling: Option<Vec<usize>>, swizzle: Option<usize>) -> Result<Self, CoreIrError> {
        if let Some(s) = swizzle
            && !matches!(s, 32 | 64 | 128)
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Swizzle {s} is not supported. Only 32, 64 and 128 are accepted."),
            )));
        }
        Ok(Self { tiling, swizzle })
    }
}
