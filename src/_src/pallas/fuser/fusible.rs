//! Source translation of `jax/_src/pallas/fuser/fusible.py`
//! (`DISABLE_NESTED_FUSE` and `Fusible` batching/metadata rules).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Config state name matching `pallas_fuser_disable_nested_fuse`.
pub const DISABLE_NESTED_FUSE_CONFIG: &str = "pallas_fuser_disable_nested_fuse";

/// Checks `Fusible.batch` precondition: only trivial batch size 1 is supported.
pub fn validate_fusible_batch_size(axis_size: usize) -> Result<(), CoreIrError> {
    if axis_size != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Fusible does not support non-trivial batching",
        )));
    }
    Ok(())
}

/// Metadata stored on a `Fusible` higher-order primitive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusibleMeta {
    pub num_consts: usize,
    pub num_in_avals: usize,
    pub output_fusion_prefix: bool,
}

impl FusibleMeta {
    pub fn new(num_consts: usize, num_in_avals: usize, output_fusion_prefix: bool) -> Self {
        Self {
            num_consts,
            num_in_avals,
            output_fusion_prefix,
        }
    }
}
