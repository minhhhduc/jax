//! Source translation of `jax/_src/pallas/fuser/shard_map_fusion.py`
//! (per-shard block containment checks).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

/// Validates that each pulled block size fits inside its corresponding local shard size.
pub fn validate_shard_block_containment(
    aval_shape: &[usize],
    shard_sizes: &[usize],
    block_sizes: &[usize],
) -> Result<(), CoreIrError> {
    for (d, (&s_size, &b)) in shard_sizes.iter().zip(block_sizes.iter()).enumerate() {
        if b > s_size {
            return Err(not_implemented(format!(
                "Cannot fuse outer operation across shard_map: dimension {d} of value with shape {aval_shape:?} requires block of size {b}, which exceeds local shard size {s_size}."
            )));
        }
    }
    Ok(())
}
