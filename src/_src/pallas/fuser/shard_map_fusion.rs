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
    if shard_sizes.len() != block_sizes.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "shard and block shapes must have the same rank, got {} and {}",
                shard_sizes.len(),
                block_sizes.len()
            ),
        )));
    }
    for (d, (&s_size, &b)) in shard_sizes.iter().zip(block_sizes.iter()).enumerate() {
        if b > s_size {
            return Err(not_implemented(format!(
                "Cannot fuse outer operation across shard_map: dimension {d} of value with shape {aval_shape:?} requires block of size {b}, which exceeds local shard size {s_size}."
            )));
        }
    }
    Ok(())
}

/// Validate the non-native restrictions of `fuse_shard_map_jaxpr`.
pub fn validate_shard_map_contract(
    explicit_mesh_axes: bool,
    array_values_only: bool,
    has_outer_effects: bool,
    has_inner_non_fusible_effects: bool,
    outer_scalar_prefetch: bool,
) -> Result<(), CoreIrError> {
    if !explicit_mesh_axes {
        return Err(not_implemented(
            "fuse only supports shard_map over Explicit mesh axes.",
        ));
    }
    if !array_values_only {
        return Err(not_implemented(
            "fuse with shard_map only supports array values, not Refs or tokens.",
        ));
    }
    if has_outer_effects || has_inner_non_fusible_effects {
        return Err(not_implemented(
            "fuse with shard_map does not support side effects outside the fusible.",
        ));
    }
    if outer_scalar_prefetch {
        return Err(not_implemented(
            "fuse with shard_map does not support scalar prefetch in outer operations.",
        ));
    }
    Ok(())
}

pub fn fuse_shard_map_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.fuse_shard_map_jaxpr (jaxpr tracing)",
    }
}

pub fn fuse_shard_map_jaxpr_boundary() -> CoreIrError {
    fuse_shard_map_boundary()
}

pub fn fuse_shard_map_jaxpr() -> CoreIrError {
    fuse_shard_map_jaxpr_boundary()
}
