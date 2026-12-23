//! Public facade for `jax.custom_batching`.

pub use crate::_src::custom_batching::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.custom_batching` facade.
pub const CUSTOM_BATCHING_PUBLIC_EXPORTS: &[&str] = &["custom_vmap", "sequential_vmap"];

pub fn has_custom_batching_export(name: &str) -> bool {
    CUSTOM_BATCHING_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
