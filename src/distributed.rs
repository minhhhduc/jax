//! Public facade for `jax.distributed`.

pub use crate::_src::distributed::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.distributed` facade.
pub const DISTRIBUTED_PUBLIC_EXPORTS: &[&str] = &["initialize", "is_initialized", "shutdown"];

pub fn has_distributed_export(name: &str) -> bool {
    DISTRIBUTED_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
