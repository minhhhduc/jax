//! Public facade for `jax.dlpack`.

pub use crate::_src::dlpack::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.dlpack` facade.
pub const DLPACK_PUBLIC_EXPORTS: &[&str] = &["from_dlpack", "is_supported_dtype"];

pub fn has_dlpack_export(name: &str) -> bool {
    DLPACK_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
