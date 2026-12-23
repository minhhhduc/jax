//! Public facade for `jax.flatten_util`.

pub use crate::_src::flatten_util::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.flatten_util` facade.
pub const FLATTEN_UTIL_PUBLIC_EXPORTS: &[&str] = &["ravel_rusttree"];

pub fn has_flatten_util_export(name: &str) -> bool {
    FLATTEN_UTIL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
