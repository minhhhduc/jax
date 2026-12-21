//! Public facade for `jax.typing`.

use crate::_src::core::{CoreIrError, CoreIrValue};

pub use crate::_src::typing::*;

/// Runtime value counterpart of the source `ArrayLike` annotation.
pub type ArrayLike = CoreIrValue;

pub const TYPING_PUBLIC_EXPORTS: &[&str] = &["ArrayLike", "DTypeLike"];

pub fn has_typing_export(name: &str) -> bool {
    TYPING_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
