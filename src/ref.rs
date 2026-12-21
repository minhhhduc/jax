//! Public `jax.ref` namespace re-exporting `jax._src.ref`.

pub use crate::_src::r#ref::*;
pub use crate::_src::state::types::AbstractRef;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.ref` facade.
pub const REF_PUBLIC_EXPORTS: &[&str] = &[
    "AbstractRef",
    "Ref",
    "addupdate",
    "free_ref",
    "freeze",
    "get",
    "new_ref",
    "empty_ref",
    "set",
    "swap",
];

pub fn has_ref_export(name: &str) -> bool {
    REF_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
