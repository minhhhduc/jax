//! Public facade for `jax.ffi`.

pub use crate::_src::ffi::*;
pub use crate::_src::core::abstract_token;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.ffi` facade.
pub const FFI_PUBLIC_EXPORTS: &[&str] = &[
    "build_ffi_lowering_function",
    "ffi_call",
    "ffi_lowering",
    "include_dir",
    "pycapsule",
    "register_ffi_target",
    "register_ffi_type_id",
    "register_ffi_type",
    "register_ffi_target_as_batch_partitionable",
    "abstract_token",
];

pub fn has_ffi_export(name: &str) -> bool {
    FFI_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
