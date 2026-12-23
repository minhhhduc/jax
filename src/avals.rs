//! Public `jax.avals` namespace re-exporting `jax._src.avals`.

use crate::_src::core::CoreIrError;

pub use crate::_src::avals::*;

pub const AVALS_PUBLIC_EXPORTS: &[&str] = &[
    "AvalDType",
    "MeshAxis",
    "bf16",
    "bool",
    "bool_",
    "c64",
    "c128",
    "f16",
    "f32",
    "f64",
    "float0",
    "i2",
    "i4",
    "i8",
    "i16",
    "i32",
    "i64",
    "u2",
    "u4",
    "u8",
    "u16",
    "u32",
    "u64",
];

pub fn has_avals_export(name: &str) -> bool {
    AVALS_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
