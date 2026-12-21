//! Public `jax.stages` namespace re-exporting `jax._src.stages`.

use crate::_src::core::CoreIrError;

pub use crate::_src::compiler::CompilerOptionsContract as CompilerOptions;
pub use crate::_src::stages::{ArgInfo, Compiled, Lowered, Wrapped};

pub const STAGES_PUBLIC_EXPORTS: &[&str] = &[
    "Compiled",
    "CompilerOptions",
    "Lowered",
    "Wrapped",
    "ArgInfo",
    "Traced",
];

pub fn has_stages_export(name: &str) -> bool {
    STAGES_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
