//! Public facade for `jax.core`.

use crate::_src::core::CoreIrError;

pub use crate::_src::core::*;

pub const CORE_PUBLIC_EXPORTS: &[&str] = &[
    "AbstractValue",
    "Atom",
    "ParamDict",
    "ShapedArray",
    "Trace",
    "Tracer",
    "Value",
    "ensure_compile_time_eval",
    "eval_context",
    "eval_jaxpr",
    "max_dim",
    "min_dim",
    "pytype_aval_mappings",
];

pub fn has_core_export(name: &str) -> bool {
    CORE_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
