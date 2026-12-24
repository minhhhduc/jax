//! Public facade for `jax.custom_derivatives`.

pub use crate::_src::custom_derivatives::*;
pub use crate::_src::ad_util::{SymbolicZero, zero_from_primal};

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.custom_derivatives` facade.
pub const CUSTOM_DERIVATIVES_PUBLIC_EXPORTS: &[&str] = &[
    "_sum_tangents",
    "_zeros_like_rusttree",
    "closure_convert",
    "custom_gradient",
    "custom_jvp",
    "custom_jvp_call_p",
    "custom_vjp",
    "custom_vjp_call_p",
    "custom_vjp_primal_tree_values",
    "CustomVJPPrimal",
    "linear_call",
    "remat_opt_p",
    "SymbolicZero",
    "zero_from_primal",
];

pub fn has_custom_derivatives_export(name: &str) -> bool {
    CUSTOM_DERIVATIVES_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
