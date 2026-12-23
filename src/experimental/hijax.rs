//! Port of `jax/experimental/hijax.py`.

use crate::_src::core::CoreIrError;

pub use crate::_src::hijax::*;

pub const HIJAX_PUBLIC_EXPORTS: &[&str] = &[
    "AbstractRef",
    "AbstractValue",
    "GradAccum",
    "HiPrim",
    "HiPspec",
    "HiType",
    "MappingSpec",
    "NullAccum",
    "RefAccum",
    "ShapedArray",
    "TransformedRef",
    "ValAccum",
    "Zero",
    "aval_method",
    "aval_property",
    "bdims_at_front",
    "control_flow_allowed_effects",
    "instantiate_zeros",
    "is_undefined_primal",
    "jvp_from_lin",
    "linearize_from_jvp",
    "register_hitype",
    "unmap_avals",
    "vjp_from_jvp",
    "vjp_from_lin",
    "vmap_rule",
];

pub fn has_hijax_export(name: &str) -> bool {
    HIJAX_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
