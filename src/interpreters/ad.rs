//! Public `jax.interpreters.ad` facade.

pub use crate::_src::ad_util::{Zero, add_jaxvals, add_jaxvals_p};
pub use crate::_src::interpreters::ad::*;

/// Names explicitly exported by `jax/interpreters/ad.py`.
pub const AD_PUBLIC_EXPORTS: &[&str] = &[
    "JVPTrace",
    "JVPTracer",
    "UndefinedPrimal",
    "Zero",
    "add_jaxvals",
    "add_jaxvals_p",
    "add_tangents",
    "backward_pass",
    "defbilinear",
    "defjvp",
    "defjvp2",
    "deflinear",
    "deflinear2",
    "get_primitive_transpose",
    "instantiate_zeros",
    "is_undefined_primal",
    "jvp",
    "jvp_jaxpr",
    "linearize",
    "primitive_jvps",
    "primitive_transposes",
    "zeros_like_aval",
];

pub fn has_ad_export(name: &str) -> bool {
    AD_PUBLIC_EXPORTS.contains(&name)
}
