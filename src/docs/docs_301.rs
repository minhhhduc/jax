//! Contract facade for the active `docs/301` directory.

pub use crate::custom_derivatives::{
    custom_jvp, custom_vjp, normalize_nondiff_argnums, validate_defjvps, CustomJvp, CustomVjp,
    SymbolicZero, zero_from_primal,
};
pub use crate::_src::custom_api_util::{
    register_custom_decorator_type, registered_custom_decorator_type_names,
    registered_custom_decorator_types, ClassIdentity, ClassToken, CustomDecoratorTypeDescriptor,
};
pub use crate::experimental::hijax::{
    bdims_at_front, control_flow_allowed_effects, instantiate_zeros, is_undefined_primal,
    linearize_from_jvp, register_hitype, unmap_avals, GradAccum, HiPrim, HiPrimitiveSpec, HiPspec,
    HiType, MappingSpec, TransformedRef, UndefinedPrimal,
};

pub const DOCS_301: &[&str] = &["custom-derivatives.md", "custom-jvp-vjp.md"];

pub const DOCS_301_EXPORTS: &[&str] = &[
    "custom_jvp",
    "custom_vjp",
    "defjvp",
    "defvjp",
    "nondiff_argnums",
    "symbolic_zeros",
    "generic_batching",
    "optimize_remat",
    "HiPrim",
    "GradAccum",
    "instantiate_zeros",
    "linearize_from_jvp",
    "vmap",
    "jit",
    "grad",
    "jvp",
    "vjp",
    "checkpoint",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Docs301Contract {
    pub custom_jvp: bool,
    pub custom_vjp: bool,
    pub nondiff_args: bool,
    pub symbolic_zeros: bool,
    pub generic_batching: bool,
    pub optimize_remat: bool,
    pub hijax: bool,
    pub gradient_accumulators: bool,
    pub linearization: bool,
    pub batching: bool,
}

pub const fn docs_301_contract() -> Docs301Contract {
    Docs301Contract {
        custom_jvp: true,
        custom_vjp: true,
        nondiff_args: true,
        symbolic_zeros: true,
        generic_batching: true,
        optimize_remat: true,
        hijax: true,
        gradient_accumulators: true,
        linearization: true,
        batching: true,
    }
}

pub fn docs_301_exported(name: &str) -> bool {
    DOCS_301_EXPORTS.contains(&name)
}
