//! Public core exports following `jax.extend.core`.
//!
//! This is a facade over existing translated core/effects modules.  Names that
//! still require Python-only primitive or dynamic-type machinery remain absent
//! until their internal implementations exist.

pub mod primitives;

pub use crate::_src::core::{
    AbstractToken, DropVar, Jaxpr, JaxprEqn, Literal, Primitive, SourceErrorClass, TraceTag, Var,
    check_jaxpr, concrete_or_error, find_top_trace, gensym, get_opaque_trace_state, jaxpr_as_fun,
    jaxprs_in_params, mapped_aval, new_jaxpr_eqn, nonempty_axis_env, primal_dtype_to_tangent_dtype,
    set_current_trace, subjaxprs, take_current_trace, unmapped_aval, valid_jaxtype,
};
#[allow(non_upper_case_globals)]
pub const array_types: &[&str] = &["NdArrayValue", "TypedNdArray"];
pub use crate::_src::core::{
    unsafe_am_i_under_a_jit as unsafe_am_i_under_a_jit_DO_NOT_USE,
    unsafe_am_i_under_a_vmap as unsafe_am_i_under_a_vmap_DO_NOT_USE,
    unsafe_get_axis_names as unsafe_get_axis_names_DO_NOT_USE,
};
pub use crate::_src::effects::{Effect, Effects, no_effects};
pub use crate::_src::linear_util::DebugInfo;

/// Source `Jaxpr` is exported under both names.
pub use crate::_src::core::Jaxpr as ClosedJaxpr;
pub use crate::_src::lax::eval_jaxpr::{
    create_call_primitive, eval_jaxpr_transpose, register_call_primitive_rules,
};

/// Source `Token` is the abstract token aval in the Rust representation.
pub type Token = AbstractToken;

/// The Python exception classes map to the shared source-error taxonomy.
#[allow(non_upper_case_globals)]
pub const JaxprTypeError: SourceErrorClass = SourceErrorClass::JaxprTypeError;
#[allow(non_upper_case_globals)]
pub const InconclusiveDimensionOperation: SourceErrorClass =
    SourceErrorClass::InconclusiveDimensionOperation;

/// Names explicitly exported by `jax/extend/core/__init__.py`.
pub const CORE_PUBLIC_EXPORTS: &[&str] = &[
    "array_types",
    "AbstractToken",
    "DebugInfo",
    "DropVar",
    "Effect",
    "Effects",
    "InconclusiveDimensionOperation",
    "ClosedJaxpr",
    "Jaxpr",
    "JaxprEqn",
    "JaxprTypeError",
    "Literal",
    "Primitive",
    "Token",
    "TraceTag",
    "Var",
    "check_jaxpr",
    "concrete_or_error",
    "find_top_trace",
    "gensym",
    "get_opaque_trace_state",
    "jaxpr_as_fun",
    "jaxprs_in_params",
    "mapped_aval",
    "new_jaxpr_eqn",
    "no_effects",
    "nonempty_axis_env_DO_NOT_USE",
    "primal_dtype_to_tangent_dtype",
    "set_current_trace",
    "subjaxprs",
    "take_current_trace",
    "unmapped_aval",
    "unsafe_am_i_under_a_jit_DO_NOT_USE",
    "unsafe_am_i_under_a_vmap_DO_NOT_USE",
    "unsafe_get_axis_names_DO_NOT_USE",
    "valid_jaxtype",
    "create_call_primitive",
    "eval_jaxpr_transpose",
    "register_call_primitive_rules",
    "primitives",
];

pub fn has_core_export(name: &str) -> bool {
    CORE_PUBLIC_EXPORTS.contains(&name)
}
