//! Public core exports following `jax.extend.core`.
//!
//! This is a facade over existing translated core/effects modules.  Names that
//! still require Python-only primitive or dynamic-type machinery remain absent
//! until their internal implementations exist.

pub mod primitives;

pub use crate::_src::core::{
    AbstractToken, DropVar, Jaxpr, JaxprEqn, Literal, Primitive, TraceTag, Var, check_jaxpr,
    find_top_trace, gensym, get_opaque_trace_state, jaxpr_as_fun, jaxprs_in_params, mapped_aval,
    new_jaxpr_eqn, nonempty_axis_env, primal_dtype_to_tangent_dtype, set_current_trace, subjaxprs,
    take_current_trace, unmapped_aval, valid_jaxtype,
};
pub use crate::_src::core::{
    unsafe_am_i_under_a_jit as unsafe_am_i_under_a_jit_DO_NOT_USE,
    unsafe_am_i_under_a_vmap as unsafe_am_i_under_a_vmap_DO_NOT_USE,
    unsafe_get_axis_names as unsafe_get_axis_names_DO_NOT_USE,
};
pub use crate::_src::effects::{Effect, Effects, no_effects};
pub use crate::_src::linear_util::DebugInfo;

/// Source `Jaxpr` is exported under both names.
pub use crate::_src::core::Jaxpr as ClosedJaxpr;
