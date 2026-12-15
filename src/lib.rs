//! Rust translation of JAX. Translation coverage is tracked in docs/migration.
pub extern crate inventory;
extern crate self as jax;
pub mod _src;
pub mod array;
pub mod avals;
pub mod experimental;
pub mod lax;
pub mod macros;
pub mod monitoring;
pub mod stages;
pub mod tree;
pub mod tree_util;
pub mod version;

pub use crate::_src::api::{
    ApiDiffProvider, DisableJitGuard, GradOptions, JitOptions, JittedFunction, NamedScopeGuard,
    NotSpecified, clear_caches, current_named_scope_stack, disable_jit, eval_shape, grad, hessian,
    is_jit_disabled, jacfwd, jacobian, jacrev, jit, jvp, linear_transpose, linearize, make_jaxpr,
    named_scope, value_and_grad, vjp, vmap,
};
pub use crate::_src::array::{
    Array, ArrayData, ArrayRuntimeProvider, array_val, as_array, default_array_provider,
};
pub use crate::_src::core::ShapeDtypeStruct;
pub use crate::_src::custom_derivatives::{CustomJvp, CustomVjp, custom_gradient};
