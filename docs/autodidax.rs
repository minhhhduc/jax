//! Contract mapping for the `docs/autodidax.ipynb` cells.

pub use jax::_src::autodidax::{
    abstract_eval, broadcast_params, jit_contract, jaxpr_type_repr, primitive, reduce_sum_params,
    transpose_params, validate_cond, validate_grad, validate_jvp, validate_vjp, validate_vmap,
    Atom, JaxprBuilder, Lit, ShapedArray, ADD_P, BROADCAST_P, COND_P, GREATER_P, REDUCE_SUM_P,
    TRANSPOSE_P, XLA_CALL_P,
};

pub const NOTEBOOK_PRIMITIVE_COUNT: usize = 12;
pub const TRACE_TRANSFORMS: [&str; 8] = [
    "jvp", "vmap", "jacfwd", "jit", "partial_eval", "cond", "vjp", "grad",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub context_tracing: bool,
    pub transformation_composition: bool,
    pub native_lowering_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        context_tracing: true,
        transformation_composition: true,
        native_lowering_boundary: true,
    }
}
