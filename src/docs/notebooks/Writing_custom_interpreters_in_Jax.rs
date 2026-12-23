//! Contract facade for `docs/notebooks/Writing_custom_interpreters_in_Jax.ipynb`.

pub use crate::_src::autodidax::*;
pub use crate::_src::dtypes::DType;
pub use crate::interpreters::{ad, batching, partial_eval};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "make_jaxpr", "eval_jaxpr", "Primitive.bind", "inverse", "jit", "grad", "vmap",
    "safe_map",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub jaxpr_inspection: bool,
    pub forward_evaluation: bool,
    pub reverse_interpretation: bool,
    pub primitive_registry: bool,
    pub transform_composition: bool,
    pub native_lowering_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        jaxpr_inspection: true,
        forward_evaluation: true,
        reverse_interpretation: true,
        primitive_registry: true,
        transform_composition: true,
        native_lowering_boundary: true,
    }
}
