//! Contract mapping for the `docs/array_refs.ipynb` cells.

use jax::_src::core::CoreIrError;

pub use jax::_src::array_refs::{
    array_ref, normalize_indexer, validate_gradient_binding, validate_ref_call, GradientBinding,
    RefCallContract,
};
pub use jax::_src::r#ref::{addupdate, freeze, free_ref, get, set, swap, Ref};

pub const INITIAL_VECTOR_SHAPE: [usize; 1] = [3];
pub const MICRO_BATCH_COUNT: usize = 5;
pub const MICRO_BATCH_SIZE: usize = 7;
pub const NUM_LAYERS: usize = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub numpy_style_indexing: bool,
    pub jit_and_grad_compatible: bool,
    pub closed_over_ref_is_impure: bool,
    pub vjp_requires_gradient_binding: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        numpy_style_indexing: true,
        jit_and_grad_compatible: true,
        closed_over_ref_is_impure: true,
        vjp_requires_gradient_binding: true,
    }
}

pub fn new_ref<T>(initial: T) -> Result<Ref<T>, CoreIrError> {
    array_ref(initial)
}
