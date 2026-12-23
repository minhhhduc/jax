//! Contract facade for `docs/notebooks/thinking_in_jax.ipynb`.

pub use crate::_src::api::{
    validate_grad_contract, validate_jacfwd_input, validate_jacfwd_output,
    validate_vmap_axis_size,
};
pub use crate::_src::dtypes::DType;

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "Array", "jit", "grad", "jacobian", "jacfwd", "jacrev", "random", "devices",
    "sharding", "debug.print",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub immutable_arrays: bool,
    pub jit_staging: bool,
    pub autodiff_composition: bool,
    pub random_key_discipline: bool,
    pub sharding_metadata: bool,
    pub debug_callbacks: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        immutable_arrays: true,
        jit_staging: true,
        autodiff_composition: true,
        random_key_discipline: true,
        sharding_metadata: true,
        debug_callbacks: true,
    }
}
