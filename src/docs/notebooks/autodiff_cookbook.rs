//! Contract facade for `docs/notebooks/autodiff_cookbook.ipynb`.

pub use crate::_src::api::{
    validate_grad_contract, validate_jacfwd_input, validate_jacfwd_output,
};
pub use crate::_src::dtypes::DType;

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "grad", "value_and_grad", "jvp", "vjp", "jacfwd", "jacrev", "hessian", "hvp", "jit",
    "vmap", "check_grads",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub reverse_mode: bool,
    pub forward_mode: bool,
    pub jacobians: bool,
    pub hessians: bool,
    pub staging: bool,
    pub batching: bool,
    pub numerical_checks: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        reverse_mode: true,
        forward_mode: true,
        jacobians: true,
        hessians: true,
        staging: true,
        batching: true,
        numerical_checks: true,
    }
}
