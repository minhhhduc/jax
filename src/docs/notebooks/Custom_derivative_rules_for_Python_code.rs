//! Contract facade for `docs/notebooks/Custom_derivative_rules_for_Python_code.ipynb`.

pub use crate::_src::custom_derivatives::{
    custom_jvp, custom_vjp, normalize_nondiff_argnums, validate_defjvps, CustomJvp, CustomVjp,
};
pub use crate::_src::hijax_examples::{
    clip_gradient, fixed_point, newton_sqrt, positive_function_derivative, sin_times_y,
    sin_times_y_jvp, sin_times_y_vjp, stable_log1pexp, stable_log1pexp_derivative,
    DerivativeRuleContract,
};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "custom_jvp", "custom_vjp", "defjvp", "defvjp", "nondiff_argnums", "symbolic_zeros",
    "grad", "jvp", "vjp", "vmap", "checkpoint",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub custom_jvp: bool,
    pub custom_vjp: bool,
    pub nondiff_args: bool,
    pub symbolic_zeros: bool,
    pub batching: bool,
    pub implicit_differentiation: bool,
    pub checkpointing: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        custom_jvp: true,
        custom_vjp: true,
        nondiff_args: true,
        symbolic_zeros: true,
        batching: true,
        implicit_differentiation: true,
        checkpointing: true,
    }
}
