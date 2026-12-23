//! Contract facade for `docs/hijax_custom_derivatives.ipynb`.

pub use crate::_src::hijax_examples::{
    clip_gradient, fixed_point, newton_sqrt, positive_function_derivative, sin_times_y,
    sin_times_y_jvp, sin_times_y_vjp, stable_log1pexp, stable_log1pexp_derivative,
    DerivativeRuleContract,
};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "SinTimesY", "Log1pExp", "FOnRPlus", "ClipGradient", "FixedPoint", "Square", "Mul",
    "Sin", "SinAD", "Noisy", "G", "MulV", "FPt", "Mul2", "Mul3", "Sin2",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub custom_jvp: bool,
    pub custom_vjp: bool,
    pub batching: bool,
    pub linearization: bool,
    pub residuals: bool,
    pub zero_cotangents: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        custom_jvp: true,
        custom_vjp: true,
        batching: true,
        linearization: true,
        residuals: true,
        zero_cotangents: true,
    }
}
