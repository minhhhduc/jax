//! Contract mapping for the `docs/autodidax2_part1.ipynb` cells.

pub use jax::_src::autodidax2_part1::{
    add, add_dual, build_jaxpr, derivative, eval_jaxpr, foo, foo_dual, jvp, mul_dual,
    nth_order_derivative, Autodidax2Error, DualNumber, ErrorKind, Op, Value,
};

pub const PRIMITIVES: [&str; 2] = ["add", "mul"];
pub const SAMPLE_INPUT: f64 = 2.0;
pub const SAMPLE_TANGENT: f64 = 1.0;
pub const CONSTANT_OFFSET: f64 = 3.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub context_sensitive_interpretation: bool,
    pub tagged_dual_numbers: bool,
    pub staging_and_evaluation: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        context_sensitive_interpretation: true,
        tagged_dual_numbers: true,
        staging_and_evaluation: true,
    }
}
