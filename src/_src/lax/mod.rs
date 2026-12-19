//! Upstream `jax/_src/lax` modules.
pub mod _reduction_order;
pub mod ann;
pub mod bessel;
pub mod control_flow;
pub mod convolution;
pub mod digamma;
pub mod double_word;
pub mod erf;
pub mod eval;
pub mod eval_jaxpr;
pub mod exp_log;
pub mod fft;
#[allow(clippy::module_inception)]
pub mod lax;
pub mod lgamma;
pub mod linalg;
pub mod other;
pub mod parallel;
pub mod scaled_dot;
pub mod slicing;
pub mod special;
pub mod trig;
pub mod utils;
pub mod windowed_reductions;
