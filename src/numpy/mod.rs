//! Upstream `jax/numpy` translation.
//!
//! `jax.numpy` re-exports the public array API implemented in
//! [`lax_numpy`], mirroring `jax/numpy/__init__.py`.

use crate::_src::core::CoreIrError;

mod array_api;
pub mod fft;
pub mod lax_numpy;
pub mod linalg;

#[allow(non_camel_case_types)]
pub type ndarray = crate::Array;

pub use array_api::{
    IntoPublicArray, NumpyOperand, abs, add, arange, array, cos, divide, dot, exp, linspace, log,
    matmul, maximum, mean, minimum, multiply, negative, ones, reshape, sin, sqrt, subtract, sum,
    transpose, try_abs, try_add, try_arange, try_array, try_cos, try_divide, try_dot, try_exp,
    try_linspace, try_log, try_matmul, try_maximum, try_mean, try_minimum, try_multiply,
    try_negative, try_ones, try_reshape, try_sin, try_sqrt, try_subtract, try_sum, try_transpose,
    try_where_, try_zeros, where_, zeros,
};
pub use lax_numpy::*;

pub const NUMPY_PUBLIC_MODULES: &[&str] = &["fft", "linalg"];

pub fn has_numpy_module(name: &str) -> bool {
    NUMPY_PUBLIC_MODULES.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
