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
    IntoPublicArray, NumpyOperand, abs, add, all, any, arange, arccos, arccosh, arcsin, arcsinh,
    arctan, arctan2, arctanh, argmax, argmin, array, astype, atleast_1d, atleast_2d, atleast_3d,
    broadcast_to, cbrt, ceil, clip, concat, cos, cosh, diag, diagflat, divide, dot, equal, exp,
    exp2, expand_dims, expm1, eye_array, fliplr, flipud, floor, floor_divide, fmax, fmin, fmod,
    full_array, full_like, greater, greater_equal, hypot, less, less_equal, linspace, log, log1p,
    log2, logaddexp, logaddexp2, logical_and, logical_not, logical_or, logical_xor, matmul,
    matrix_transpose, max, maximum, mean, mean_axis, min, minimum, multiply, negative, not_equal,
    ones, ones_like, power, prod, ravel, reciprocal, remainder, reshape, sign, sin, sinh, sqrt,
    square, squeeze, stack_arrays, std, subtract, sum, sum_axis, swapaxes, tan, tanh, tile, trace,
    transpose, tril, triu, try_abs, try_add, try_arange, try_arccos, try_arccosh, try_arcsin,
    try_arcsinh, try_arctan, try_arctan2, try_arctanh, try_array, try_cbrt, try_ceil, try_concat,
    try_cos, try_cosh, try_divide, try_dot, try_equal, try_exp, try_exp2, try_expm1,
    try_eye_array, try_floor, try_floor_divide, try_fmax, try_fmin, try_fmod, try_full_array,
    try_greater, try_greater_equal, try_hypot, try_less, try_less_equal, try_linspace, try_log,
    try_log1p, try_log2, try_logaddexp, try_logaddexp2, try_logical_and, try_logical_not,
    try_logical_or, try_logical_xor, try_matmul, try_maximum, try_mean, try_mean_axis, try_minimum,
    try_multiply, try_negative, try_not_equal, try_ones, try_power, try_reciprocal, try_remainder,
    try_reshape, try_sign, try_sin, try_sinh, try_sqrt, try_square, try_stack_arrays, try_subtract,
    try_sum, try_sum_axis, try_tan, try_tanh, try_transpose, try_where_, try_zeros, var, where_,
    zeros, zeros_like,
};
pub use lax_numpy::*;

pub const NUMPY_PUBLIC_MODULES: &[&str] = &["fft", "linalg"];

pub fn has_numpy_module(name: &str) -> bool {
    NUMPY_PUBLIC_MODULES.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
