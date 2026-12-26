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
    AsArrayInput, IntoPublicArray, NumpyExtraOperand, NumpyOperand, UniqueArrayResult, abs, absolute, add, all,
    allclose, angle, any, append, arange, arccos, arccosh, arcsin, arcsinh, arctan, arctan2,
    arctanh, argmax, argmin, argpartition, argsort, argwhere, around, array, array_split_arrays,
    asarray, asarray_array, astype, atleast_1d, atleast_2d, atleast_3d, average, bartlett_array,
    bincount, bitwise_and, bitwise_invert, bitwise_not, bitwise_or, bitwise_xor, blackman_array,
    broadcast_arrays_vec, broadcast_to, cbrt, ceil, choose_arrays, clip, column_stack_arrays,
    compress, concat, concatenate, conj, conjugate, convolve, copysign, corrcoef, correlate, cos,
    cosh, count_nonzero, cov, cross, cumprod, cumsum, deg2rad, degrees, delete, diag,
    diag_indices_arrays, diag_indices_from, diagflat, diff, digitize, divide, divmod, dot,
    dsplit_arrays, dstack_arrays, ediff1d, einsum_arrays, empty_array, empty_like, equal, exp,
    exp2, expand_dims, expm1, extract, eye_array, fabs, fix, flatnonzero, flip, fliplr, flipud,
    float_power, floor, floor_divide, fmax, fmin, fmod, frexp, full_array, full_like,
    geomspace_array, gradient, greater, greater_equal, hamming_array, hanning_array, heaviside,
    histogram_array, histogram_bin_edges, hsplit_arrays, hstack_arrays, hypot, identity_array,
    imag, indices_array, inner, insert, interp, intersect1d, invert, isclose, iscomplex, isfinite,
    isin, isinf, isnan, isneginf, isposinf, isreal, isscalar, ix_, kaiser_array, kron, ldexp,
    left_shift, less, less_equal, lexsort_arrays, linspace, log, log10, log1p, log2, logaddexp,
    logaddexp2, logical_and, logical_not, logical_or, logical_xor, logspace_array, matmul,
    matrix_transpose, max, maximum, mean, mean_axis, median, meshgrid_arrays, min, minimum, mod_,
    modf, moveaxis, multiply, nan_to_num, nanargmax, nanargmin, nancumprod, nancumsum, nanmax,
    nanmean, nanmedian, nanmin, nanprod, nanstd, nansum, nanvar, ndim, negative, nextafter,
    nonzero_arrays, not_equal, ones, ones_like, outer, packbits, pad, partition, percentile, place,
    positive, power, prod, ptp, put, put_along_axis, quantile, rad2deg, radians, ravel,
    ravel_multi_index, real, reciprocal, remainder, repeat, reshape, resize, right_shift, rint,
    roll, rollaxis, rot90, round, row_stack, searchsorted, select_arrays, setdiff1d, setxor1d,
    shape, sign, signbit, sin, sinc, sinh, size, sort, spacing, split_arrays, sqrt, square,
    squeeze, stack_arrays, std, subtract, sum, sum_axis, swapaxes, take, take_along_axis, tan,
    tanh, tensordot, tile, trace, transpose, trapezoid, tri_array, tril, tril_indices_array,
    tril_indices_from, trim_zeros, triu, triu_indices_array, triu_indices_from, true_divide, trunc,
    try_abs, try_add, try_arange, try_arccos, try_arccosh, try_arcsin, try_arcsinh, try_arctan,
    try_arctan2, try_arctanh, try_array, try_array_split_arrays, try_asarray_array,
    try_bartlett_array, try_bitwise_and, try_bitwise_or, try_bitwise_xor, try_blackman_array,
    try_broadcast_arrays_vec, try_cbrt, try_ceil, try_choose_arrays, try_column_stack_arrays,
    try_concat, try_cos, try_cosh, try_diag_indices_arrays, try_divide, try_dot, try_dsplit_arrays,
    try_dstack_arrays, try_einsum_arrays, try_empty_array, try_equal, try_exp, try_exp2,
    try_expm1, try_eye_array, try_floor, try_floor_divide, try_fmax, try_fmin, try_fmod,
    try_full_array, try_geomspace_array, try_greater, try_greater_equal, try_hamming_array,
    try_hanning_array, try_histogram_array, try_hsplit_arrays, try_hstack_arrays, try_hypot,
    try_identity_array, try_indices_array, try_inner, try_invert, try_isfinite, try_isinf,
    try_isnan, try_kaiser_array, try_left_shift, try_less, try_less_equal, try_lexsort_arrays,
    try_linspace, try_log, try_log10, try_log1p, try_log2, try_logaddexp, try_logaddexp2,
    try_logical_and, try_logical_not, try_logical_or, try_logical_xor, try_logspace_array,
    try_matmul, try_maximum, try_mean, try_mean_axis, try_meshgrid_arrays, try_minimum, try_mod_,
    try_multiply, try_negative, try_nonzero_arrays, try_not_equal, try_ones, try_outer, try_power,
    try_reciprocal, try_remainder, try_reshape, try_right_shift, try_rint, try_select_arrays,
    try_sign, try_sin, try_sinh, try_split_arrays, try_sqrt, try_square, try_stack_arrays,
    try_subtract, try_sum, try_sum_axis, try_tan, try_tanh, try_transpose, try_tri_array,
    try_tril_indices_array, try_triu_indices_array, try_unique_array, try_vdot, try_vsplit_arrays,
    try_vstack_arrays, try_where_, try_zeros, union1d, unique_array, unpackbits, unravel_index,
    unstack, unwrap, vander, var, vdot, vecdot, vsplit_arrays, vstack_arrays, where_, zeros,
    zeros_like,
};
pub use lax_numpy::*;

pub const NUMPY_PUBLIC_MODULES: &[&str] = &["fft", "linalg"];

pub fn has_numpy_module(name: &str) -> bool {
    NUMPY_PUBLIC_MODULES.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
