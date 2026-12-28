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

pub use crate::_src::lax::lax::{DotAlgorithmPreset, Precision, RandomAlgorithm, RoundingMethod, abs, abs_p, acos_p, acosh_p, add, add_p, and_p, argmax_p, argmin_p, asin_p, asinh_p, atan_p, atan2_p, atanh_p, bitcast_convert_type_p, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, broadcast_in_dim, broadcast_in_dim_p, cbrt, cbrt_p, ceil, ceil_p, clamp, clamp_p, clz_p, complex, complex_p, concatenate, concatenate_p, conj, conj_p, convert_element_type, convert_element_type_p, cos, cos_p, cosh, cosh_p, div, div_p, dot, dot_general, dot_general_p, empty, eq, eq_p, exp, exp_p, exp2, exp2_p, expm1, expm1_p, floor, floor_p, ge, ge_p, gt, gt_p, imag, imag_p, iota, iota_p, is_finite_p, le, le_p, log1p, log1p_p, log2, log2_p, log, log_p, logistic, logistic_p, lt, lt_p, max, max_p, min, min_p, mul, mul_p, ne, ne_p, neg, neg_p, not_p, or_p, pad, pad_p, padtype_to_pads, population_count_p, pow, pow_p, real, real_p, reduce_and, reduce_and_p, reduce_max, reduce_max_p, reduce_min, reduce_min_p, reduce_or, reduce_or_p, reduce_p, reduce_prod, reduce_prod_p, reduce_sum, reduce_sum_p, rem, rem_p, reshape, reshape_p, rev, rev_p, round, round_p, select, shift_left_p, shift_right_arithmetic_p, sign, sign_p, sin, sin_p, sinh, sinh_p, sort_key_val, sort_p, split_p, sqrt, sqrt_p, square, square_p, squeeze, squeeze_p, sub, sub_p, tan, tan_p, tanh, tanh_p, transpose, transpose_p, xor_p};
pub use crate::_src::lax::other::{conv_general_dilated_patches};
pub use crate::_src::lax::special::{bessel_i0e, bessel_i1e, betainc, digamma, erfc, erf_inv, erf, igammac, igamma, lgamma};
pub use crate::_src::lax::trig::{cospi, sinpi};
pub use crate::_src::lax::convolution::{conv_general_dilated};
pub use crate::_src::lax::windowed_reductions::{reduce_window, reduce_window_max_p, reduce_window_min_p, reduce_window_sum_p, select_and_gather_add_p, select_and_scatter_p, select_and_scatter_add_p};
pub use crate::_src::lax::control_flow::{cond, custom_linear_solve, fori_loop, scan, switch, while_loop};
pub use crate::_src::lax::fft::{fft_p, FftType};
pub use crate::_src::lax::parallel::{pmax_p, pmin_p, psum_p};

/// Source `jax._src.lax` submodules imported by the package facade.
pub const LAX_INTERNAL_MODULES: &[&str] = &[
    "_reduction_order", "ann", "bessel", "control_flow", "convolution", "digamma",
    "double_word", "erf", "eval_jaxpr", "exp_log", "fft", "lax", "lgamma", "linalg",
    "other", "parallel", "scaled_dot", "slicing", "special", "trig", "utils",
    "windowed_reductions",
];

/// Names re-exported by the pinned `jax/_src/lax/__init__.py` facade.
pub const LAX_INTERNAL_EXPORTS: &str = "DotAlgorithmPreset Precision RandomAlgorithm RoundingMethod abs abs_p acos_p acosh_p add add_p after_all_p and_p argmax_p argmin_p asarray asin_p asinh_p atan_p atan2_p atanh_p bitcast_convert_type_p bitwise_and bitwise_not bitwise_or bitwise_xor broadcast_in_dim broadcast_in_dim_p broadcasted_iota cbrt cbrt_p ceil ceil_p clamp clamp_p clz_p complex complex_p concatenate concatenate_p conj conj_p convert_element_type convert_element_type_p copy_p cos dce_sink cos_p cosh cosh_p create_token_p div div_p dot dot_general dot_general_p dtype empty empty_like eq eq_p eq_to_p expand_dims exp exp_p exp2 exp2_p expm1 expm1_p floor floor_p fma fma_p fmuladd fmuladd_p full full_like ge ge_p gt gt_p imag imag_p integer_pow integer_pow_p iota iota_p is_finite_p le le_p le_to_p log1p log1p_p log2 log2_p log log_p logistic logistic_p lt lt_p lt_to_p max max_p min min_p mul mul_p ne ne_p neg neg_p nextafter_p not_p one_minus_square one_minus_square_p optimization_barrier_p or_p pad pad_p padtype_to_pads polynomial polynomial_p population_count population_count_p pow pow_p real real_p reduce_and reduce_and_p reduce_max reduce_max_p reduce_min reduce_min_p reduce_or reduce_or_p reduce reduce_p reduce_precision reduce_precision_p reduce_prod reduce_prod_p reduce_sum reduce_sum_p reduce_xor reduce_xor_p rem rem_p reshape reshape_p rev rev_p rng_bit_generator rng_bit_generator_p rng_uniform rng_uniform_p round round_p rsqrt rsqrt_p select select_n select_n_p shift_left_p shift_right_arithmetic_p shift_right_logical shift_right_logical_p sign sign_p sin sin_p sinh sinh_p sort_key_val sort_p split split_p sqrt sqrt_p square square_p squeeze squeeze_p stop_gradient sub sub_p tan tan_p tanh tanh_p top_k top_k_p transpose transpose_p xor_p conv_general_dilated_patches bessel_i0e bessel_i0e_p bessel_i1e bessel_i1e_p betainc digamma digamma_p erfc erfc_p erf_inv erf_inv_p erf erf_p igammac igammac_p igamma_grad_a_p igamma igamma_p lgamma lgamma_p polygamma polygamma_p regularized_incomplete_beta_p zeta zeta_p exp2m1 exp2m1_p log2p1 log2p1_p acospi acospi_p asinpi asinpi_p atan2pi atan2pi_p atanpi atanpi_p cospi cospi_p sinpi sinpi_p tanpi tanpi_p GatherDimensionNumbers GatherScatterMode ScatterDimensionNumbers dynamic_index_in_dim dynamic_slice dynamic_slice_in_dim dynamic_slice_p dynamic_update_index_in_dim dynamic_update_slice dynamic_update_slice_in_dim dynamic_update_slice_p index_in_dim gather gather_p scatter_add scatter_add_p scatter_max scatter_max_p scatter_min scatter_min_p scatter_mul scatter_mul_p scatter_sub scatter_sub_p scatter scatter_p slice slice_in_dim slice_p conv_general_dilated conv_general_dilated_p reduce_window reduce_window_max_p reduce_window_min_p reduce_window_p reduce_window_sum_p select_and_gather_add_p select_and_scatter_p select_and_scatter_add_p cond cond_p cumlogsumexp_p cummax_p cummin_p cumprod_p cumsum_p custom_linear_solve fori_loop linear_solve_p scan scan_p switch while_loop while_p fft_p FftType all_gather_p all_to_all_p axis_index axis_index_p axis_size pmax_p pmin_p ppermute_p psum_p ragged_all_to_all_p approx_top_k_p";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaxNamespaceContract {
    pub modules: &'static [&'static str],
    pub exports: &'static str,
}

pub const LAX_NAMESPACE_CONTRACT: LaxNamespaceContract = LaxNamespaceContract {
    modules: LAX_INTERNAL_MODULES,
    exports: LAX_INTERNAL_EXPORTS,
};

pub fn lax_namespace_contract() -> LaxNamespaceContract {
    LAX_NAMESPACE_CONTRACT
}

pub fn has_lax_export(name: &str) -> bool {
    LAX_INTERNAL_EXPORTS.split_ascii_whitespace().any(|export| export == name)
}
