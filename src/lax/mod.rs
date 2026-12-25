//! Public `jax.lax` namespace (upstream `jax/lax/__init__.py`).
//!
//! Re-exports the translated `jax._src.lax` modules. Like the source facade,
//! the array-level names of `lax` win over the scalar helper ports in
//! `exp_log`/`trig`, which stay available under `_src::lax` until their array
//! primitives are translated.

use crate::_src::core::CoreIrError;

pub use crate::_src::lax::*;

pub use crate::_src::lax::ann::*;
pub use crate::_src::lax::control_flow::*;
pub use crate::_src::lax::fft::*;
pub use crate::_src::lax::lax::*;
pub use crate::_src::lax::other::*;
pub use crate::_src::lax::parallel::*;
pub use crate::_src::lax::scaled_dot::*;
pub use crate::_src::lax::slicing::*;
pub use crate::_src::lax::special::*;

pub use crate::_src::lax::convolution::{
    ConvDimensionNumbers, ConvDimensionNumbersSpec, conv_dimension_numbers, conv_general_dilated,
    conv_general_permutations, conv_output_length, conv_vjp_lhs_padding,
};

pub use crate::_src::lax::windowed_reductions::{
    ReduceComputation, common_reduce_window_shape_rule, reduce_window, reduce_window_max,
    reduce_window_max_p, reduce_window_min, reduce_window_min_p, reduce_window_shape_tuple,
    reduce_window_sum, reduce_window_sum_p, select_and_gather_add_p, select_and_scatter_add_p,
    select_and_scatter_p,
};

pub mod linalg;

/// Direct names owned by the pinned `jax.lax.__init__` facade rather than by
/// one of the already translated internal modules.
pub const LAX_PUBLIC_EXPORTS: &[&str] = &[
    "linalg", "precv", "psend", "fft", "scaled_dot",
    "DotDimensionNumbers", "RaggedDotDimensionNumbers", "AccuracyMode", "Tolerance",
    "PrecisionLike", "DotAlgorithm", "acos", "acosh", "after_all", "argmax", "argmin",
    "asin", "asinh", "atan", "atan2", "atanh", "batch_matmul", "bitcast_convert_type",
    "broadcast", "broadcast_like", "broadcast_shapes", "broadcast_to_rank", "clz",
    "collapse", "composite", "create_token", "is_finite", "mulhi", "mulhi_p",
    "nextafter", "optimization_barrier", "ragged_dot", "ragged_dot_general",
    "reciprocal", "shape_as_value", "shift_left", "shift_right_arithmetic", "sort",
    "stage", "stage_p", "stack", "stack_p", "tile", "tile_p", "unstack", "unstack_p",
    "igamma_grad_a", "random_gamma_grad", "index_take", "scatter_apply",
    "ConvDimensionNumbers", "ConvGeneralDilatedDimensionNumbers", "conv",
    "conv_dimension_numbers", "conv_general_permutations", "conv_general_shape_tuple",
    "conv_shape_tuple", "conv_transpose", "conv_transpose_shape_tuple",
    "conv_with_general_padding", "reduce_window_shape_tuple", "associative_scan",
    "cumlogsumexp", "cummax", "cummin", "cumprod", "cumsum", "custom_root", "map",
    "platform_dependent", "all_gather", "pcast", "all_to_all", "pbroadcast", "pmax",
    "pmean", "pmin", "ppermute", "pshuffle", "psum", "psum_scatter",
    "psum_scatter_start", "pswapaxes", "ragged_all_to_all",
    "conv_general_dilated_local", "approx_max_k", "approx_min_k", "stop_gradient_p",
    "with_sharding_constraint", "sharding_constraint_p", "device_put_p",
];

pub fn has_lax_public_export(name: &str) -> bool {
    LAX_PUBLIC_EXPORTS.contains(&name) || crate::_src::lax::has_lax_export(name)
}

/// Deprecated `psend`/`precv` lowering stays at the native provider boundary.
pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
