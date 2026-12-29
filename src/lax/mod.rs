//! Public `jax.lax` namespace (upstream `jax/lax/__init__.py`).
//!
//! Re-exports the translated `jax._src.lax` modules. Like the source facade,
//! the array-level names of `lax` win over the scalar helper ports in
//! `exp_log`/`trig`, which stay available under `_src::lax` until their array
//! primitives are translated.

use std::sync::{Arc, LazyLock, RwLock};

use crate::_src::core::{
    CoreIrError, CoreIrValue, Jaxpr, JaxprParams, Primitive, PrimitiveRef, SourceError,
    SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::interpreters::{ad, batching};
use crate::_src::lax::convolution as core_conv;
use crate::_src::lax::eval as core_eval;
use crate::_src::lax::fft as core_fft;
use crate::_src::lax::lax as core_lax;
use crate::_src::lax::other as core_other;
use crate::_src::lax::parallel as core_parallel;
use crate::_src::lax::scaled_dot as core_scaled_dot;
use crate::_src::lax::windowed_reductions as core_win;
use crate::_src::lax_reference as core_ref;
use crate::Array;
use crate::array::or_panic;
use crate::numpy::NumpyOperand;

pub use crate::_src::lax::control_flow::loops::fori_loop;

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
    ConvDimensionNumbers, ConvDimensionNumbersSpec, PaddingSpec, conv_dimension_numbers,
    conv_general_permutations, conv_output_length, conv_vjp_lhs_padding,
};

pub use crate::_src::lax::windowed_reductions::{
    ReduceComputation, common_reduce_window_shape_rule, reduce_window_max_p,
    reduce_window_min_p, reduce_window_shape_tuple, reduce_window_sum_p, select_and_gather_add_p,
    select_and_scatter_add_p, select_and_scatter_p,
};

pub mod linalg;

macro_rules! wrap_unary {
    ($($name:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(operand: &A) -> A::Output {
                A::finish(operand.core_value().and_then(|v| core_lax::$name(&v)))
            }
        )+
    };
}

macro_rules! wrap_binary {
    ($module:ident: $($name:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
                lhs: &A,
                rhs: &B,
            ) -> A::Output {
                A::finish(
                    lhs.core_value()
                        .and_then(|l| rhs.core_value().and_then(|r| $module::$name(&l, &r))),
                )
            }
        )+
    };
}

macro_rules! wrap_unary_args {
    ($($name:ident($($arg:ident: $ty:ty),+) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(operand: &A, $($arg: $ty),+) -> A::Output {
                A::finish(operand.core_value().and_then(|v| $module::$name(&v, $($arg),+)))
            }
        )+
    };
}

macro_rules! wrap_scatter {
    ($($name:ident),+ $(,)?) => {
        $(
            pub fn $name<
                A: NumpyOperand + ?Sized,
                I: NumpyOperand + ?Sized,
                U: NumpyOperand + ?Sized,
            >(
                operand: &A,
                scatter_indices: &I,
                updates: &U,
                dimension_numbers: &ScatterDimensionNumbers,
                mode: GatherScatterMode,
            ) -> A::Output {
                A::finish((|| {
                    let op = operand.core_value()?;
                    let idx = scatter_indices.core_value()?;
                    let upd = updates.core_value()?;
                    core_lax::$name(&op, &idx, &upd, dimension_numbers, mode)
                })())
            }
        )+
    };
}

wrap_unary!(
    abs, neg, sign, square, reciprocal, exp, exp2, expm1, log, log1p, log2, sqrt, cbrt, floor,
    ceil, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, not, bitwise_not, is_finite, conj,
    real, imag, logistic,
);

wrap_binary!(core_lax:
    add, sub, mul, div, rem, max, min, pow, eq, ne, ge, gt, le, lt, bitwise_and, bitwise_or,
    bitwise_xor, atan2, complex,
);
wrap_binary!(core_other: logaddexp, logaddexp2);

wrap_unary_args!(
    reduce_sum(axes: &[usize]) => core_lax,
    reduce_max(axes: &[usize]) => core_lax,
    reduce_min(axes: &[usize]) => core_lax,
    reduce_prod(axes: &[usize]) => core_lax,
    argmax(axis: isize, index_dtype: DType) => core_lax,
    argmin(axis: isize, index_dtype: DType) => core_lax,
    reshape(new_sizes: &[isize]) => core_lax,
    transpose(permutation: &[usize]) => core_lax,
    broadcast_in_dim(shape: &[usize], broadcast_dimensions: &[usize]) => core_lax,
    squeeze(dimensions: &[usize]) => core_lax,
    rev(dimensions: &[usize]) => core_lax,
    slice(start_indices: &[usize], limit_indices: &[usize], strides: Option<&[usize]>) => core_lax,
    convert_element_type(new_dtype: DType) => core_lax,
    reduce_window_sum(
        window_dimensions: &[usize],
        window_strides: &[usize],
        padding: &[(isize, isize)],
        base_dilation: Option<&[usize]>,
        window_dilation: Option<&[usize]>
    ) => core_win,
    reduce_window_max(
        window_dimensions: &[usize],
        window_strides: &[usize],
        padding: &[(isize, isize)],
        base_dilation: Option<&[usize]>,
        window_dilation: Option<&[usize]>
    ) => core_win,
    reduce_window_min(
        window_dimensions: &[usize],
        window_strides: &[usize],
        padding: &[(isize, isize)],
        base_dilation: Option<&[usize]>,
        window_dilation: Option<&[usize]>
    ) => core_win,
    psum(
        axes: &[AxisName],
        axis_index_groups: Option<&[Vec<usize>]>,
        axis_sizes: &AxisSizes
    ) => core_parallel,
    pmean(
        axes: &[AxisName],
        axis_index_groups: Option<&[Vec<usize>]>,
        axis_sizes: &AxisSizes
    ) => core_parallel,
    pmax(
        axes: &[AxisName],
        axis_index_groups: Option<&[Vec<usize>]>
    ) => core_parallel,
    pmin(
        axes: &[AxisName],
        axis_index_groups: Option<&[Vec<usize>]>
    ) => core_parallel,
    pxor(
        axes: &[AxisName],
        axis_index_groups: Option<&[Vec<usize>]>
    ) => core_parallel,
    fft(
        fft_type: FftType,
        fft_lengths: &[usize]
    ) => core_fft,
    fft_from_str(
        fft_type: &str,
        fft_lengths: &[usize]
    ) => core_fft,
);

wrap_scatter!(scatter, scatter_add, scatter_mul);


mod ops;
mod control_flow_ops;
pub use ops::{
    batch_matmul, bitcast_convert_type, broadcast, clamp, concatenate, conv,
    conv_general_dilated, conv_general_dilated_local, conv_general_dilated_patches,
    conv_transpose, dot, dot_general, dynamic_slice, dynamic_update_slice, empty_array, gather,
    iota_array, pad, reduce, rsqrt, scaled_dot, scatter_max, scatter_min, select, slice_in_dim,
    stop_gradient, DynamicIndex, LaxReducer,
};
pub use control_flow_ops::{
    cond, cond_array, map, reduce_window, scan, sort, sort_key_val, switch, while_loop,
    while_loop_array, CondPred, LaxOperands, LaxPairOperand, ScanInput, SwitchIndex,
};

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


#[cfg(test)]
mod tests;
