//! Public `jax.lax` namespace (upstream `jax/lax/__init__.py`).
//!
//! Re-exports the translated `jax._src.lax` modules. Like the source facade,
//! the array-level names of `lax` win over the scalar helper ports in
//! `exp_log`/`trig`, which stay available under `_src::lax` until their array
//! primitives are translated.

use std::sync::{Arc, LazyLock, RwLock};

use crate::_src::core::{
    CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostScalar};
use crate::_src::interpreters::{ad, batching};
use crate::_src::lax::convolution as core_conv;
use crate::_src::lax::eval as core_eval;
use crate::_src::lax::lax as core_lax;
use crate::_src::lax::other as core_other;
use crate::_src::lax::windowed_reductions as core_win;
use crate::numpy::NumpyOperand;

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
    ReduceComputation, common_reduce_window_shape_rule, reduce_window, reduce_window_max_p,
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
);

wrap_scatter!(scatter, scatter_add, scatter_mul);

/// Elementwise reciprocal square root `1 / sqrt(x)`.
pub fn rsqrt<A: NumpyOperand + ?Sized>(operand: &A) -> A::Output {
    A::finish(
        operand
            .core_value()
            .and_then(|v| core_lax::sqrt(&v).and_then(|s| core_lax::reciprocal(&s))),
    )
}

pub fn select<P: NumpyOperand + ?Sized, T: NumpyOperand + ?Sized, F: NumpyOperand + ?Sized>(
    pred: &P,
    on_true: &T,
    on_false: &F,
) -> T::Output {
    T::finish((|| {
        let p = pred.core_value()?;
        let t = on_true.core_value()?;
        let f = on_false.core_value()?;
        core_lax::select(&p, &t, &f)
    })())
}

pub fn clamp<Min: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized, Max: NumpyOperand + ?Sized>(
    min: &Min,
    operand: &X,
    max: &Max,
) -> X::Output {
    X::finish((|| {
        let lo = min.core_value()?;
        let x = operand.core_value()?;
        let hi = max.core_value()?;
        core_lax::clamp(&lo, &x, &hi)
    })())
}

pub fn pad<A: NumpyOperand + ?Sized, P: NumpyOperand + ?Sized>(
    operand: &A,
    padding_value: &P,
    padding_config: &[(isize, isize, isize)],
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let val = padding_value.core_value()?;
        core_lax::pad(&op, &val, padding_config)
    })())
}

pub fn slice_in_dim<A: NumpyOperand + ?Sized>(
    operand: &A,
    start_index: Option<isize>,
    limit_index: Option<isize>,
    stride: Option<usize>,
    axis: isize,
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let shape = core_eval::host_shape(&op)?;
        let rank = shape.len();
        let resolved = if axis < 0 { axis + rank as isize } else { axis };
        if resolved < 0 || resolved >= rank as isize {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("axis {axis} is out of bounds for array of dimension {rank}"),
            )));
        }
        let ax = resolved as usize;
        let dim = shape[ax] as isize;
        let norm = |idx: isize| (if idx < 0 { idx + dim } else { idx }).clamp(0, dim) as usize;
        let start = norm(start_index.unwrap_or(0));
        let limit = norm(limit_index.unwrap_or(dim)).max(start);
        let mut starts = vec![0usize; rank];
        starts[ax] = start;
        let mut limits = shape;
        limits[ax] = limit;
        let strides = stride.map(|s| {
            let mut st = vec![1usize; rank];
            st[ax] = s;
            st
        });
        core_lax::slice(&op, &starts, &limits, strides.as_deref())
    })())
}

/// Scalar index accepted by [`dynamic_slice`] and [`dynamic_update_slice`].
pub trait DynamicIndex {
    fn index_core_value(&self) -> Result<CoreIrValue, CoreIrError>;
}

impl<T: NumpyOperand + ?Sized> DynamicIndex for T {
    fn index_core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        self.core_value()
    }
}

impl DynamicIndex for isize {
    fn index_core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        HostArray::scalar(HostScalar::I64(*self as i64))
            .map(|a| Arc::new(a) as CoreIrValue)
            .map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    e.to_string(),
                ))
            })
    }
}

fn single_result(mut out: Vec<CoreIrValue>, name: &str) -> Result<CoreIrValue, CoreIrError> {
    if out.len() != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{name} returned {} results", out.len()),
        )));
    }
    Ok(out.pop().expect("checked single result"))
}

pub fn dynamic_slice<A: NumpyOperand + ?Sized, I: DynamicIndex>(
    operand: &A,
    start_indices: &[I],
    slice_sizes: &[usize],
) -> A::Output {
    A::finish((|| {
        let mut args = Vec::with_capacity(1 + start_indices.len());
        args.push(operand.core_value()?);
        for idx in start_indices {
            args.push(idx.index_core_value()?);
        }
        let params: JaxprParams = Arc::new(RwLock::new(
            [("slice_sizes".to_owned(), core_lax::usizes(slice_sizes))]
                .into_iter()
                .collect(),
        ));
        single_result(
            core_eval::eval_primitive_host(core_lax::dynamic_slice_p(), &args, params)?,
            "dynamic_slice",
        )
    })())
}

pub fn dynamic_update_slice<
    A: NumpyOperand + ?Sized,
    U: NumpyOperand + ?Sized,
    I: DynamicIndex,
>(
    operand: &A,
    update: &U,
    start_indices: &[I],
) -> A::Output {
    A::finish((|| {
        let mut args = Vec::with_capacity(2 + start_indices.len());
        args.push(operand.core_value()?);
        args.push(update.core_value()?);
        for idx in start_indices {
            args.push(idx.index_core_value()?);
        }
        single_result(
            core_eval::eval_primitive_host(
                core_lax::dynamic_update_slice_p(),
                &args,
                JaxprParams::default(),
            )?,
            "dynamic_update_slice",
        )
    })())
}

pub fn dot<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    dimension_numbers: Option<&DotDimensionNumbers>,
) -> A::Output {
    A::finish(lhs.core_value().and_then(|l| {
        rhs.core_value()
            .and_then(|r| core_lax::dot(&l, &r, dimension_numbers))
    }))
}

pub fn dot_general<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    dimension_numbers: &DotDimensionNumbers,
) -> A::Output {
    A::finish(lhs.core_value().and_then(|l| {
        rhs.core_value()
            .and_then(|r| core_lax::dot_general(&l, &r, dimension_numbers))
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    feature_group_count: usize,
    batch_group_count: usize,
    preferred_element_type: Option<DType>,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        core_conv::conv_general_dilated(
            &l,
            &r,
            window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
            feature_group_count,
            batch_group_count,
            preferred_element_type,
        )
    })())
}

pub fn gather<A: NumpyOperand + ?Sized, I: NumpyOperand + ?Sized>(
    operand: &A,
    start_indices: &I,
    dimension_numbers: GatherDimensionNumbers,
    slice_sizes: &[usize],
    mode: GatherScatterMode,
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let idx = start_indices.core_value()?;
        core_lax::gather(&op, &idx, dimension_numbers, slice_sizes, mode)
    })())
}

pub fn concatenate<A: NumpyOperand>(operands: &[A], dimension: usize) -> A::Output {
    A::finish(
        operands
            .iter()
            .map(NumpyOperand::core_value)
            .collect::<Result<Vec<_>, _>>()
            .and_then(|ops| core_lax::concatenate(&ops, dimension)),
    )
}

fn stop_gradient_host_p() -> &'static PrimitiveRef {
    static STOP_GRADIENT_HOST_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        // Reuse host eval's identity `"name"` lowering while attaching a unique
        // primitive identity with zero-tangent AD and vectorized batching rules.
        let prim = Primitive::new("name");
        prim.def_abstract_eval(Arc::new(|args, _| {
            args.first().cloned().ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "stop_gradient expects 1 argument",
                ))
            })
        }));
        ad::defjvp_zero(&prim);
        batching::defvectorized(&prim);
        PrimitiveRef::new(prim)
    });
    &STOP_GRADIENT_HOST_P
}

/// Identity in the primal pass whose derivative is zero.
pub fn stop_gradient<A: NumpyOperand + ?Sized>(operand: &A) -> A::Output {
    A::finish(operand.core_value().and_then(|v| {
        single_result(
            core_eval::eval_primitive_host(stop_gradient_host_p(), &[v], JaxprParams::default())?,
            "stop_gradient",
        )
    }))
}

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
mod tests {
    use super::*;
    use crate::_src::host_array::HostStorage;
    use crate::{Array, numpy as jnp};

    fn f32s(a: &Array) -> Vec<f32> {
        a.as_f32_vec().expect("f32 data")
    }

    fn i32s(a: &Array) -> Vec<i32> {
        match a.to_host().unwrap().storage() {
            HostStorage::I32(v) => v.clone(),
            other => panic!("expected i32 storage, got {other:?}"),
        }
    }

    fn bools(a: &Array) -> Vec<bool> {
        match a.to_host().unwrap().storage() {
            HostStorage::Bool(v) => v.clone(),
            other => panic!("expected bool storage, got {other:?}"),
        }
    }

    #[test]
    fn array_and_core_arith_cmp_bitwise_select_clamp_pad() {
        let x = jnp::array([1.0f32, 4.0, 9.0]);
        let y = jnp::array([2.0f32, 2.0, 3.0]);
        assert_eq!(f32s(&add(&x, &y)), vec![3.0, 6.0, 12.0]);
        assert_eq!(f32s(&sub(&x, &y)), vec![-1.0, 2.0, 6.0]);
        assert_eq!(f32s(&mul(&x, &y)), vec![2.0, 8.0, 27.0]);
        assert_eq!(f32s(&div(&y, &jnp::array([2.0f32, 1.0, 3.0]))), vec![1.0, 2.0, 1.0]);
        assert_eq!(f32s(&rem(&x, &y)), vec![1.0, 0.0, 0.0]);
        assert_eq!(f32s(&pow(&y, &jnp::array([2.0f32, 3.0, 2.0]))), vec![4.0, 8.0, 9.0]);
        assert_eq!(f32s(&neg(&x)), vec![-1.0, -4.0, -9.0]);
        assert_eq!(f32s(&abs(&neg(&x))), vec![1.0, 4.0, 9.0]);
        assert!((f32s(&exp(&jnp::array([0.0f32])))[0] - 1.0).abs() < 1e-6);
        assert!((f32s(&log(&jnp::array([1.0f32])))[0]).abs() < 1e-6);
        assert!((f32s(&sin(&jnp::array([0.0f32])))[0]).abs() < 1e-6);
        assert!((f32s(&cos(&jnp::array([0.0f32])))[0] - 1.0).abs() < 1e-6);
        assert!((f32s(&tanh(&jnp::array([0.0f32])))[0]).abs() < 1e-6);
        assert_eq!(f32s(&sqrt(&x)), vec![1.0, 2.0, 3.0]);
        assert!((f32s(&rsqrt(&jnp::array([4.0f32])))[0] - 0.5).abs() < 1e-6);
        assert_eq!(f32s(&floor(&jnp::array([1.7f32, -1.2]))), vec![1.0, -2.0]);
        assert_eq!(f32s(&ceil(&jnp::array([1.2f32, -1.7]))), vec![2.0, -1.0]);
        assert_eq!(f32s(&sign(&jnp::array([-3.0f32, 0.0, 5.0]))), vec![-1.0, 0.0, 1.0]);
        assert_eq!(f32s(&max(&x, &y)), vec![2.0, 4.0, 9.0]);
        assert_eq!(f32s(&min(&x, &y)), vec![1.0, 2.0, 3.0]);

        assert_eq!(bools(&eq(&x, &y)), vec![false, false, false]);
        assert_eq!(bools(&ne(&x, &y)), vec![true, true, true]);
        assert_eq!(bools(&lt(&x, &y)), vec![true, false, false]);
        assert_eq!(bools(&le(&x, &y)), vec![true, false, false]);
        assert_eq!(bools(&gt(&x, &y)), vec![false, true, true]);
        assert_eq!(bools(&ge(&x, &y)), vec![false, true, true]);

        let a = jnp::array([6i32, 3]);
        let b = jnp::array([3i32, 5]);
        assert_eq!(i32s(&bitwise_and(&a, &b)), vec![2, 1]);
        assert_eq!(i32s(&bitwise_or(&a, &b)), vec![7, 7]);
        assert_eq!(i32s(&bitwise_xor(&a, &b)), vec![5, 6]);
        assert_eq!(i32s(&bitwise_not(&jnp::array([0i32, -1]))), vec![-1, 0]);

        let pred = gt(&x, &y);
        assert_eq!(f32s(&select(&pred, &x, &y)), vec![2.0, 4.0, 9.0]);
        assert_eq!(f32s(&clamp(&jnp::array(2.0f32), &x, &jnp::array(5.0f32))), vec![2.0, 4.0, 5.0]);
        assert_eq!(f32s(&pad(&jnp::array([1.0f32, 2.0]), &jnp::array(0.0f32), &[(1, 1, 0)])), vec![0.0, 1.0, 2.0, 0.0]);

        // Backwards compatibility for `&CoreIrValue` callers and fn-pointer coercion.
        let xc = x.to_core().unwrap();
        let yc = y.to_core().unwrap();
        let f: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> = add;
        assert!(f(&xc, &yc).is_ok());
    }

    #[test]
    fn reductions_shape_slicing_dot_conv_gather_scatter_cast_ad() {
        let m = jnp::array([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(f32s(&reduce_sum(&m, &[1])), vec![6.0, 15.0]);
        assert_eq!(f32s(&reduce_max(&m, &[0])), vec![4.0, 5.0, 6.0]);
        assert_eq!(f32s(&reduce_min(&m, &[0])), vec![1.0, 2.0, 3.0]);
        assert_eq!(f32s(&reduce_prod(&m, &[1])), vec![6.0, 120.0]);
        assert_eq!(i32s(&argmax(&m, 1, DType::Int32)), vec![2, 2]);
        assert_eq!(i32s(&argmin(&m, 0, DType::Int32)), vec![0, 0, 0]);

        let v = jnp::array([1.0f32, 3.0, 2.0, 4.0]);
        assert_eq!(f32s(&reduce_window_sum(&v, &[2], &[1], &[(0, 0)], None, None)), vec![4.0, 5.0, 6.0]);
        assert_eq!(f32s(&reduce_window_max(&v, &[2], &[1], &[(0, 0)], None, None)), vec![3.0, 3.0, 4.0]);
        assert_eq!(f32s(&reduce_window_min(&v, &[2], &[1], &[(0, 0)], None, None)), vec![1.0, 2.0, 2.0]);

        assert_eq!(reshape(&m, &[3, 2]).shape(), &[3, 2]);
        assert_eq!(transpose(&m, &[1, 0]).shape(), &[3, 2]);
        assert_eq!(broadcast_in_dim(&jnp::array([1.0f32, 2.0]), &[2, 2], &[1]).shape(), &[2, 2]);
        assert_eq!(squeeze(&reshape(&v, &[1, 4, 1]), &[0, 2]).shape(), &[4]);
        assert_eq!(f32s(&rev(&v, &[0])), vec![4.0, 2.0, 3.0, 1.0]);
        assert_eq!(f32s(&slice(&v, &[1], &[3], None)), vec![3.0, 2.0]);
        assert_eq!(f32s(&slice_in_dim(&v, Some(1), Some(-1), None, 0)), vec![3.0, 2.0]);
        assert_eq!(f32s(&dynamic_slice(&v, &[1isize], &[2])), vec![3.0, 2.0]);
        assert_eq!(f32s(&dynamic_slice(&v, &[&jnp::array(1i32)], &[2])), vec![3.0, 2.0]);
        assert_eq!(
            f32s(&dynamic_update_slice(&v, &jnp::array([9.0f32, 8.0]), &[1isize])),
            vec![1.0, 9.0, 8.0, 4.0]
        );
        assert_eq!(f32s(&concatenate(&[&v, &v], 0)).len(), 8);

        let a = jnp::array([[1.0f32, 2.0], [3.0, 4.0]]);
        let b = jnp::array([[5.0f32, 6.0], [7.0, 8.0]]);
        assert_eq!(f32s(&dot(&a, &b, None)), vec![19.0, 22.0, 43.0, 50.0]);
        let dims = ((vec![1], vec![0]), (vec![], vec![]));
        assert_eq!(f32s(&dot_general(&a, &b, &dims)), vec![19.0, 22.0, 43.0, 50.0]);

        let lhs = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0]), &[1, 1, 4]);
        let rhs = reshape(&jnp::array([1.0f32, 1.0]), &[1, 1, 2]);
        let conv = conv_general_dilated(
            &lhs,
            &rhs,
            &[1],
            &PaddingSpec::Type(PaddingType::Valid),
            None,
            None,
            None,
            1,
            1,
            None,
        );
        assert_eq!(f32s(&conv), vec![3.0, 5.0, 7.0]);

        let idx = reshape(&jnp::array([2i32, 0]), &[2, 1]);
        let g = gather(
            &v,
            &idx,
            GatherDimensionNumbers {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                ..Default::default()
            },
            &[1],
            GatherScatterMode::Clip,
        );
        assert_eq!(f32s(&g), vec![2.0, 1.0]);

        let sdims = ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            ..Default::default()
        };
        let upd = jnp::array([10.0f32, 20.0]);
        assert_eq!(f32s(&scatter(&v, &idx, &upd, &sdims, GatherScatterMode::Clip)), vec![20.0, 3.0, 10.0, 4.0]);
        assert_eq!(f32s(&scatter_add(&v, &idx, &upd, &sdims, GatherScatterMode::Clip)), vec![21.0, 3.0, 12.0, 4.0]);

        assert_eq!(convert_element_type(&v, DType::Int32).dtype(), DType::Int32);
        assert_eq!(f32s(&stop_gradient(&v)), vec![1.0, 3.0, 2.0, 4.0]);

        // Verify `stop_gradient` zeros tangents under `grad`.
        let g = crate::grad(|x: &Array| mul(x, &stop_gradient(x)))(&jnp::array(3.0f32));
        assert!((f32s(&g)[0] - 3.0).abs() < 1e-5);
    }
}
