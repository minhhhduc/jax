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

/// Allocate an array of `shape` and `dtype` (`jax.lax.empty`, returning [`Array`]).
///
/// Legacy `CoreIrValue` callers continue to use [`empty`].
pub fn empty_array(shape: &[usize], dtype: DType) -> Array {
    or_panic(core_lax::empty(shape, dtype).and_then(Array::from_core))
}

/// Generate a range along `dimension` (`jax.lax.iota`, returning [`Array`]).
///
/// Legacy `CoreIrValue` callers continue to use [`iota`].
pub fn iota_array(dtype: DType, shape: &[usize], dimension: usize) -> Array {
    or_panic(core_lax::iota(dtype, shape, dimension).and_then(Array::from_core))
}

/// Reinterpret the underlying bits of `operand` as `new_dtype` (`jax.lax.bitcast_convert_type`).
pub fn bitcast_convert_type<A: NumpyOperand + ?Sized>(
    operand: &A,
    new_dtype: DType,
) -> A::Output {
    A::finish(operand.core_value().and_then(|v| {
        let params: JaxprParams = Arc::new(RwLock::new(
            [("new_dtype".to_owned(), Arc::new(new_dtype) as CoreIrValue)]
                .into_iter()
                .collect(),
        ));
        single_result(
            core_eval::eval_primitive_host(core_lax::bitcast_convert_type_p(), &[v], params)?,
            "bitcast_convert_type",
        )
    }))
}

/// Broadcast `operand` by prepending leading dimensions `sizes` (`jax.lax.broadcast`).
pub fn broadcast<A: NumpyOperand + ?Sized>(operand: &A, sizes: &[usize]) -> A::Output {
    A::finish(operand.core_value().and_then(|v| {
        let in_shape = core_eval::host_shape(&v)?;
        let mut target = Vec::with_capacity(sizes.len() + in_shape.len());
        target.extend_from_slice(sizes);
        target.extend_from_slice(&in_shape);
        let dims: Vec<usize> = (sizes.len()..target.len()).collect();
        core_lax::broadcast_in_dim(&v, &target, &dims)
    }))
}

/// Standard N-D convolution (`jax.lax.conv`), delegating to [`conv_general_dilated`].
pub fn conv<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
) -> A::Output {
    conv_general_dilated(lhs, rhs, window_strides, padding, None, None, None, 1, 1, None)
}

/// Batched matrix multiplication over leading batch axes (`jax.lax.batch_matmul`).
pub fn batch_matmul<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        let l_shape = core_eval::host_shape(&l)?;
        let r_shape = core_eval::host_shape(&r)?;
        if l_shape.len() != r_shape.len() || l_shape.len() < 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "batch_matmul requires equal-rank operands of rank >= 2, got {:?} and {:?}",
                    l_shape, r_shape
                ),
            )));
        }
        let n = l_shape.len();
        let batch: Vec<usize> = (0..n - 2).collect();
        let dims = ((vec![n - 1], vec![n - 2]), (batch.clone(), batch));
        core_lax::dot_general(&l, &r, &dims)
    })())
}

/// Transposed convolution (`jax.lax.conv_transpose`), delegating to [`core_conv::conv_general_dilated`].
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    strides: &[usize],
    padding: &PaddingSpec<'_>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    transpose_kernel: bool,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let mut r = rhs.core_value()?;
        let l_shape = core_eval::host_shape(&l)?;
        let r_shape = core_eval::host_shape(&r)?;
        let mut numbers = core_conv::conv_dimension_numbers(&l_shape, &r_shape, dimension_numbers)?;
        let spatial_rank = l_shape.len().saturating_sub(2);
        if strides.len() != spatial_rank {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "conv_transpose strides length {} must match spatial rank {spatial_rank}",
                    strides.len()
                ),
            )));
        }
        let rhs_dil: Vec<usize> = match rhs_dilation {
            Some(d) => d.to_vec(),
            None => vec![1usize; spatial_rank],
        };
        if rhs_dil.len() != spatial_rank {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "conv_transpose rhs_dilation length {} must match spatial rank {spatial_rank}",
                    rhs_dil.len()
                ),
            )));
        }
        let rhs_spatial: Vec<usize> = numbers.rhs_spec[2..].iter().map(|&ax| r_shape[ax]).collect();
        let explicit_pads: Vec<(isize, isize)> = match padding {
            PaddingSpec::Explicit(pairs) => pairs.to_vec(),
            PaddingSpec::Type(kind) => (0..spatial_rank)
                .map(|i| {
                    let k = ((rhs_spatial[i].saturating_sub(1)) * rhs_dil[i] + 1) as isize;
                    let s = strides[i] as isize;
                    match kind {
                        PaddingType::Same | PaddingType::SameLower => {
                            let pad_len = k + s - 2;
                            let pad_a = if s > k - 1 {
                                k - 1
                            } else if matches!(kind, PaddingType::SameLower) {
                                pad_len / 2
                            } else {
                                (pad_len + 1) / 2
                            };
                            (pad_a, pad_len - pad_a)
                        }
                        PaddingType::Valid => {
                            let pad_len = k + s - 2 + (k - s).max(0);
                            let pad_a = k - 1;
                            (pad_a, pad_len - pad_a)
                        }
                    }
                })
                .collect(),
        };
        if transpose_kernel {
            r = core_lax::rev(&r, &numbers.rhs_spec[2..])?;
            numbers.rhs_spec.swap(0, 1);
        }
        let unit_strides = vec![1usize; spatial_rank];
        core_conv::conv_general_dilated(
            &l,
            &r,
            &unit_strides,
            &PaddingSpec::Explicit(&explicit_pads),
            Some(strides),
            Some(&rhs_dil),
            Some(&ConvDimensionNumbersSpec::Permutations(&numbers)),
            1,
            1,
            None,
        )
    })())
}

fn scatter_extrema_core(
    operand: &CoreIrValue,
    scatter_indices: &CoreIrValue,
    updates: &CoreIrValue,
    dimension_numbers: &ScatterDimensionNumbers,
    mode: GatherScatterMode,
    is_min: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let op_shape = core_eval::host_shape(operand)?;
    let idx_shape = core_eval::host_shape(scatter_indices)?;
    let upd_shape = core_eval::host_shape(updates)?;
    if idx_shape.is_empty() {
        return core_lax::scatter(operand, scatter_indices, updates, dimension_numbers, mode);
    }
    let idx_space_rank = idx_shape.len() - 1;
    let k = idx_shape[idx_space_rank];
    let n: usize = idx_shape[..idx_space_rank].iter().product();
    if n == 0 {
        return core_lax::scatter(operand, scatter_indices, updates, dimension_numbers, mode);
    }
    let op_rank = op_shape.len();
    let window_dims: Vec<usize> = (0..op_rank)
        .filter(|d| !dimension_numbers.inserted_window_dims.contains(d))
        .collect();
    let window_extents: Vec<usize> = window_dims.iter().map(|&d| op_shape[d]).collect();
    let w = window_extents.len();

    let mut is_window = vec![false; upd_shape.len()];
    for &pos in &dimension_numbers.update_window_dims {
        if pos >= upd_shape.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "scatter update_window_dims out of range",
            )));
        }
        is_window[pos] = true;
    }
    let mut perm: Vec<usize> = (0..upd_shape.len()).filter(|&p| !is_window[p]).collect();
    perm.extend((0..upd_shape.len()).filter(|&p| is_window[p]));
    let aligned_upd = if perm.iter().enumerate().all(|(i, &p)| i == p) {
        updates.clone()
    } else {
        core_lax::transpose(updates, &perm)?
    };
    let flat_idx = core_lax::reshape(scatter_indices, &[n as isize, k as isize])?;
    let mut flat_upd_shape: Vec<isize> = Vec::with_capacity(1 + w);
    flat_upd_shape.push(n as isize);
    flat_upd_shape.extend(window_extents.iter().map(|&d| d as isize));
    let flat_upd = core_lax::reshape(&aligned_upd, &flat_upd_shape)?;

    let offset_dims: Vec<usize> = (1..1 + w).collect();
    let gather_dnums = GatherDimensionNumbers {
        offset_dims: offset_dims.clone(),
        collapsed_slice_dims: dimension_numbers.inserted_window_dims.clone(),
        start_index_map: dimension_numbers.scatter_dims_to_operand_dims.clone(),
        operand_batching_dims: dimension_numbers.operand_batching_dims.clone(),
        start_indices_batching_dims: dimension_numbers.scatter_indices_batching_dims.clone(),
    };
    let scatter_dnums = ScatterDimensionNumbers {
        update_window_dims: offset_dims,
        inserted_window_dims: dimension_numbers.inserted_window_dims.clone(),
        scatter_dims_to_operand_dims: dimension_numbers.scatter_dims_to_operand_dims.clone(),
        operand_batching_dims: dimension_numbers.operand_batching_dims.clone(),
        scatter_indices_batching_dims: dimension_numbers.scatter_indices_batching_dims.clone(),
    };
    let slice_sizes: Vec<usize> = (0..op_rank)
        .map(|d| {
            if dimension_numbers.inserted_window_dims.contains(&d) {
                1
            } else {
                op_shape[d]
            }
        })
        .collect();
    let gather_mode = match mode {
        GatherScatterMode::Drop => GatherScatterMode::Fill,
        other => other,
    };

    let mut upd_starts = vec![0usize; 1 + w];
    let mut upd_limits = Vec::with_capacity(1 + w);
    upd_limits.push(1);
    upd_limits.extend_from_slice(&window_extents);

    let mut acc = operand.clone();
    for i in 0..n {
        let idx_i = core_lax::slice(&flat_idx, &[i, 0], &[i + 1, k], None)?;
        upd_starts[0] = i;
        upd_limits[0] = i + 1;
        let upd_i = core_lax::slice(&flat_upd, &upd_starts, &upd_limits, None)?;
        let cur = core_lax::gather(&acc, &idx_i, gather_dnums.clone(), &slice_sizes, gather_mode)?;
        let combined = if is_min {
            core_lax::min(&cur, &upd_i)?
        } else {
            core_lax::max(&cur, &upd_i)?
        };
        acc = core_lax::scatter(&acc, &idx_i, &combined, &scatter_dnums, mode)?;
    }
    Ok(acc)
}

/// Scatter-min update (`jax.lax.scatter_min`).
pub fn scatter_min<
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
        scatter_extrema_core(&op, &idx, &upd, dimension_numbers, mode, true)
    })())
}

/// Scatter-max update (`jax.lax.scatter_max`).
pub fn scatter_max<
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
        scatter_extrema_core(&op, &idx, &upd, dimension_numbers, mode, false)
    })())
}

/// Reducer accepted by [`reduce`]: `&ReduceComputation`, `lax_reference::ReduceComputation`,
/// or any binary `Fn(&Array, &Array) -> Array` closure.
pub trait LaxReducer {
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError>;
}

fn validate_reduce_dims(rank: usize, dimensions: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let mut seen = vec![false; rank];
    let mut dims = Vec::with_capacity(dimensions.len());
    for &d in dimensions {
        if d >= rank {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("reduce axis {d} is out of bounds for rank {rank}"),
            )));
        }
        if seen[d] {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("duplicate reduce axis {d}"),
            )));
        }
        seen[d] = true;
        dims.push(d);
    }
    dims.sort_unstable();
    Ok(dims)
}

impl LaxReducer for &ReduceComputation {
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = core_eval::host_shape(operand)?;
        let dims = validate_reduce_dims(shape.len(), dimensions)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (!dims.contains(&i)).then_some(s))
            .collect();
        if dims.iter().any(|&d| shape[d] == 0) {
            return core_lax::broadcast_in_dim(init_value, &out_shape, &[]);
        }
        match self {
            ReduceComputation::Add => {
                let reduced = if dims.is_empty() {
                    operand.clone()
                } else {
                    core_lax::reduce_sum(operand, &dims)?
                };
                core_lax::add(&reduced, init_value)
            }
            ReduceComputation::Max => {
                let reduced = if dims.is_empty() {
                    operand.clone()
                } else {
                    core_lax::reduce_max(operand, &dims)?
                };
                core_lax::max(&reduced, init_value)
            }
            ReduceComputation::Min => {
                let reduced = if dims.is_empty() {
                    operand.clone()
                } else {
                    core_lax::reduce_min(operand, &dims)?
                };
                core_lax::min(&reduced, init_value)
            }
            ReduceComputation::Generic(_) => {
                if dims.is_empty() {
                    let window_dims = vec![1usize; shape.len()];
                    let strides = vec![1usize; shape.len()];
                    let pads = vec![(0isize, 0isize); shape.len()];
                    let out = core_win::reduce_window(
                        std::slice::from_ref(operand),
                        std::slice::from_ref(init_value),
                        self,
                        &window_dims,
                        Some(&strides),
                        &PaddingSpec::Explicit(&pads),
                        None,
                        None,
                    )?;
                    return single_result(out, "reduce");
                }
                let window_dims: Vec<usize> = (0..shape.len())
                    .map(|i| if dims.contains(&i) { shape[i] } else { 1 })
                    .collect();
                let strides = vec![1usize; shape.len()];
                let pads = vec![(0isize, 0isize); shape.len()];
                let out = core_win::reduce_window(
                    std::slice::from_ref(operand),
                    std::slice::from_ref(init_value),
                    self,
                    &window_dims,
                    Some(&strides),
                    &PaddingSpec::Explicit(&pads),
                    None,
                    None,
                )?;
                let reduced = single_result(out, "reduce")?;
                core_lax::squeeze(&reduced, &dims)
            }
        }
    }
}

impl LaxReducer for core_ref::ReduceComputation {
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let host_op = core_eval::value_as_ndarray_host(operand)?;
        let host_init = core_eval::value_as_ndarray_host(init_value)?;
        let init_scalar = host_init.scalar_value().map_err(|e| {
            CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, e.to_string()))
        })?;
        let dims: Vec<isize> = dimensions.iter().map(|&d| d as isize).collect();
        let out = core_ref::reduce(&host_op, init_scalar, self, &dims).map_err(|e| {
            CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, e.to_string()))
        })?;
        Ok(Arc::new(out) as CoreIrValue)
    }
}

impl<F> LaxReducer for F
where
    F: Fn(&Array, &Array) -> Array,
{
    fn apply_reduce(
        self,
        operand: &CoreIrValue,
        init_value: &CoreIrValue,
        dimensions: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = core_eval::host_shape(operand)?;
        let dims = validate_reduce_dims(shape.len(), dimensions)?;
        let out_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (!dims.contains(&i)).then_some(s))
            .collect();
        let mut acc = Array::from_core(core_lax::broadcast_in_dim(init_value, &out_shape, &[])?)?;
        if dims.is_empty() {
            let op_arr = Array::from_core(operand.clone())?;
            return self(&acc, &op_arr).to_core();
        }
        let red_extents: Vec<usize> = dims.iter().map(|&d| shape[d]).collect();
        let total: usize = red_extents.iter().product();
        if total == 0 {
            return acc.to_core();
        }
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        for flat in 0..total {
            let mut rem = flat;
            for idx in (0..dims.len()).rev() {
                let ext = red_extents[idx];
                let coord = rem % ext;
                rem /= ext;
                let axis = dims[idx];
                starts[axis] = coord;
                limits[axis] = coord + 1;
            }
            let sliced = core_lax::slice(operand, &starts, &limits, None)?;
            let elem = Array::from_core(core_lax::squeeze(&sliced, &dims)?)?;
            acc = self(&acc, &elem);
        }
        acc.to_core()
    }
}

/// Reduce `operand` along `dimensions` with initial scalar `init_value` (`jax.lax.reduce`).
pub fn reduce<A: NumpyOperand + ?Sized, I: NumpyOperand + ?Sized, R: LaxReducer>(
    operand: &A,
    init_value: &I,
    computation: R,
    dimensions: &[usize],
) -> A::Output {
    A::finish((|| {
        let op = operand.core_value()?;
        let init = init_value.core_value()?;
        computation.apply_reduce(&op, &init, dimensions)
    })())
}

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
        NdArrayValue::scalar(NdArrayScalar::I64(*self as i64))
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

#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated_patches<A: NumpyOperand + ?Sized>(
    lhs: &A,
    filter_shape: &[usize],
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    precision: Option<&PrecisionLike>,
    preferred_element_type: Option<DType>,
) -> A::Output {
    A::finish(lhs.core_value().and_then(|l| {
        core_other::conv_general_dilated_patches(
            &l,
            filter_shape,
            window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
            precision,
            preferred_element_type,
        )
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn conv_general_dilated_local<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    window_strides: &[usize],
    padding: &PaddingSpec<'_>,
    filter_shape: &[usize],
    lhs_dilation: Option<&[usize]>,
    rhs_dilation: Option<&[usize]>,
    dimension_numbers: Option<&ConvDimensionNumbersSpec<'_>>,
    precision: Option<&PrecisionLike>,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        core_other::conv_general_dilated_local(
            &l,
            &r,
            window_strides,
            padding,
            filter_shape,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
            precision,
        )
    })())
}

pub fn scaled_dot<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    lhs: &A,
    rhs: &B,
    lhs_scale: Option<&A>,
    rhs_scale: Option<&B>,
    dimension_numbers: Option<&DotDimensionNumbers>,
    preferred_element_type: Option<DType>,
) -> A::Output {
    A::finish((|| {
        let l = lhs.core_value()?;
        let r = rhs.core_value()?;
        let ls = lhs_scale.map(NumpyOperand::core_value).transpose()?;
        let rs = rhs_scale.map(NumpyOperand::core_value).transpose()?;
        core_scaled_dot::scaled_dot(
            &l,
            &r,
            ls.as_ref(),
            rs.as_ref(),
            dimension_numbers,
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

/// Single operand or operand sequence accepted by [`reduce_window`], [`cond`], and [`while_loop`].
pub trait LaxOperands {
    type Output;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError>;
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, name: &str) -> Self::Output;
}

fn finish_array_vec(result: Result<Vec<CoreIrValue>, CoreIrError>) -> Vec<Array> {
    or_panic(result.and_then(|vs| vs.into_iter().map(Array::from_core).collect()))
}

impl LaxOperands for Array {
    type Output = Array;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.to_core()?])
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, name: &str) -> Self::Output {
        or_panic(
            result
                .and_then(|v| single_result(v, name))
                .and_then(Array::from_core),
        )
    }
}

impl LaxOperands for CoreIrValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.clone()])
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, name: &str) -> Self::Output {
        result.and_then(|v| single_result(v, name))
    }
}

impl LaxOperands for [Array] {
    type Output = Vec<Array>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.iter().map(Array::to_core).collect()
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        finish_array_vec(result)
    }
}

impl LaxOperands for [&Array] {
    type Output = Vec<Array>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.iter().map(|a| a.to_core()).collect()
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        finish_array_vec(result)
    }
}

impl LaxOperands for [CoreIrValue] {
    type Output = Result<Vec<CoreIrValue>, CoreIrError>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(self.to_vec())
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        result
    }
}

impl LaxOperands for [&CoreIrValue] {
    type Output = Result<Vec<CoreIrValue>, CoreIrError>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(self.iter().map(|v| (*v).clone()).collect())
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        result
    }
}

macro_rules! impl_lax_operands_seq {
    ($($($lt:lifetime)? : $ty:ty),+ $(,)?) => {
        $(
            impl<$($lt)?> LaxOperands for Vec<$ty> {
                type Output = <[$ty] as LaxOperands>::Output;
                fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    self.as_slice().core_values()
                }
                fn finish_outputs(
                    result: Result<Vec<CoreIrValue>, CoreIrError>,
                    name: &str,
                ) -> Self::Output {
                    <[$ty] as LaxOperands>::finish_outputs(result, name)
                }
            }
            impl<$($lt,)? const N: usize> LaxOperands for [$ty; N] {
                type Output = <[$ty] as LaxOperands>::Output;
                fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    self.as_slice().core_values()
                }
                fn finish_outputs(
                    result: Result<Vec<CoreIrValue>, CoreIrError>,
                    name: &str,
                ) -> Self::Output {
                    <[$ty] as LaxOperands>::finish_outputs(result, name)
                }
            }
        )+
    };
}

impl_lax_operands_seq!(: Array, 'a: &'a Array, : CoreIrValue, 'a: &'a CoreIrValue);

#[allow(clippy::too_many_arguments)]
pub fn reduce_window<A: LaxOperands + ?Sized, I: LaxOperands + ?Sized>(
    operands: &A,
    init_values: &I,
    computation: &ReduceComputation,
    window_dimensions: &[usize],
    window_strides: Option<&[usize]>,
    padding: &PaddingSpec<'_>,
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> A::Output {
    A::finish_outputs(
        (|| {
            let ops = operands.core_values()?;
            let inits = init_values.core_values()?;
            core_win::reduce_window(
                &ops,
                &inits,
                computation,
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            )
        })(),
        "reduce_window",
    )
}

pub fn cond<A: LaxOperands + ?Sized>(
    index: usize,
    operands: &A,
    branches: &[Jaxpr],
) -> A::Output {
    A::finish_outputs(
        operands
            .core_values()
            .and_then(|ops| core_lax::cond(index, &ops, branches)),
        "cond",
    )
}

pub fn while_loop<A: LaxOperands + ?Sized>(
    cond_jaxpr: &Jaxpr,
    body_jaxpr: &Jaxpr,
    cond_nconsts: usize,
    body_nconsts: usize,
    operands: &A,
) -> A::Output {
    A::finish_outputs(
        operands.core_values().and_then(|ops| {
            core_lax::while_loop(cond_jaxpr, body_jaxpr, cond_nconsts, body_nconsts, &ops)
        }),
        "while_loop",
    )
}

/// Sort one or more operands along `dimension` (`jax.lax.sort`).
pub fn sort<A: LaxOperands + ?Sized>(
    operands: &A,
    dimension: isize,
    is_stable: bool,
    num_keys: usize,
) -> A::Output {
    A::finish_outputs(
        operands
            .core_values()
            .and_then(|ops| core_lax::sort(&ops, dimension, is_stable, num_keys)),
        "sort",
    )
}

/// Operand type supporting pair-valued lax outputs such as [`sort_key_val`].
#[doc(hidden)]
pub trait LaxPairOperand: NumpyOperand {
    type PairOutput;
    fn finish_pair(result: Result<(CoreIrValue, CoreIrValue), CoreIrError>) -> Self::PairOutput;
}

macro_rules! impl_lax_pair_core {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LaxPairOperand for $ty {
                type PairOutput = Result<(CoreIrValue, CoreIrValue), CoreIrError>;
                fn finish_pair(result: Self::PairOutput) -> Self::PairOutput {
                    result
                }
            }
        )+
    };
}
impl_lax_pair_core!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);

macro_rules! impl_lax_pair_array {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LaxPairOperand for $ty {
                type PairOutput = (Array, Array);
                fn finish_pair(
                    result: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::PairOutput {
                    or_panic(result.and_then(|(k, v)| Ok((Array::from_core(k)?, Array::from_core(v)?))))
                }
            }
        )+
    };
}
impl_lax_pair_array!(Array, &Array);

/// Sort `keys` and apply the same permutation to `values` (`jax.lax.sort_key_val`).
pub fn sort_key_val<K: LaxPairOperand + ?Sized, V: NumpyOperand + ?Sized>(
    keys: &K,
    values: &V,
    dimension: isize,
    is_stable: bool,
) -> K::PairOutput {
    K::finish_pair((|| {
        let k = keys.core_value()?;
        let v = values.core_value()?;
        core_lax::sort_key_val(&k, &v, dimension, is_stable)
    })())
}

/// Scalar integer index accepted by [`switch`].
pub trait SwitchIndex {
    fn to_switch_index(&self) -> Result<isize, &'static str>;
}

macro_rules! impl_switch_int {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SwitchIndex for $ty {
                fn to_switch_index(&self) -> Result<isize, &'static str> {
                    Ok(*self as isize)
                }
            }
        )+
    };
}
impl_switch_int!(isize, i32, i64, usize);

impl SwitchIndex for Array {
    fn to_switch_index(&self) -> Result<isize, &'static str> {
        let host = self
            .to_host()
            .map_err(|_| "switch index must be a concrete scalar integer")?;
        if !host.shape().is_empty() {
            return Err("switch index must be a scalar");
        }
        match host
            .scalar_value()
            .map_err(|_| "switch index must be a scalar")?
        {
            NdArrayScalar::I64(v) => Ok(v as isize),
            NdArrayScalar::U64(v) => Ok(v as isize),
            _ => Err("switch index must have an integer dtype"),
        }
    }
}

impl<T: SwitchIndex + ?Sized> SwitchIndex for &T {
    fn to_switch_index(&self) -> Result<isize, &'static str> {
        (**self).to_switch_index()
    }
}

/// Multi-branch selection with upstream index clamping (`jax.lax.switch`).
pub fn switch<I: SwitchIndex, T, R, F>(
    index: I,
    branches: &[F],
    operand: T,
) -> Result<R, &'static str>
where
    F: Fn(T) -> R,
{
    if branches.is_empty() {
        return Err("Empty branch sequence");
    }
    let idx = (index.to_switch_index()? as i32).clamp(0, (branches.len() - 1) as i32) as usize;
    Ok(branches[idx](operand))
}

fn slice_axis0(xs: &Array, i: usize) -> Array {
    let shape = xs.shape();
    let mut starts = vec![0usize; shape.len()];
    starts[0] = i;
    let mut limits = shape.to_vec();
    limits[0] = i + 1;
    squeeze(&slice(xs, &starts, &limits, None), &[0])
}

fn stack_axis0(ys: &[Array]) -> Array {
    let expanded: Vec<Array> = ys
        .iter()
        .map(|y| {
            let mut new_shape = Vec::with_capacity(y.ndim() + 1);
            new_shape.push(1isize);
            new_shape.extend(y.shape().iter().map(|&d| d as isize));
            reshape(y, &new_shape)
        })
        .collect();
    concatenate(&expanded, 0)
}

/// Input sequence accepted by [`scan`]: either a [`jax::Array`](Array) (scanned along axis 0,
/// stacking `Array` outputs along axis 0) or any generic [`IntoIterator`] (returning `Vec<Y>`).
pub trait ScanInput<Y> {
    type Item;
    type Output;
    fn run_scan<C, F>(self, f: F, init: C) -> (C, Self::Output)
    where
        F: Fn(C, Self::Item) -> (C, Y);
}

impl<I, Y> ScanInput<Y> for I
where
    I: IntoIterator,
{
    type Item = I::Item;
    type Output = Vec<Y>;

    fn run_scan<C, F>(self, f: F, init: C) -> (C, Vec<Y>)
    where
        F: Fn(C, Self::Item) -> (C, Y),
    {
        crate::_src::lax::control_flow::loops::scan(f, init, self)
    }
}

impl ScanInput<Array> for &Array {
    type Item = Array;
    type Output = Array;

    fn run_scan<C, F>(self, f: F, init: C) -> (C, Array)
    where
        F: Fn(C, Array) -> (C, Array),
    {
        if self.ndim() == 0 {
            or_panic::<()>(Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "scan over Array requires rank >= 1",
            ))));
        }
        let n = self.shape()[0];
        let elems = (0..n).map(|i| slice_axis0(self, i));
        let (carry, ys) = crate::_src::lax::control_flow::loops::scan(f, init, elems);
        let stacked = if ys.is_empty() {
            empty_array(&[0], self.dtype())
        } else {
            stack_axis0(&ys)
        };
        (carry, stacked)
    }
}

impl ScanInput<Array> for Array {
    type Item = Array;
    type Output = Array;

    fn run_scan<C, F>(self, f: F, init: C) -> (C, Array)
    where
        F: Fn(C, Array) -> (C, Array),
    {
        (&self).run_scan(f, init)
    }
}

/// Scan `f` across leading axis of an [`Array`] (returning `(carry, stacked_ys)`) or across
/// any generic `IntoIterator` (returning `(carry, Vec<Y>)`) (`jax.lax.scan`).
pub fn scan<C, S, Y, F>(f: F, init: C, xs: S) -> (C, S::Output)
where
    S: ScanInput<Y>,
    F: Fn(C, S::Item) -> (C, Y),
{
    xs.run_scan(f, init)
}

/// Map `f` over axis-0 slices of `xs` and stack the results along axis 0 (`jax.lax.map`).
pub fn map<F>(f: F, xs: &Array) -> Array
where
    F: Fn(&Array) -> Array,
{
    if xs.ndim() == 0 {
        or_panic::<()>(Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "lax.map requires an array with rank >= 1",
        ))));
    }
    let n = xs.shape()[0];
    if n == 0 {
        let elem_shape: Vec<num_bigint::BigInt> = xs.shape()[1..]
            .iter()
            .map(|&d| num_bigint::BigInt::from(d))
            .collect();
        let elem_aval = crate::_src::core::ShapedArray::new(elem_shape, xs.dtype(), false);
        let out_aval = or_panic(crate::eval_shape_array(|args| f(&args[0]), &[elem_aval]));
        let mut out_shape = vec![0usize];
        let dtype = if let Some(first) = out_aval.first() {
            out_shape.extend(
                first
                    .shape()
                    .iter()
                    .map(|d| d.to_string().parse::<usize>().unwrap_or(0)),
            );
            first.dtype()
        } else {
            xs.dtype()
        };
        return empty_array(&out_shape, dtype);
    }
    let ys: Vec<Array> = (0..n).map(|i| f(&slice_axis0(xs, i))).collect();
    stack_axis0(&ys)
}

/// Scalar boolean predicate accepted by [`cond_array`] and [`while_loop_array`].
pub trait CondPred {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError>;
    fn as_traced_array(&self) -> Option<&Array> {
        None
    }
}

fn scalar_array_bool(array: &Array) -> Result<Option<bool>, CoreIrError> {
    if array.as_native().is_none() {
        return Ok(None);
    }
    let host = array.to_host()?;
    if !host.shape().is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("predicate must be a scalar, got shape {:?}", host.shape()),
        )));
    }
    match host.scalar_value().map_err(|e| {
        CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, e.to_string()))
    })? {
        NdArrayScalar::Bool(b) => Ok(Some(b)),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("predicate must have bool dtype, got {other:?}"),
        ))),
    }
}

impl CondPred for bool {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError> {
        Ok(Some(*self))
    }
}

impl CondPred for Array {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError> {
        scalar_array_bool(self)
    }
    fn as_traced_array(&self) -> Option<&Array> {
        Some(self)
    }
}

impl<T: CondPred + ?Sized> CondPred for &T {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError> {
        (**self).as_concrete_bool()
    }
    fn as_traced_array(&self) -> Option<&Array> {
        (**self).as_traced_array()
    }
}

/// Conditional execution over [`Array`] closures (`jax.lax.cond(pred, true_fun, false_fun, operand)`).
pub fn cond_array<P, F1, F2>(pred: P, true_fun: F1, false_fun: F2, operand: &Array) -> Array
where
    P: CondPred,
    F1: FnOnce(&Array) -> Array,
    F2: FnOnce(&Array) -> Array,
{
    match or_panic(pred.as_concrete_bool()) {
        Some(true) => true_fun(operand),
        Some(false) => false_fun(operand),
        // Python's `lax.cond` binds `cond_p` with `(false_jaxpr, true_jaxpr)` and an int32 index,
        // so a traced predicate becomes real control flow instead of evaluating both branches.
        None => {
            let predicate = pred.as_traced_array().expect("traced predicate array");
            let pred_core = or_panic(predicate.to_core());
            let operand_core = or_panic(operand.to_core());
            let operand_aval = operand.shaped_array();
            let mut true_fn = Some(true_fun);
            let (true_jaxpr, _) = or_panic(crate::_src::api::trace_to_jaxpr(
                move |args| {
                    let fun = true_fn.take().expect("true branch traced once");
                    let out = fun(&Array::from_core(args[0].clone())?);
                    Ok(vec![out.to_core()?])
                },
                std::slice::from_ref(&operand_aval),
            ));
            let mut false_fn = Some(false_fun);
            let (false_jaxpr, _) = or_panic(crate::_src::api::trace_to_jaxpr(
                move |args| {
                    let fun = false_fn.take().expect("false branch traced once");
                    let out = fun(&Array::from_core(args[0].clone())?);
                    Ok(vec![out.to_core()?])
                },
                std::slice::from_ref(&operand_aval),
            ));
            let outputs = or_panic(crate::_src::lax::lax::cond_on(
                &pred_core,
                std::slice::from_ref(&operand_core),
                &[false_jaxpr, true_jaxpr],
            ));
            or_panic(Array::from_core(outputs.into_iter().next().expect("cond output")))
        }
    }
}

/// Loop over [`Array`] carry state (`jax.lax.while_loop(cond_fun, body_fun, init_val)`).
pub fn while_loop_array<C, P, B>(cond_fun: C, body_fun: B, init_val: &Array) -> Array
where
    C: Fn(&Array) -> P,
    P: CondPred,
    B: Fn(&Array) -> Array,
{
    let mut carry = init_val.clone();
    loop {
        match or_panic(cond_fun(&carry).as_concrete_bool()) {
            Some(true) => carry = body_fun(&carry),
            Some(false) => return carry,
            None => or_panic::<()>(Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ConcretizationTypeError,
                "while_loop_array condition must evaluate to a concrete scalar bool",
            )))),
        }
    }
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
    use crate::_src::ndarray_host::NdArrayStorage;
    use crate::{Array, numpy as jnp};

    fn f32s(a: &Array) -> Vec<f32> {
        a.as_f32_vec().expect("f32 data")
    }

    fn i32s(a: &Array) -> Vec<i32> {
        match a.to_host().unwrap().storage() {
            NdArrayStorage::I32(v) => v.clone(),
            other => panic!("expected i32 storage, got {other:?}"),
        }
    }

    fn bools(a: &Array) -> Vec<bool> {
        match a.to_host().unwrap().storage() {
            NdArrayStorage::Bool(v) => v.clone(),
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

    #[test]
    fn reduce_window_collectives_and_control_flow_array_wrappers() {
        let v = jnp::array([1.0f32, 3.0, 2.0, 4.0]);
        let zero = jnp::array(0.0f32);
        let rw = reduce_window(
            &v,
            &zero,
            &ReduceComputation::Add,
            &[2],
            Some(&[1]),
            &PaddingSpec::Explicit(&[(0, 0)]),
            None,
            None,
        );
        assert_eq!(f32s(&rw), vec![4.0, 5.0, 6.0]);
        let rw_vec = reduce_window(
            &[&v],
            &[&zero],
            &ReduceComputation::Add,
            &[2],
            Some(&[1]),
            &PaddingSpec::Explicit(&[(0, 0)]),
            None,
            None,
        );
        assert_eq!(f32s(&rw_vec[0]), vec![4.0, 5.0, 6.0]);
        // Backwards-compatible `&[CoreIrValue]` + fn-pointer coercion
        let rw_fn: fn(
            &[CoreIrValue],
            &[CoreIrValue],
            &ReduceComputation,
            &[usize],
            Option<&[usize]>,
            &PaddingSpec<'_>,
            Option<&[usize]>,
            Option<&[usize]>,
        ) -> Result<Vec<CoreIrValue>, CoreIrError> = reduce_window;
        let vc = v.to_core().unwrap();
        let zc = zero.to_core().unwrap();
        assert!(
            rw_fn(
                &[vc],
                &[zc],
                &ReduceComputation::Add,
                &[2],
                Some(&[1]),
                &PaddingSpec::Explicit(&[(0, 0)]),
                None,
                None,
            )
            .is_ok()
        );

        // Collectives: psum, pmean, pmax, pmin
        let sizes = AxisSizes::new().with("i", 4);
        let m = jnp::array([[1.0f32, 4.0], [3.0, 2.0]]);
        assert_eq!(f32s(&psum(&jnp::array([1.0f32, 2.0]), &[AxisName::named("i")], None, &sizes)), vec![4.0, 8.0]);
        assert_eq!(f32s(&pmean(&jnp::array([2.0f32, 6.0]), &[AxisName::named("i")], None, &sizes)), vec![2.0, 6.0]);
        assert_eq!(f32s(&pmax(&m, &[AxisName::Positional(0)], None)), vec![3.0, 4.0]);
        assert_eq!(f32s(&pmin(&m, &[AxisName::Positional(1)], None)), vec![1.0, 2.0]);
        let psum_fn: fn(
            &CoreIrValue,
            &[AxisName],
            Option<&[Vec<usize>]>,
            &AxisSizes,
        ) -> Result<CoreIrValue, CoreIrError> = psum;
        assert!(psum_fn(&m.to_core().unwrap(), &[AxisName::Positional(0)], None, &AxisSizes::new()).is_ok());

        // cond_array (bool, concrete scalar Array, and traced predicate under grad)
        let x = jnp::array(3.0f32);
        assert_eq!(f32s(&cond_array(true, |a| a + 2.0f32, |a| a - 2.0f32, &x)), vec![5.0]);
        assert_eq!(f32s(&cond_array(&jnp::array(false), |a| a + 2.0f32, |a| a - 2.0f32, &x)), vec![1.0]);
        let g = crate::grad(|a: &Array| {
            cond_array(gt(a, &jnp::array(0.0f32)), |z| z * z, |z| z * 3.0f32, a)
        })(&jnp::array(4.0f32));
        assert!((f32s(&g)[0] - 8.0).abs() < 1e-5);

        // while_loop_array (both Array-returning and bool-returning cond_fun)
        let limit = jnp::array(5.0f32);
        let out = while_loop_array(|a| lt(a, &limit), |a| a + 1.0f32, &jnp::array(1.0f32));
        assert_eq!(f32s(&out), vec![5.0]);
        let out2 = while_loop_array(
            |a| a.as_f32_vec().unwrap()[0] < 4.0,
            |a| a + 1.0f32,
            &jnp::array(0.0f32),
        );
        assert_eq!(f32s(&out2), vec![4.0]);

        // Generic jaxpr-level `cond` and `while_loop` accept `&Array` and `&[CoreIrValue]`
        let inc = crate::make_jaxpr_array(|xs| &xs[0] + 1.0f32, &[&x]).unwrap();
        let dbl = crate::make_jaxpr_array(|xs| &xs[0] * 2.0f32, &[&x]).unwrap();
        assert_eq!(f32s(&cond(0, &x, &[inc.clone(), dbl.clone()])), vec![4.0]);
        assert_eq!(f32s(&cond(1, &x, &[inc.clone(), dbl])), vec![6.0]);
        let cond_j = crate::make_jaxpr_array(|xs| lt(&xs[0], &limit), &[&x]).unwrap();
        assert_eq!(f32s(&while_loop(&cond_j, &inc, 0, 0, &jnp::array(1.0f32))), vec![5.0]);
        let cond_fn: fn(usize, &[CoreIrValue], &[Jaxpr]) -> Result<Vec<CoreIrValue>, CoreIrError> =
            cond;
        let while_fn: fn(
            &Jaxpr,
            &Jaxpr,
            usize,
            usize,
            &[CoreIrValue],
        ) -> Result<Vec<CoreIrValue>, CoreIrError> = while_loop;
        assert!(cond_fn(0, &[x.to_core().unwrap()], &[inc.clone()]).is_ok());
        assert!(while_fn(&cond_j, &inc, 0, 0, &[jnp::array(5.0f32).to_core().unwrap()]).is_ok());
    }

    #[test]
    fn control_flow_switch_scan_fori_loop_and_map() {
        // switch with integer index and scalar Array index (including clamping)
        let x = jnp::array([1.0f32, 2.0]);
        let branches: [fn(&Array) -> Array; 3] = [
            |a| a + 1.0f32,
            |a| a * 2.0f32,
            |a| a * 10.0f32,
        ];
        assert_eq!(f32s(&switch(0, &branches, &x).unwrap()), vec![2.0, 3.0]);
        assert_eq!(f32s(&switch(1isize, &branches, &x).unwrap()), vec![2.0, 4.0]);
        assert_eq!(f32s(&switch(99, &branches, &x).unwrap()), vec![10.0, 20.0]);
        assert_eq!(f32s(&switch(&jnp::array(1i32), &branches, &x).unwrap()), vec![2.0, 4.0]);

        // fori_loop on Array and generic i32
        let sum_arr = fori_loop(0, 5, |i, acc: Array| &acc + (i as f32), jnp::array(0.0f32));
        assert_eq!(f32s(&sum_arr), vec![10.0]);
        let sum_int = fori_loop(1, 5, |i, acc: i32| acc + i as i32, 0);
        assert_eq!(sum_int, 10);

        // scan on Array (1D and 2D) and generic IntoIterator
        let xs = jnp::array([1.0f32, 2.0, 3.0, 4.0]);
        let (carry, ys) = scan(
            |c: Array, x: Array| {
                let next = &c + &x;
                (next.clone(), next)
            },
            jnp::array(0.0f32),
            &xs,
        );
        assert_eq!(f32s(&carry), vec![10.0]);
        assert_eq!(ys.shape(), &[4]);
        assert_eq!(f32s(&ys), vec![1.0, 3.0, 6.0, 10.0]);

        let (c_gen, ys_gen) = scan(|c: i32, v: i32| (c + v, c + v), 0, [1, 2, 3]);
        assert_eq!((c_gen, ys_gen), (6, vec![1, 3, 6]));

        // map over 1D and 2D arrays + grad through map
        let mapped = map(|elem| elem * elem + 1.0f32, &xs);
        assert_eq!(mapped.shape(), &[4]);
        assert_eq!(f32s(&mapped), vec![2.0, 5.0, 10.0, 17.0]);
        let mat = jnp::array([[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let row_sums = map(|row| reduce_sum(row, &[0]), &mat);
        assert_eq!(row_sums.shape(), &[3]);
        assert_eq!(f32s(&row_sums), vec![3.0, 7.0, 11.0]);
        let empty_xs = empty_array(&[0, 2], DType::Float32);
        assert_eq!(map(|row| reduce_sum(row, &[0]), &empty_xs).shape(), &[0]);
    }

    #[test]
    fn reduce_conv_broadcast_bitcast_batch_matmul_conv_transpose_scatter_extrema() {
        // reduce with &ReduceComputation, lax_reference::ReduceComputation, and closure
        let m = jnp::array([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(
            f32s(&reduce(&m, &jnp::array(10.0f32), &ReduceComputation::Add, &[1])),
            vec![16.0, 25.0]
        );
        assert_eq!(
            f32s(&reduce(&m, &jnp::array(5.0f32), &ReduceComputation::Max, &[0])),
            vec![5.0, 5.0, 6.0]
        );
        assert_eq!(
            f32s(&reduce(
                &m,
                &jnp::array(2.0f32),
                crate::_src::lax_reference::ReduceComputation::Mul,
                &[1]
            )),
            vec![12.0, 240.0]
        );
        assert_eq!(
            f32s(&reduce(&m, &jnp::array(1.0f32), |a: &Array, b: &Array| a * b, &[1])),
            vec![6.0, 120.0]
        );

        // broadcast
        let v = jnp::array([1.0f32, 2.0, 3.0]);
        let bc = broadcast(&v, &[2]);
        assert_eq!(bc.shape(), &[2, 3]);
        assert_eq!(f32s(&bc), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

        // bitcast_convert_type
        let f_arr = jnp::array([1.0f32, -2.0]);
        let bits = bitcast_convert_type(&f_arr, DType::Int32);
        assert_eq!(i32s(&bits), vec![1.0f32.to_bits() as i32, (-2.0f32).to_bits() as i32]);
        let back = bitcast_convert_type(&bits, DType::Float32);
        assert_eq!(f32s(&back), vec![1.0, -2.0]);

        // conv
        let lhs = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0]), &[1, 1, 4]);
        let rhs = reshape(&jnp::array([1.0f32, 2.0]), &[1, 1, 2]);
        let c = conv(&lhs, &rhs, &[1], &PaddingSpec::Type(PaddingType::Valid));
        assert_eq!(c.shape(), &[1, 1, 3]);
        assert_eq!(f32s(&c), vec![5.0, 8.0, 11.0]);

        // conv_transpose + adjoint identity <conv(x, k), y> == <x, conv_transpose(y, k, transpose_kernel=true)>
        let x_ct = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0, 5.0]), &[1, 1, 5]);
        let k_ct = reshape(&jnp::array([1.0f32, -2.0, 3.0]), &[1, 1, 3]);
        let fwd = conv(&x_ct, &k_ct, &[2], &PaddingSpec::Type(PaddingType::Valid));
        assert_eq!(fwd.shape(), &[1, 1, 2]);
        let y_ct = reshape(&jnp::array([7.0f32, -3.0]), &[1, 1, 2]);
        let adj = conv_transpose(
            &y_ct,
            &k_ct,
            &[2],
            &PaddingSpec::Type(PaddingType::Valid),
            None,
            None,
            true,
        );
        assert_eq!(adj.shape(), x_ct.shape());
        let lhs_inner = f32s(&reduce_sum(&mul(&fwd, &y_ct), &[0, 1, 2]))[0];
        let rhs_inner = f32s(&reduce_sum(&mul(&x_ct, &adj), &[0, 1, 2]))[0];
        assert!((lhs_inner - rhs_inner).abs() < 1e-5, "{lhs_inner} vs {rhs_inner}");
        let same_ct = conv_transpose(
            &y_ct,
            &k_ct,
            &[2],
            &PaddingSpec::Type(PaddingType::Same),
            None,
            None,
            false,
        );
        assert_eq!(same_ct.shape(), &[1, 1, 4]);

        // batch_matmul (3D batched)
        let a = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0]), &[2, 2, 2]);
        let b = reshape(&jnp::array([1.0f32, 0.0, 0.0, 1.0, 5.0, 6.0, 7.0, 8.0]), &[2, 2, 2]);
        let bm = batch_matmul(&a, &b);
        assert_eq!(bm.shape(), &[2, 2, 2]);
        assert_eq!(f32s(&bm), vec![1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]);

        // scatter_min & scatter_max (including duplicate indices!)
        let op = jnp::array([10.0f32, 10.0, 10.0, 10.0]);
        let idx = reshape(&jnp::array([1i32, 1, 3]), &[3, 1]);
        let upd = jnp::array([2.0f32, 5.0, 15.0]);
        let sdims = ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            ..Default::default()
        };
        assert_eq!(
            f32s(&scatter_min(&op, &idx, &upd, &sdims, GatherScatterMode::Clip)),
            vec![10.0, 2.0, 10.0, 10.0]
        );
        assert_eq!(
            f32s(&scatter_max(&op, &idx, &upd, &sdims, GatherScatterMode::Clip)),
            vec![10.0, 10.0, 10.0, 15.0]
        );
    }

    #[test]
    fn wrapped_tail_ops_and_core_compat() {
        // empty_array / iota_array + legacy empty / iota
        let e = empty_array(&[2, 3], DType::Float32);
        assert_eq!(e.shape(), &[2, 3]);
        assert!(empty(&[2, 3], DType::Float32).is_ok());

        let io = iota_array(DType::Int32, &[2, 3], 1);
        assert_eq!(i32s(&io), vec![0, 1, 2, 0, 1, 2]);
        assert!(iota(DType::Int32, &[3], 0).is_ok());

        // fft / fft_from_str on Array & fn-pointer coercion
        let sig = jnp::array([1.0f32, 0.0, -1.0, 0.0]);
        let spec = fft(&sig, FftType::RFFT, &[4]);
        assert_eq!(spec.shape(), &[3]);
        let rec = fft_from_str(&spec, "irfft", &[4]);
        assert_eq!(rec.shape(), &[4]);
        let rec_v = f32s(&rec);
        for (a, b) in rec_v.iter().zip([1.0f32, 0.0, -1.0, 0.0]) {
            assert!((a - b).abs() < 1e-5);
        }
        let fft_fn: fn(&CoreIrValue, FftType, &[usize]) -> Result<CoreIrValue, CoreIrError> = fft;
        assert!(fft_fn(&sig.to_core().unwrap(), FftType::RFFT, &[4]).is_ok());

        // sort & sort_key_val on Array & CoreIrValue
        let unsorted = jnp::array([3.0f32, 1.0, 2.0]);
        assert_eq!(f32s(&sort(&unsorted, -1, true, 1)), vec![1.0, 2.0, 3.0]);
        let vals = jnp::array([30.0f32, 10.0, 20.0]);
        let (sk, sv) = sort_key_val(&unsorted, &vals, -1, true);
        assert_eq!(f32s(&sk), vec![1.0, 2.0, 3.0]);
        assert_eq!(f32s(&sv), vec![10.0, 20.0, 30.0]);
        let sort_fn: fn(&[CoreIrValue], isize, bool, usize) -> Result<Vec<CoreIrValue>, CoreIrError> =
            sort;
        let skv_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            isize,
            bool,
        ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = sort_key_val;
        assert!(sort_fn(&[unsorted.to_core().unwrap()], -1, true, 1).is_ok());
        assert!(skv_fn(&unsorted.to_core().unwrap(), &vals.to_core().unwrap(), -1, true).is_ok());

        // conv_general_dilated_patches & conv_general_dilated_local on Array
        let lhs = reshape(&jnp::array([1.0f32, 2.0, 3.0]), &[1, 1, 3]);
        let patches = conv_general_dilated_patches(
            &lhs,
            &[2],
            &[1],
            &PaddingSpec::Type(PaddingType::Valid),
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(patches.shape(), &[1, 2, 2]);
        let rhs_local = reshape(&jnp::array([1.0f32, 1.0, 2.0, 2.0]), &[1, 2, 2]);
        let local = conv_general_dilated_local(
            &lhs,
            &rhs_local,
            &[1],
            &PaddingSpec::Type(PaddingType::Valid),
            &[2],
            None,
            None,
            None,
            None,
        );
        assert_eq!(local.shape(), &[1, 1, 2]);

        // pxor on Array (empty axes identity) & fn-pointer coercion
        let bits = jnp::array([1i32, 2, 3]);
        assert_eq!(i32s(&pxor(&bits, &[], None)), vec![1, 2, 3]);
        let pxor_fn: fn(
            &CoreIrValue,
            &[AxisName],
            Option<&[Vec<usize>]>,
        ) -> Result<CoreIrValue, CoreIrError> = pxor;
        assert!(pxor_fn(&bits.to_core().unwrap(), &[], None).is_ok());

        // scaled_dot fn-pointer coercion (host execution stops at bfloat16 boundary)
        let sd_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            Option<&CoreIrValue>,
            Option<&CoreIrValue>,
            Option<&DotDimensionNumbers>,
            Option<DType>,
        ) -> Result<CoreIrValue, CoreIrError> = scaled_dot;
        let mat = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0]), &[2, 2]);
        assert!(sd_fn(&mat.to_core().unwrap(), &mat.to_core().unwrap(), None, None, None, None).is_err());
    }
}
