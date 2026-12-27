//! Port of `jax/_src/scipy/stats/_core.py` (`mode`, `rankdata`, `sem`).

use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    num_to_f64, nums_to_storage, storage_to_nums, HostArray, Num,
};
use crate::_src::scipy::stats::promote_args_inexact;


fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn shape_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn check_nan_policy(name: &str, nan_policy: &str) -> Result<(), CoreIrError> {
    if !matches!(nan_policy, "propagate" | "omit" | "raise") {
        return Err(value_error(format!(
            "Illegal nan_policy value '{nan_policy}'; expected one of \
             {{'propagate', 'omit', 'raise'}}"
        )));
    }
    if nan_policy == "omit" {
        return Err(not_implemented(format!(
            "Logic for `nan_policy` of {nan_policy} is not implemented"
        )));
    }
    if nan_policy == "raise" {
        return Err(not_implemented(format!(
            "In order to best JIT compile `{name}`, we cannot know whether `x` contains nans. \
             Please check if nans exist in `x` outside of the `{name}` function."
        )));
    }
    Ok(())
}

fn canonical_axis(raw_axis: isize, rank: usize) -> Result<usize, CoreIrError> {
    let axis = if raw_axis < 0 {
        rank as isize + raw_axis
    } else {
        raw_axis
    };
    if axis < 0 || axis >= rank as isize {
        return Err(value_error(format!(
            "axis {raw_axis} is out of bounds for array of dimension {rank}"
        )));
    }
    Ok(axis as usize)
}

super::wrap_stats_ops! {
    /// `_core.invert_permutation`.
    invert_permutation => invert_permutation_core(indices: A),
    /// `jax.scipy.stats.rankdata`.
    rankdata => rankdata_core(a: A; method: &str, axis: Option<isize>),
    /// `jax.scipy.stats.sem`.
    sem => sem_core(a: A; axis: Option<isize>, ddof: f64, nan_policy: &str, keepdims: bool),
}

fn invert_permutation_core(indices: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::numpy::indexing::invert_permutation(indices)
}

type LaneView = (HostArray, usize, usize, Vec<usize>, Vec<usize>);

fn lane_view(array: &HostArray, axis: usize) -> Result<LaneView, CoreIrError> {
    let shape = array.shape().to_vec();
    let rank = shape.len();
    let size = shape[axis];
    let rest: usize = shape
        .iter()
        .enumerate()
        .filter(|&(dim, _)| dim != axis)
        .map(|(_, &dim)| dim)
        .product();
    let mut order: Vec<usize> = vec![axis];
    order.extend((0..rank).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }
    let front = array
        .transpose(Some(&order))
        .and_then(|transposed| transposed.reshape(&[size as isize, rest as isize]))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok((front, size, rest, order, inverse))
}


fn restore_lanes(
    values: HostArray,
    axis: usize,
    shape: &[usize],
    inverse: &[usize],
    new_length: usize,
) -> Result<CoreIrValue, CoreIrError> {
    // The lane buffer is axis-first; reshape to that layout, then undo the
    // transpose to the original axis order.
    let mut axis_first = vec![new_length];
    axis_first.extend(
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != axis)
            .map(|(_, &dim)| dim),
    );
    let values = values
        .reshape(
            &axis_first
                .iter()
                .map(|&dim| dim as isize)
                .collect::<Vec<_>>(),
        )
        .map_err(|error| shape_error(error.to_string()))?
        .transpose(Some(inverse))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(Arc::new(values) as CoreIrValue)
}

fn lane_values(front: &HostArray, column: usize, size: usize) -> Result<Vec<f64>, CoreIrError> {
    let slice = front
        .take(&[column as i64], 1)
        .and_then(|selected| selected.reshape(&[size as isize]))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(storage_to_nums(slice.storage())
        .into_iter()
        .map(num_to_f64)
        .collect())
}

fn rankdata_core(
    a: &CoreIrValue,
    method: &str,
    axis: Option<isize>,
) -> Result<CoreIrValue, CoreIrError> {
    // Port of `jax/_src/scipy/stats/_core.py::rankdata` over primitives. The lane algorithm is
    // evaluated for every lane at once as a `(lanes, n)` array, so no host arrays and no vmap
    // are involved.
    if !matches!(method, "average" | "min" | "max" | "dense" | "ordinal") {
        return Err(value_error(format!("unknown method '{method}'")));
    }
    let out_dtype = crate::_src::dtypes::default_float_dtype(
        &crate::_src::abstract_arrays::dtype_config(),
    );
    let shape = crate::_src::lax::eval::host_shape(a)?;
    let rank = shape.len();
    let axis = match axis {
        Some(raw_axis) => canonical_axis(raw_axis, rank)?,
        None => {
            let flat = crate::_src::numpy::lax_numpy::ravel(a)?;
            let lanes = crate::_src::numpy::lax_numpy::reshape(&flat, &[1, shape.iter().product::<usize>() as isize])?;
            let ranked = rankdata_lanes(&lanes, method, out_dtype)?;
            return crate::_src::numpy::lax_numpy::reshape(&ranked, &[shape.iter().product::<usize>() as isize]);
        }
    };
    let length = shape[axis];
    let batch: usize = shape
        .iter()
        .enumerate()
        .filter(|(dim, _)| *dim != axis)
        .map(|(_, &size)| size)
        .product::<usize>()
        .max(1);
    let mut perm: Vec<usize> = (0..rank).filter(|&dim| dim != axis).collect();
    perm.push(axis);
    let moved = crate::_src::lax::lax::transpose(a, &perm)?;
    let lanes = crate::_src::numpy::lax_numpy::reshape(
        &moved,
        &[batch as isize, length as isize],
    )?;
    let ranked = rankdata_lanes(&lanes, method, out_dtype)?;
    let moved_shape: Vec<isize> = perm.iter().map(|&dim| shape[dim] as isize).collect();
    let restored = crate::_src::numpy::lax_numpy::reshape(&ranked, &moved_shape)?;
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in perm.iter().enumerate() {
        inverse[dim] = position;
    }
    crate::_src::lax::lax::transpose(&restored, &inverse)
}

/// Rank every lane of a `(lanes, n)` array along the last axis.
fn rankdata_lanes(
    lanes: &CoreIrValue,
    method: &str,
    out_dtype: crate::_src::dtypes::DType,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let shape = crate::_src::lax::eval::host_shape(lanes)?;
    if shape.len() != 2 {
        return Err(value_error("rankdata lanes must be 2-D"));
    }
    let (batch, length) = (shape[0], shape[1]);
    let int_dtype = crate::_src::dtypes::default_int_dtype(
        &crate::_src::abstract_arrays::dtype_config(),
    );
    let positions = lax::iota(int_dtype, &[length], 0)?;
    let row_positions = jnp::broadcast_to(
        &jnp::reshape(&positions, &[1, length as isize])?,
        &[batch, length],
    )?;
    let (sorted, sorter) = lax::sort_key_val(lanes, &row_positions, -1, true)?;

    // `invert_permutation(sorter)` for every row: `inv[b, i] = p where sorter[b, p] == i`.
    let sorter_cube = jnp::broadcast_to(
        &jnp::reshape(&sorter, &[batch as isize, length as isize, 1])?,
        &[batch, length, length],
    )?;
    let index_cube = jnp::broadcast_to(
        &jnp::reshape(&positions, &[1, 1, length as isize])?,
        &[batch, length, length],
    )?;
    let matches = jnp::binary(lax::eq_p(), &sorter_cube, &index_cube)?;
    let weighted = jnp::binary(
        lax::mul_p(),
        &jnp::astype(&matches, int_dtype)?,
        &jnp::broadcast_to(
            &jnp::reshape(&positions, &[1, length as isize, 1])?,
            &[batch, length, length],
        )?,
    )?;
    let inverse = crate::_src::numpy::reductions::sum(&weighted, Some(&[1]), false)?;
    let one_int = lane_scalar(1.0, int_dtype)?;
    let ordinal = jnp::astype(
        &crate::_src::numpy::ufuncs::add(&inverse, &one_int)?,
        out_dtype,
    )?;
    if method == "ordinal" {
        return Ok(ordinal);
    }
    // `observed`: a new group starts at the first element and wherever `sorted[i] != sorted[i-1]`.
    let head = lax::slice(&sorted, &[0, 1], &[batch, length], None)?;
    let tail = lax::slice(&sorted, &[0, 0], &[batch, length - 1], None)?;
    let differs = jnp::binary(lax::ne_p(), &head, &tail)?;
    let truth = jnp::broadcast_to(
        &(std::sync::Arc::new(
            HostArray::from_vec_bool(vec![true])
                .reshape(&[1, 1])
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue),
        &[batch, 1],
    )?;
    let observed = lax::concatenate(&[truth, differs], 1)?;
    let group = crate::_src::numpy::reductions::cumsum(&observed, Some(1), None)?;
    let group_dtype = crate::_src::numpy::lax_numpy::value_dtype(&group)?;
    // `dense[b, i] = group[b, inverse[b, i]]` as a one-hot contraction over the lane.
    let inverse_cube = jnp::broadcast_to(
        &jnp::reshape(&inverse, &[batch as isize, length as isize, 1])?,
        &[batch, length, length],
    )?;
    let group_cube = jnp::broadcast_to(
        &jnp::reshape(&group, &[batch as isize, 1, length as isize])?,
        &[batch, length, length],
    )?;
    let dense_matches = jnp::binary(lax::eq_p(), &inverse_cube, &index_cube)?;
    let dense_weighted = jnp::binary(
        lax::mul_p(),
        &jnp::astype(&dense_matches, group_dtype)?,
        &group_cube,
    )?;
    let dense = crate::_src::numpy::reductions::sum(&dense_weighted, Some(&[2]), false)?;
    if method == "dense" {
        return jnp::astype(&dense, out_dtype);
    }
    // `count[group]`: the 0-based position where each group starts (`start`) and where the next
    // group starts (`end`, padded with `n` when the group is the last one). Each group is a
    // contiguous run in the sorted lane, so the start is the minimum matching position.
    let length_scalar = jnp::broadcast_to(
        &lane_scalar(length as f64, int_dtype)?,
        &[batch, length, length],
    )?;
    let dense_cube = jnp::broadcast_to(
        &jnp::reshape(&dense, &[batch as isize, length as isize, 1])?,
        &[batch, length, length],
    )?;
    let positions_cube = jnp::broadcast_to(
        &jnp::reshape(&positions, &[1, 1, length as isize])?,
        &[batch, length, length],
    )?;
    let start_matches = jnp::binary(lax::eq_p(), &dense_cube, &group_cube)?;
    let start_masked = jnp::where_(&start_matches, &positions_cube, &length_scalar)?;
    let start = crate::_src::numpy::reductions::min(&start_masked, Some(&[2]), false)?;
    let next_group = crate::_src::numpy::ufuncs::add(&dense, &one_int)?;
    let next_cube = jnp::broadcast_to(
        &jnp::reshape(&next_group, &[batch as isize, length as isize, 1])?,
        &[batch, length, length],
    )?;
    let end_matches = jnp::binary(lax::eq_p(), &next_cube, &group_cube)?;
    let end_masked = jnp::where_(&end_matches, &positions_cube, &length_scalar)?;
    let end = crate::_src::numpy::reductions::min(&end_masked, Some(&[2]), false)?;
    let ranked = match method {
        "max" => jnp::astype(&end, out_dtype)?,
        "min" => {
            let start_plus_one = crate::_src::numpy::ufuncs::add(&start, &one_int)?;
            jnp::astype(&start_plus_one, out_dtype)?
        }
        _ => {
            let upper = jnp::astype(&end, out_dtype)?;
            let lower = jnp::astype(&start, out_dtype)?;
            let one_float = lane_scalar(1.0, out_dtype)?;
            let half = lane_scalar(0.5, out_dtype)?;
            crate::_src::numpy::ufuncs::multiply(
                &half,
                &crate::_src::numpy::ufuncs::add(
                    &crate::_src::numpy::ufuncs::add(&upper, &lower)?,
                    &one_float,
                )?,
            )?
        }
    };
    // Python: `lax.cond(jnp.any(jnp.isnan(a)), full(nan), _rankdata, a)` per lane.
    let missing = crate::_src::numpy::ufuncs::isnan(lanes)?;
    let any_missing = crate::_src::numpy::reductions::any(&missing, Some(&[1]), true)?;
    let any_missing = jnp::broadcast_to(&any_missing, &[batch, length])?;
    let nan_fill = jnp::broadcast_to(&lane_scalar(f64::NAN, out_dtype)?, &[batch, length])?;
    jnp::where_(&any_missing, &nan_fill, &ranked)
}

/// Rank-0 constant of `dtype` used by the ranking formulas.
fn lane_scalar(value: f64, dtype: crate::_src::dtypes::DType) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::host_array::HostStorage;
    let storage = match dtype {
        crate::_src::dtypes::DType::Float64 => HostStorage::F64(vec![value]),
        crate::_src::dtypes::DType::Int64 => HostStorage::I64(vec![value as i64]),
        crate::_src::dtypes::DType::Int32 => HostStorage::I32(vec![value as i32]),
        _ => HostStorage::F32(vec![value as f32]),
    };
    let array = HostArray::from_storage(Vec::new(), storage)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

#[doc(hidden)]
/// `ModeResult`.
pub struct ModeResult<T = CoreIrValue> {
    pub mode: T,
    pub count: T,
}

pub trait ModeOperand: crate::numpy::NumpyOperand {
    type ModeOutput;
    fn finish_mode(r: Result<ModeResult<CoreIrValue>, CoreIrError>) -> Self::ModeOutput;
}

macro_rules! impl_core_mode_operand {
    ($($ty:ty),*) => {
        $(
            impl ModeOperand for $ty {
                type ModeOutput = Result<ModeResult<CoreIrValue>, CoreIrError>;
                fn finish_mode(r: Self::ModeOutput) -> Self::ModeOutput {
                    r
                }
            }
        )*
    };
}
impl_core_mode_operand!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);

macro_rules! impl_array_mode_operand {
    ($($ty:ty),*) => {
        $(
            impl ModeOperand for $ty {
                type ModeOutput = ModeResult<crate::Array>;
                fn finish_mode(
                    r: Result<ModeResult<CoreIrValue>, CoreIrError>,
                ) -> Self::ModeOutput {
                    crate::array::or_panic(r.and_then(|m| {
                        Ok(ModeResult {
                            mode: crate::Array::from_core(m.mode)?,
                            count: crate::Array::from_core(m.count)?,
                        })
                    }))
                }
            }
        )*
    };
}
impl_array_mode_operand!(crate::Array, &crate::Array);

/// `jax.scipy.stats.mode`.
pub fn mode<A: ModeOperand + ?Sized>(
    a: &A,
    axis: Option<isize>,
    nan_policy: &str,
    keepdims: bool,
) -> A::ModeOutput {
    A::finish_mode(
        a.core_value()
            .and_then(|v| mode_core(&v, axis, nan_policy, keepdims)),
    )
}

fn mode_core(
    a: &CoreIrValue,
    axis: Option<isize>,
    nan_policy: &str,
    keepdims: bool,
) -> Result<ModeResult, CoreIrError> {
    check_nan_policy("mode", nan_policy)?;
    let input = host(a)?;
    let normalized = if input.shape().is_empty() {
        input
            .reshape(&[1])
            .map_err(|error| shape_error(error.to_string()))?
    } else {
        input.clone()
    };
    let original_shape = normalized.shape().to_vec();
    let axis_none = axis.is_none();
    let (array, axis) = match axis {
        None => (
            normalized
                .reshape(&[-1])
                .map_err(|error| shape_error(error.to_string()))?,
            0,
        ),
        Some(axis) => {
            let axis = canonical_axis(axis, normalized.shape().len())?;
            (normalized, axis)
        }
    };
    let shape = array.shape().to_vec();
    let (front, size, rest, _order, inverse) = lane_view(&array, axis)?;
    let mut modes = Vec::with_capacity(rest);
    let mut counts = Vec::with_capacity(rest);
    for column in 0..rest {
        if size == 0 {
            modes.push(f64::NAN);
            counts.push(0.0);
            continue;
        }
        let values = lane_values(&front, column, size)?;
        let mut sorted = values.clone();
        sorted.sort_by(|left, right| match (left.is_nan(), right.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal),
        });
        let mut best_value = sorted[0];
        let mut best_count = 0usize;
        let mut index = 0usize;
        while index < sorted.len() {
            let mut end = index + 1;
            while end < sorted.len()
                && (sorted[end] == sorted[index]
                    || (sorted[end].is_nan() && sorted[index].is_nan()))
            {
                end += 1;
            }
            if end - index > best_count {
                best_count = end - index;
                best_value = sorted[index];
            }
            index = end;
        }
        modes.push(best_value);
        counts.push(best_count as f64);
    }
    let mode_dtype = if size == 0 {
        DType::Float32
    } else {
        array.dtype()
    };
    let mode_nums: Vec<Num> = modes.iter().copied().map(Num::F).collect();
    let mode_array =
        HostArray::from_storage(vec![1, rest], nums_to_storage(&mode_nums, mode_dtype))
            .map_err(|error| shape_error(error.to_string()))?;
    let mode_values = restore_lanes(mode_array, axis, &shape, &inverse, 1)?;

    let count_array = if size == 0 {
        HostArray::from_vec_f32(counts.iter().map(|&value| value as f32).collect())
    } else if rest == 0 {
        HostArray::from_vec_i32(Vec::new())
    } else {
        HostArray::from_vec_i32(counts.iter().map(|&value| value as i32).collect())
    }
    .reshape(&[1, rest as isize])
    .map_err(|error| shape_error(error.to_string()))?;
    let count_restored = restore_lanes(count_array, axis, &shape, &inverse, 1)?;
    let mode_values = squeeze_axis(mode_values, &shape, axis, keepdims)?;
    let count_values = squeeze_axis(count_restored, &shape, axis, keepdims)?;
    let (mode_values, count_values) = if axis_none && keepdims {
        let target: Vec<isize> = vec![1; original_shape.len()]
            .into_iter()
            .map(|size| size as isize)
            .collect();
        let mode = host(&mode_values)?
            .reshape(&target)
            .map_err(|error| shape_error(error.to_string()))?;
        let count = host(&count_values)?
            .reshape(&target)
            .map_err(|error| shape_error(error.to_string()))?;
        (
            Arc::new(mode) as CoreIrValue,
            Arc::new(count) as CoreIrValue,
        )
    } else {
        (mode_values, count_values)
    };
    Ok(ModeResult {
        mode: mode_values,
        count: count_values,
    })
}

fn sem_core(
    a: &CoreIrValue,
    axis: Option<isize>,
    ddof: f64,
    nan_policy: &str,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    // Port of `jax/_src/scipy/stats/_core.py::sem`: std / sqrt(size) ("propagate") or
    // nanstd / sqrt(non-nan count) ("omit"), all built from reductions.
    if !matches!(nan_policy, "propagate" | "omit") {
        return Err(value_error(format!("{nan_policy} is not supported")));
    }
    let promoted = promote_args_inexact(&[a])?;
    let b = &promoted[0];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(b)?;
    let axes = axis.map(|value| vec![value]);
    let (denominator, deviations) = if nan_policy == "propagate" {
        let shape = crate::_src::lax::eval::host_shape(b)?;
        let size = match axis {
            None => shape.iter().product::<usize>(),
            Some(value) => {
                shape[crate::_src::numpy::lax_numpy::canonicalize_axis(value, shape.len())?]
            }
        };
        let size_scalar = stat_constant(dtype, size as f64)?;
        (
            crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::sqrt_p(), &size_scalar)?,
            crate::_src::numpy::reductions::std(b, axes.as_deref(), ddof, keepdims)?,
        )
    } else {
        let missing = crate::_src::numpy::ufuncs::isnan(b)?;
        let zero = stat_constant(dtype, 0.0)?;
        let one = stat_constant(dtype, 1.0)?;
        let present = crate::_src::lax::lax::select(&missing, &zero, &one)?;
        let count =
            crate::_src::numpy::reductions::sum(&present, axes.as_deref(), keepdims)?;
        (
            crate::_src::numpy::lax_numpy::unary(
                crate::_src::lax::lax::sqrt_p(),
                &count,
            )?,
            crate::_src::numpy::reductions::nanstd(b, axes.as_deref(), ddof, keepdims)?,
        )
    };
    crate::_src::numpy::lax_numpy::binary(crate::_src::lax::lax::div_p(), &deviations, &denominator)
}

/// Scalar constant of `dtype` used by the statistical formulas.
fn stat_constant(dtype: DType, value: f64) -> Result<CoreIrValue, CoreIrError> {
    // Rank-0 so the division keeps Python's scalar result for `axis=None`.
    let scalar = if matches!(dtype, DType::Float64) {
        HostArray::from_vec_f64(vec![value])
    } else {
        HostArray::from_vec_f32(vec![value as f32])
    }
    .reshape(&[])
    .map_err(|error| shape_error(error.to_string()))?;
    Ok(Arc::new(scalar) as CoreIrValue)
}


fn squeeze_axis(
    value: CoreIrValue,
    shape: &[usize],
    axis: usize,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if keepdims {
        return Ok(value);
    }
    let mut keep = shape.to_vec();
    keep[axis] = 1;
    let target: Vec<isize> = shape
        .iter()
        .enumerate()
        .filter(|(dim, _)| *dim != axis)
        .map(|(_, &size)| size as isize)
        .collect();
    let reshaped = host(&value)?
        .reshape(&keep.iter().map(|&dim| dim as isize).collect::<Vec<_>>())
        .and_then(|array| array.reshape(&target))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(Arc::new(reshaped) as CoreIrValue)
}

/// Standardizes a 1-D slice to zero mean and unit variance (`ddof` degrees of freedom).
pub fn zscore(xs: &[f64], ddof: usize) -> Vec<f64> {
    if xs.len() <= ddof {
        return vec![f64::NAN; xs.len()];
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (xs.len() - ddof) as f64;
    let std = var.sqrt();
    if std == 0.0 {
        vec![0.0; xs.len()]
    } else {
        xs.iter().map(|&x| (x - mean) / std).collect()
    }
}

/// Sample skewness (third standardized central moment).
pub fn skew(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let m2 = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    let m3 = xs.iter().map(|&x| (x - mean).powi(3)).sum::<f64>() / n;
    if m2 == 0.0 {
        0.0
    } else {
        m3 / m2.powf(1.5)
    }
}

/// Excess (Fisher) kurtosis (fourth standardized central moment minus 3).
pub fn kurtosis_excess(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let m2 = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    let m4 = xs.iter().map(|&x| (x - mean).powi(4)).sum::<f64>() / n;
    if m2 == 0.0 {
        0.0
    } else {
        m4 / (m2 * m2) - 3.0
    }
}

/// Pearson correlation coefficient between equal-length slices `x` and `y`.
pub fn pearsonr(x: &[f64], y: &[f64]) -> Result<f64, CoreIrError> {
    if x.is_empty() || x.len() != y.len() {
        return Err(value_error("x and y must be non-empty and equal length"));
    }
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom == 0.0 {
        Ok(0.0)
    } else {
        Ok(num / denom)
    }
}

/// Shannon entropy `-sum(p_i * ln(p_i))` of a normalized nonnegative probability vector.
pub fn entropy(pk: &[f64]) -> f64 {
    let total: f64 = pk.iter().sum();
    if total <= 0.0 {
        return f64::NAN;
    }
    -pk.iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| {
            let pn = p / total;
            pn * pn.ln()
        })
        .sum::<f64>()
}

/// Linear-interpolated percentile `q` in `[0, 100]` matching NumPy/JAX R-7 method.
pub fn percentile(xs: &[f64], q: f64) -> Result<f64, CoreIrError> {
    if xs.is_empty() || !(0.0..=100.0).contains(&q) {
        return Err(value_error(
            "percentile requires non-empty input and q in [0, 100]",
        ));
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = (q / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    Ok(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

/// Sample median (50th percentile).
pub fn median(xs: &[f64]) -> Result<f64, CoreIrError> {
    percentile(xs, 50.0)
}

/// Interquartile range (`Q75 - Q25`) using NumPy/JAX R-7 method.
pub fn iqr(xs: &[f64]) -> Result<f64, CoreIrError> {
    Ok(percentile(xs, 75.0)? - percentile(xs, 25.0)?)
}

fn ranks_average(xs: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0; xs.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && xs[idx[j + 1]] == xs[idx[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * (i + j) as f64 + 1.0;
        for k in i..=j {
            ranks[idx[k]] = avg_rank;
        }
        i = j + 1;
    }
    ranks
}

/// Spearman rank correlation coefficient between equal-length slices `x` and `y`.
pub fn spearmanr(x: &[f64], y: &[f64]) -> Result<f64, CoreIrError> {
    if x.is_empty() || x.len() != y.len() {
        return Err(value_error("x and y must be non-empty and equal length"));
    }
    pearsonr(&ranks_average(x), &ranks_average(y))
}
