//! Port of `jax/_src/scipy/stats/_core.py` (`mode`, `rankdata`, `sem`).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    num_to_f64, nums_to_storage, row_major_strides, storage_to_nums, HostArray, HostStorage, Num,
};
use crate::_src::scipy::stats::promote_args_inexact;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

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
    let array = host(indices)?;
    match array.storage() {
        HostStorage::I32(values) => {
            let mut inverse = vec![0i32; values.len()];
            let mut seen = vec![false; values.len()];
            for (position, &value) in values.iter().enumerate() {
                let index = usize::try_from(value)
                    .ok()
                    .filter(|&index| index < values.len())
                    .ok_or_else(|| value_error("invert_permutation received an invalid index"))?;
                if seen[index] {
                    return Err(value_error("invert_permutation received duplicate indices"));
                }
                seen[index] = true;
                inverse[index] = position as i32;
            }
            Ok(Arc::new(HostArray::from_vec_i32(inverse)) as CoreIrValue)
        }
        other => Err(value_error(format!(
            "invert_permutation expects int32 indices, got {other:?}"
        ))),
    }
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

fn reassemble(
    lanes: &[Vec<f64>],
    rest: usize,
    size: usize,
    dtype: DType,
) -> Result<HostArray, CoreIrError> {
    // `lanes` holds one output vector per column.
    let mut columns = Vec::with_capacity(rest);
    for lane in lanes.iter().take(rest) {
        let column = if dtype == DType::Float32 {
            HostArray::from_vec_f32(lane.iter().map(|&value| value as f32).collect())
        } else {
            HostArray::from_vec_f64(lane.to_vec())
        }
        .reshape(&[size as isize, 1])
        .map_err(|error| shape_error(error.to_string()))?;
        columns.push(column);
    }
    if columns.is_empty() {
        return HostArray::zeros(vec![size, 0], dtype)
            .map_err(|error| shape_error(error.to_string()));
    }
    HostArray::concatenate(&columns, 1).map_err(|error| shape_error(error.to_string()))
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
    if !matches!(method, "average" | "min" | "max" | "dense" | "ordinal") {
        return Err(value_error(format!("unknown method '{method}'")));
    }
    let input = host(a)?;
    if let Some(axis_val) = axis {
        let _ = canonical_axis(axis_val, input.shape().len())?;
    }
    let array = if input.shape().is_empty() {
        input
            .reshape(&[1])
            .map_err(|error| shape_error(error.to_string()))?
    } else {
        input.clone()
    };
    let rank_lane = |values: &[f64]| -> Vec<f64> {
        let length = values.len();
        if values.iter().any(|value| value.is_nan()) {
            return vec![f64::NAN; length];
        }
        let mut order: Vec<usize> = (0..length).collect();
        order.sort_by(|&left, &right| {
            values[left]
                .partial_cmp(&values[right])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut inverse = vec![0usize; length];
        for (position, &source) in order.iter().enumerate() {
            inverse[source] = position;
        }
        if method == "ordinal" {
            return inverse
                .iter()
                .map(|&position| (position + 1) as f64)
                .collect();
        }
        let mut observed = vec![false; length];
        let mut cumulative = vec![0usize; length];
        let mut running = 0usize;
        for position in 0..length {
            let differs = position == 0 || values[order[position]] != values[order[position - 1]];
            observed[position] = differs;
            if differs {
                running += 1;
            }
            cumulative[position] = running;
        }
        let dense: Vec<usize> = inverse
            .iter()
            .map(|&position| cumulative[position])
            .collect();
        if method == "dense" {
            return dense.iter().map(|&value| value as f64).collect();
        }
        let mut counts = vec![length as f64; length + 1];
        let mut next = 0usize;
        for (position, &is_new) in observed.iter().enumerate() {
            if is_new {
                counts[next] = position as f64;
                next += 1;
            }
        }
        match method {
            "max" => dense
                .iter()
                .map(|&value| counts[value.min(length)])
                .collect(),
            "min" => dense
                .iter()
                .map(|&value| counts[value.saturating_sub(1)] + 1.0)
                .collect(),
            _ => dense
                .iter()
                .map(|&value| {
                    0.5 * (counts[value.min(length)] + counts[value.saturating_sub(1)] + 1.0)
                })
                .collect(),
        }
    };

    match axis {
        None => {
            let flattened = array
                .reshape(&[-1])
                .map_err(|error| shape_error(error.to_string()))?;
            let values: Vec<f64> = storage_to_nums(flattened.storage())
                .into_iter()
                .map(num_to_f64)
                .collect();
            let ranks = rank_lane(&values);
            Ok(Arc::new(HostArray::from_vec_f32(
                ranks.into_iter().map(|value| value as f32).collect(),
            )) as CoreIrValue)
        }
        Some(axis) => {
            let rank = array.shape().len();
            let axis = canonical_axis(axis, rank)?;
            let (front, size, rest, _order, inverse) = lane_view(&array, axis)?;
            let mut lanes = Vec::with_capacity(rest);
            for column in 0..rest {
                let values = lane_values(&front, column, size)?;
                lanes.push(rank_lane(&values));
            }
            let joined = reassemble(&lanes, rest, size, DType::Float32)?;
            restore_lanes(joined, axis, array.shape(), &inverse, size)
        }
    }
}

/// `ModeResult`.
pub struct ModeResult<T = CoreIrValue> {
    pub mode: T,
    pub count: T,
}

#[doc(hidden)]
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
    if !matches!(nan_policy, "propagate" | "omit") {
        return Err(value_error(format!("{nan_policy} is not supported")));
    }
    let promoted = promote_args_inexact(&[a])?;
    let array = host(&promoted[0])?;
    let shape = array.shape().to_vec();
    let rank = shape.len();
    let reduced: Vec<bool> = match axis {
        None => vec![true; rank],
        Some(axis) => {
            let mut flags = vec![false; rank];
            let index = canonical_axis(axis, rank)?;
            flags[index] = true;
            flags
        }
    };
    let keep_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .map(|(dim, &size)| if reduced[dim] { 1 } else { size })
        .collect();
    let input_strides = row_major_strides(&shape);
    let output_strides = row_major_strides(&keep_shape);
    let out_size: usize = keep_shape.iter().product();
    let values: Vec<f64> = storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect();
    let mut sums = vec![0.0f64; out_size];
    let mut counts = vec![0.0f64; out_size];
    for (flat, &value) in values.iter().enumerate() {
        let out_flat = output_index(flat, &shape, &input_strides, &output_strides, &reduced);
        let include = nan_policy == "propagate" || !value.is_nan();
        if include {
            sums[out_flat] += value;
            counts[out_flat] += 1.0;
        }
    }
    let means: Vec<f64> = sums
        .iter()
        .zip(counts.iter())
        .map(|(&sum, &count)| if count == 0.0 { f64::NAN } else { sum / count })
        .collect();
    let mut squared = vec![0.0f64; out_size];
    for (flat, &value) in values.iter().enumerate() {
        let out_flat = output_index(flat, &shape, &input_strides, &output_strides, &reduced);
        let include = nan_policy == "propagate" || !value.is_nan();
        if include {
            let delta = value - means[out_flat];
            squared[out_flat] += delta * delta;
        }
    }
    let mut results = Vec::with_capacity(out_size);
    for index in 0..out_size {
        let count = counts[index];
        let variance = if count == 0.0 || count - ddof <= 0.0 {
            f64::NAN
        } else {
            squared[index] / (count - ddof)
        };
        results.push(variance.sqrt() / count.sqrt());
    }
    let output = if matches!(array.dtype(), DType::Float32) {
        HostArray::from_vec_f32(results.into_iter().map(|value| value as f32).collect())
    } else {
        HostArray::from_vec_f64(results)
    };
    let reshaped = if keepdims {
        output
            .reshape(
                &keep_shape
                    .iter()
                    .map(|&dim| dim as isize)
                    .collect::<Vec<_>>(),
            )
            .map_err(|error| shape_error(error.to_string()))?
    } else {
        let target: Vec<isize> = shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| !reduced[*dim])
            .map(|(_, &size)| size as isize)
            .collect();
        output
            .reshape(&target)
            .map_err(|error| shape_error(error.to_string()))?
    };
    Ok(Arc::new(reshaped) as CoreIrValue)
}

fn output_index(
    flat: usize,
    shape: &[usize],
    input_strides: &[usize],
    output_strides: &[usize],
    reduced: &[bool],
) -> usize {
    let mut remainder = flat;
    let mut out_flat = 0usize;
    for dim in 0..shape.len() {
        let stride = input_strides[dim];
        let coordinate = remainder.checked_div(stride).unwrap_or(0);
        remainder %= stride.max(1);
        if !reduced[dim] {
            out_flat += coordinate * output_strides[dim];
        }
    }
    out_flat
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
