//! Reduction helpers from jax/_src/numpy/reductions.py.

use super::lax_numpy::{astype, canonicalize_axis, host_array, host_shape, ravel, shape_error};
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostArrayError};
use crate::_src::host_array::{num_to_f64, row_major_strides, storage_to_nums};

type HostReduceFn = fn(&HostArray, Option<&[isize]>, bool) -> Result<HostArray, HostArrayError>;

fn validate_reduction_axes(
    shape: &[usize],
    axis: Option<&[isize]>,
) -> Result<(), CoreIrError> {
    let Some(axes) = axis else {
        return Ok(());
    };
    let mut seen = vec![false; shape.len()];
    for &axis in axes {
        let canonical = canonicalize_axis(axis, shape.len())?;
        if seen[canonical] {
            return Err(shape_error(format!("duplicate axis {axis} in reduction")));
        }
        seen[canonical] = true;
    }
    Ok(())
}

fn reduce_with(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    reduce: HostReduceFn,
) -> Result<CoreIrValue, CoreIrError> {
    let input = host_array(x)?;
    validate_reduction_axes(input.shape(), axis)?;
    let array = reduce(input, axis, keepdims).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn sum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::sum)
}

pub fn prod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::prod)
}

pub fn max(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::max)
}

pub fn min(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::min)
}

pub fn mean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::mean)
}

pub fn any(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::any)
}

pub fn all(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::all)
}

fn cumulative(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
    op: crate::_src::host_array::CumulativeOp,
) -> Result<CoreIrValue, CoreIrError> {
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let rank = host_shape(&source)?.len();
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let array = host_array(&source)?
        .cumulative(op, axis)
        .map_err(|error| shape_error(error.to_string()))?;
    let result: CoreIrValue = std::sync::Arc::new(array);
    match dtype {
        Some(dtype) if dtype != host_array(&result)?.dtype() => astype(&result, dtype),
        _ => Ok(result),
    }
}

pub fn cumsum(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::host_array::CumulativeOp::Sum)
}

pub fn cumprod(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::host_array::CumulativeOp::Prod)
}

fn reduced_axes(
    shape: &[usize],
    axis: Option<&[isize]>,
) -> Result<(Vec<bool>, Vec<usize>), CoreIrError> {
    let rank = shape.len();
    validate_reduction_axes(shape, axis)?;
    let mut reduced = vec![false; rank];
    match axis {
        None => reduced.iter_mut().for_each(|flag| *flag = true),
        Some(axes) => {
            for &axis in axes {
                let index = canonicalize_axis(axis, rank)?;
                reduced[index] = true;
            }
        }
    }
    let keep_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .map(|(dim, &size)| if reduced[dim] { 1 } else { size })
        .collect();
    Ok((reduced, keep_shape))
}

type Moments = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>, Vec<bool>);

fn centered_moments(x: &CoreIrValue, axis: Option<&[isize]>) -> Result<Moments, CoreIrError> {
    let array = host_array(x)?;
    let shape = array.shape().to_vec();
    let (reduced, keep_shape) = reduced_axes(&shape, axis)?;
    let values: Vec<f64> = storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect();
    let input_strides = row_major_strides(&shape);
    let output_strides = row_major_strides(&keep_shape);
    let out_size: usize = keep_shape.iter().product();
    let mut sums = vec![0.0f64; out_size];
    let mut counts = vec![0.0f64; out_size];
    for (flat, &value) in values.iter().enumerate() {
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
        sums[out_flat] += value;
        counts[out_flat] += 1.0;
    }
    let means: Vec<f64> = sums
        .iter()
        .zip(counts.iter())
        .map(|(&sum, &count)| if count == 0.0 { f64::NAN } else { sum / count })
        .collect();
    let mut squared = vec![0.0f64; out_size];
    for (flat, &value) in values.iter().enumerate() {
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
        let delta = value - means[out_flat];
        squared[out_flat] += delta * delta;
    }
    Ok((squared, counts, shape, keep_shape, reduced))
}

/// `jnp.var` for host arrays (`dtype` promotion happens at the caller layer).
pub fn var(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let (squared, counts, shape, keep_shape, reduced) = centered_moments(x, axis)?;
    let mut variances = Vec::with_capacity(squared.len());
    for (&sum, &count) in squared.iter().zip(counts.iter()) {
        let divisor = count - ddof;
        variances.push(if count == 0.0 {
            f64::NAN
        } else {
            sum / divisor
        });
    }
    let array = host_array(x)?;
    let dtype = match array.dtype() {
        DType::Float32 | DType::Complex64 => DType::Float32,
        _ => DType::Float64,
    };
    let output = if dtype == DType::Float32 {
        HostArray::from_vec_f32(variances.into_iter().map(|value| value as f32).collect())
    } else {
        HostArray::from_vec_f64(variances)
    };
    finish_reduction(output, &shape, &keep_shape, &reduced, keepdims)
}

/// `jnp.std`.
pub fn std(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let variance = var(x, axis, ddof, keepdims)?;
    let root = |value: f64| value.sqrt();
    let array = host_array(&variance)?;
    let output = match array.storage() {
        crate::_src::host_array::HostStorage::F32(values) => HostArray::from_vec_f32(
            values
                .iter()
                .map(|&value| root(value as f64) as f32)
                .collect(),
        ),
        crate::_src::host_array::HostStorage::F64(values) => {
            HostArray::from_vec_f64(values.iter().map(|&value| root(value)).collect())
        }
        other => return Err(shape_error(format!("std got unexpected storage {other:?}"))),
    };
    Ok(std::sync::Arc::new(output) as CoreIrValue)
}

fn finish_reduction(
    values: HostArray,
    shape: &[usize],
    keep_shape: &[usize],
    reduced: &[bool],
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let target: Vec<isize> = if keepdims {
        keep_shape.iter().map(|&dim| dim as isize).collect()
    } else {
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| !reduced[*dim])
            .map(|(_, &size)| size as isize)
            .collect()
    };
    let values = values
        .reshape(&target)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(values) as CoreIrValue)
}

/// `jnp.ptp`: range of values (`maximum - minimum`) along an axis.
pub fn ptp(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let hi = max(x, axis, keepdims)?;
    let lo = min(x, axis, keepdims)?;
    super::ufuncs::subtract(&hi, &lo)
}

fn replace_nan(x: &CoreIrValue, replacement: f32) -> Result<CoreIrValue, CoreIrError> {
    let mask = super::ufuncs::isnan(x)?;
    let fill = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(replacement))?;
    super::lax_numpy::where_(&mask, &fill, x)
}

/// `jnp.nansum`: sum of array elements over a given axis treating NaNs as zero.
pub fn nansum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    sum(&replace_nan(x, 0.0)?, axis, keepdims)
}

/// `jnp.nanprod`: product of array elements over a given axis treating NaNs as ones.
pub fn nanprod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    prod(&replace_nan(x, 1.0)?, axis, keepdims)
}

/// `jnp.nanmin`: minimum of array elements over a given axis ignoring NaNs.
pub fn nanmin(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    min(&replace_nan(x, f32::INFINITY)?, axis, keepdims)
}

/// `jnp.nanmax`: maximum of array elements over a given axis ignoring NaNs.
pub fn nanmax(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    max(&replace_nan(x, f32::NEG_INFINITY)?, axis, keepdims)
}

/// `jnp.nanmean`: arithmetic mean along the specified axis ignoring NaNs.
pub fn nanmean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let mask = super::ufuncs::isnan(x)?;
    let valid = super::lax_numpy::where_(
        &mask,
        &super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?,
        &super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(1.0))?,
    )?;
    let total = nansum(x, axis, keepdims)?;
    let count = sum(&valid, axis, keepdims)?;
    super::ufuncs::true_divide(&total, &count)
}

/// `jnp.nanvar`: variance along the specified axis ignoring NaNs.
pub fn nanvar(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let mu = nanmean(x, axis, true)?;
    let diff = super::ufuncs::subtract(x, &mu)?;
    let sq = super::ufuncs::square(&diff)?;
    let sq_sum = nansum(&sq, axis, keepdims)?;
    let mask = super::ufuncs::isnan(x)?;
    let valid = super::lax_numpy::where_(
        &mask,
        &super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?,
        &super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(1.0))?,
    )?;
    let count = sum(&valid, axis, keepdims)?;
    let ddof_s = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(ddof as f32))?;
    let denom = super::ufuncs::subtract(&count, &ddof_s)?;
    super::ufuncs::true_divide(&sq_sum, &denom)
}

/// `jnp.nanstd`: standard deviation along the specified axis ignoring NaNs.
pub fn nanstd(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    ddof: f64,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    super::ufuncs::sqrt(&nanvar(x, axis, ddof, keepdims)?)
}

/// `jnp.nancumsum`: cumulative sum treating NaNs as zero.
pub fn nancumsum(x: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    cumsum(&replace_nan(x, 0.0)?, axis, None)
}

/// `jnp.nancumprod`: cumulative product treating NaNs as ones.
pub fn nancumprod(x: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    cumprod(&replace_nan(x, 1.0)?, axis, None)
}

fn sorted_values_f64(x: &CoreIrValue, skip_nan: bool) -> Result<Vec<f64>, CoreIrError> {
    let arr = host_array(x)?;
    let mut vals: Vec<f64> = crate::_src::host_array::storage_to_nums(arr.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    if skip_nan {
        vals.retain(|v| !v.is_nan());
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    Ok(vals)
}

/// `jnp.quantile`: compute the `q`-th quantile (0.0 <= q <= 1.0) of the flattened data (linear interpolation).
pub fn quantile(x: &CoreIrValue, q: f64, skip_nan: bool) -> Result<CoreIrValue, CoreIrError> {
    if !(0.0..=1.0).contains(&q) {
        return Err(shape_error("Quantiles must be in the range [0, 1]"));
    }
    let vals = sorted_values_f64(x, skip_nan)?;
    if vals.is_empty() {
        return Ok(std::sync::Arc::new(HostArray::from_vec_f32(vec![f32::NAN])) as CoreIrValue);
    }
    if !skip_nan && vals.iter().any(|v| v.is_nan()) {
        return Ok(std::sync::Arc::new(HostArray::from_vec_f32(vec![f32::NAN])) as CoreIrValue);
    }
    let idx = q * (vals.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    let result = vals[lo] + frac * (vals[hi] - vals[lo]);
    let arr = HostArray::from_storage(vec![], crate::_src::host_array::HostStorage::F32(vec![result as f32]))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.percentile`: compute the `q`-th percentile (0.0 <= q <= 100.0) of the flattened data.
pub fn percentile(x: &CoreIrValue, q: f64, skip_nan: bool) -> Result<CoreIrValue, CoreIrError> {
    quantile(x, q / 100.0, skip_nan)
}

/// `jnp.median`: compute the median of the flattened data.
pub fn median(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    quantile(x, 0.5, false)
}

/// `jnp.nanmedian`: compute the median of the flattened data ignoring NaNs.
pub fn nanmedian(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    quantile(x, 0.5, true)
}

/// `jnp.count_nonzero`: count the number of non-zero values in the array.
pub fn count_nonzero(
    a: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    let nz = super::ufuncs::not_equal(a, &zero)?;
    sum(&nz, axis, keepdims)
}
