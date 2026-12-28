//! Reduction helpers from jax/_src/numpy/reductions.py.

use super::lax_numpy::{
    astype, canonicalize_axis, ndarray_host, host_shape, is_dynamic_tracer, ravel, reshape,
    shape_error, value_dtype,
};
use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::{self, DType};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayValueError};
use crate::_src::ndarray_host::{num_to_f64, row_major_strides, storage_to_nums};
use crate::_src::lax::lax;

type HostReduceFn = fn(&NdArrayValue, Option<&[isize]>, bool) -> Result<NdArrayValue, NdArrayValueError>;

fn canonical_dtype(dtype: DType) -> DType {
    dtypes::canonicalize_dtype(&dtype_config(), dtype)
}

fn format_py_axes(axes: &[isize]) -> String {
    if axes.len() == 1 {
        format!("({},)", axes[0])
    } else {
        let joined: Vec<String> = axes.iter().map(|a| a.to_string()).collect();
        format!("({})", joined.join(", "))
    }
}

fn validate_reduction_axes(
    shape: &[usize],
    axis: Option<&[isize]>,
) -> Result<(), CoreIrError> {
    let Some(axes) = axis else {
        return Ok(());
    };
    let mut seen = vec![false; shape.len()];
    for &ax in axes {
        let canonical = canonicalize_axis(ax, shape.len())?;
        if seen[canonical] {
            return Err(shape_error(format!(
                "duplicate value in 'axis': {}",
                format_py_axes(axes)
            )));
        }
        seen[canonical] = true;
    }
    Ok(())
}

fn canonical_reduction_axes(
    shape: &[usize],
    axis: Option<&[isize]>,
) -> Result<Vec<usize>, CoreIrError> {
    validate_reduction_axes(shape, axis)?;
    match axis {
        None => Ok((0..shape.len()).collect()),
        Some(axes) => {
            let mut out = Vec::with_capacity(axes.len());
            for &ax in axes {
                out.push(canonicalize_axis(ax, shape.len())?);
            }
            out.sort_unstable();
            Ok(out)
        }
    }
}

fn trace_reduce(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    op: fn(&CoreIrValue, &[usize]) -> Result<CoreIrValue, CoreIrError>,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let axes = canonical_reduction_axes(&shape, axis)?;
    if axes.is_empty() {
        return Ok(std::sync::Arc::clone(x));
    }
    let reduced = op(x, &axes)?;
    if keepdims {
        let keep_shape: Vec<isize> = shape
            .iter()
            .enumerate()
            .map(|(dim, &size)| if axes.contains(&dim) { 1 } else { size as isize })
            .collect();
        reshape(&reduced, &keep_shape)
    } else {
        Ok(reduced)
    }
}

fn reduce_with(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    reduce: HostReduceFn,
) -> Result<CoreIrValue, CoreIrError> {
    let input = ndarray_host(x)?;
    validate_reduction_axes(input.shape(), axis)?;
    let array = reduce(&input, axis, keepdims).map_err(|error| shape_error(error.to_string()))?;
    let target = if input.dtype().is_x64() {
        array.dtype()
    } else {
        canonical_dtype(array.dtype())
    };
    let array = if target != array.dtype() {
        array
            .cast(target)
            .map_err(|error| shape_error(error.to_string()))?
    } else {
        array
    };
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn sum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        return trace_reduce(x, axis, keepdims, lax::reduce_sum);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::sum)
}

pub fn prod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        return trace_reduce(x, axis, keepdims, lax::reduce_prod);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::prod)
}

pub fn max(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        return trace_reduce(x, axis, keepdims, lax::reduce_max);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::max)
}

pub fn min(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        return trace_reduce(x, axis, keepdims, lax::reduce_min);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::min)
}

pub fn mean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        let shape = host_shape(x)?;
        let axes = canonical_reduction_axes(&shape, axis)?;
        let count: usize = axes.iter().map(|&d| shape[d]).product();
        let total = trace_reduce(x, axis, keepdims, lax::reduce_sum)?;
        let dt = value_dtype(&total)?;
        let scalar = match dt {
            DType::Float64 => crate::_src::ndarray_host::NdArrayScalar::F64(1.0 / count as f64),
            _ => crate::_src::ndarray_host::NdArrayScalar::F32((1.0 / count as f64) as f32),
        };
        let inv = super::array_creation::full(&[], scalar)?;
        return super::ufuncs::multiply(&total, &inv);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::mean)
}

pub fn any(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        return trace_reduce(x, axis, keepdims, lax::reduce_or);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::any)
}

pub fn all(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        return trace_reduce(x, axis, keepdims, lax::reduce_and);
    }
    reduce_with(x, axis, keepdims, NdArrayValue::all)
}

fn cumulative(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
    op: crate::_src::ndarray_host::CumulativeOp,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{CumulativeOp, NdArrayValue};
    use crate::_src::lax::lax;
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    // Python: an integer/bool operand accumulates in the platform integer (`dtypes.int_`),
    // i.e. int32 with x64 off and int64 with x64 on; a bool input is not accumulated as bool.
    let source_dt = value_dtype(&source)?;
    let dtype = dtype.or_else(|| {
        (source_dt == DType::Bool).then(|| {
            crate::_src::dtypes::default_int_dtype(
                &crate::_src::abstract_arrays::dtype_config(),
            )
        })
    });
    let source = match dtype {
        Some(target) if target != source_dt => astype(&source, target)?,
        _ => source,
    };
    let in_shape = host_shape(&source)?;
    let rank = in_shape.len();
    let axis_index = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let n = in_shape[axis_index];
    let rest: usize = in_shape.iter().product::<usize>() / n.max(1);
    let dtype = value_dtype(&source)?;
    // Move the scanned axis to the front and view the array as `(n, rest)`.
    let mut perm: Vec<usize> = vec![axis_index];
    perm.extend((0..rank).filter(|&dim| dim != axis_index));
    let moved = lax::transpose(&source, &perm)?;
    let flat = super::lax_numpy::reshape(&moved, &[n as isize, rest as isize])?;
    let aval_i = crate::_src::core::ShapedArray::new(
        Vec::new(),
        DType::Int32,
        false,
    );
    let aval_acc = crate::_src::core::ShapedArray::new(
        vec![num_bigint::BigInt::from(rest)],
        dtype,
        false,
    );
    let aval_out = crate::_src::core::ShapedArray::new(
        vec![
            num_bigint::BigInt::from(n),
            num_bigint::BigInt::from(rest),
        ],
        dtype,
        false,
    );
    let aval_flat = crate::_src::core::ShapedArray::new(
        vec![
            num_bigint::BigInt::from(n),
            num_bigint::BigInt::from(rest),
        ],
        dtype,
        false,
    );
    let length = n as i64;
    // `cond`: `i < n`
    let (cond_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let bound: CoreIrValue = std::sync::Arc::new(
                NdArrayValue::from_vec_i32(vec![length as i32])
                    .reshape(&[])
                    .map_err(|error| shape_error(error.to_string()))?,
            );
            Ok(vec![super::lax_numpy::binary(lax::lt_p(), &args[0], &bound)?])
        },
        &[aval_i.clone(), aval_acc.clone(), aval_out.clone(), aval_flat.clone()],
    )?;
    // `body`: acc = acc (+|*) flat[i]; out[i] = acc; return (i + 1, acc, out, flat)
    let (body_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let index = super::lax_numpy::reshape(&args[0], &[1, 1])?;
            let row = lax::gather(
                &args[3],
                &index,
                lax::GatherDimensionNumbers {
                    offset_dims: vec![1],
                    collapsed_slice_dims: vec![0],
                    start_index_map: vec![0],
                    operand_batching_dims: Vec::new(),
                    start_indices_batching_dims: Vec::new(),
                },
                &[1, rest],
                lax::GatherScatterMode::PromiseInBounds,
            )?;
            let row = super::lax_numpy::reshape(&row, &[rest as isize])?;
            let updated = super::lax_numpy::binary(
                match op {
                    CumulativeOp::Sum => lax::add_p(),
                    CumulativeOp::Prod => lax::mul_p(),
                },
                &args[1],
                &row,
            )?;
            let next = lax::scatter(
                &args[2],
                &index,
                &super::lax_numpy::reshape(&updated, &[1, rest as isize])?,
                &lax::ScatterDimensionNumbers {
                    update_window_dims: vec![1],
                    inserted_window_dims: vec![0],
                    scatter_dims_to_operand_dims: vec![0],
                    operand_batching_dims: Vec::new(),
                    scatter_indices_batching_dims: Vec::new(),
                },
                lax::GatherScatterMode::PromiseInBounds,
            )?;
            let one: CoreIrValue = std::sync::Arc::new(
                NdArrayValue::from_vec_i32(vec![1])
                    .reshape(&[])
                    .map_err(|error| shape_error(error.to_string()))?,
            );
            let counter = super::lax_numpy::binary(lax::add_p(), &args[0], &one)?;
            Ok(vec![
                counter,
                updated,
                next,
                CoreIrValue::clone(&args[3]),
            ])
        },
        &[aval_i, aval_acc.clone(), aval_out.clone(), aval_flat],
    )?;
    let initial_counter: CoreIrValue = std::sync::Arc::new(
        NdArrayValue::from_vec_i32(vec![0])
            .reshape(&[])
            .map_err(|error| shape_error(error.to_string()))?,
    );
    // The scan identity: 0 for a sum, 1 for a product.
    let initial_acc = match op {
        CumulativeOp::Sum => super::array_creation::zeros(&[rest], dtype)?,
        CumulativeOp::Prod => super::array_creation::ones(&[rest], dtype)?,
    };
    let initial_out = super::array_creation::zeros(&[n, rest], dtype)?;
    let outs = lax::while_loop(
        &cond_jaxpr,
        &body_jaxpr,
        0,
        0,
        &[initial_counter, initial_acc, initial_out, flat],
    )?;
    let scanned = outs
        .into_iter()
        .nth(2)
        .ok_or_else(|| crate::_src::core::value_error("cumulative scan lost its output"))?;
    let mut scanned_shape: Vec<isize> = perm.iter().map(|&dim| in_shape[dim] as isize).collect();
    scanned_shape[0] = n as isize;
    let reshaped = super::lax_numpy::reshape(&scanned, &scanned_shape)?;
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in perm.iter().enumerate() {
        inverse[dim] = position;
    }
    lax::transpose(&reshaped, &inverse)
}

pub fn cumsum(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::ndarray_host::CumulativeOp::Sum)
}

pub fn cumprod(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::ndarray_host::CumulativeOp::Prod)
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
    let array = ndarray_host(x)?;
    let shape = array.shape().to_vec();
    let (reduced, keep_shape) = reduced_axes(&shape, axis)?;
    let input_strides = row_major_strides(&shape);
    let output_strides = row_major_strides(&keep_shape);
    let out_size: usize = keep_shape.iter().product();
    let mut counts = vec![0.0f64; out_size];
    let mut squared = vec![0.0f64; out_size];
    let nums = storage_to_nums(array.storage());
    if matches!(array.dtype(), DType::Complex64 | DType::Complex128) {
        let mut sums_re = vec![0.0f64; out_size];
        let mut sums_im = vec![0.0f64; out_size];
        for (flat, &value) in nums.iter().enumerate() {
            let (re, im) = match value {
                crate::_src::ndarray_host::Num::C(r, i) => (r, i),
                other => (num_to_f64(other), 0.0),
            };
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
            sums_re[out_flat] += re;
            sums_im[out_flat] += im;
            counts[out_flat] += 1.0;
        }
        let means: Vec<(f64, f64)> = sums_re
            .iter()
            .zip(sums_im.iter())
            .zip(counts.iter())
            .map(|((&sr, &si), &count)| {
                if count == 0.0 {
                    (f64::NAN, f64::NAN)
                } else {
                    (sr / count, si / count)
                }
            })
            .collect();
        for (flat, &value) in nums.iter().enumerate() {
            let (re, im) = match value {
                crate::_src::ndarray_host::Num::C(r, i) => (r, i),
                other => (num_to_f64(other), 0.0),
            };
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
            let (mr, mi) = means[out_flat];
            let dr = re - mr;
            let di = im - mi;
            squared[out_flat] += dr * dr + di * di;
        }
        return Ok((squared, counts, shape, keep_shape, reduced));
    }
    let values: Vec<f64> = nums.into_iter().map(num_to_f64).collect();
    let mut sums = vec![0.0f64; out_size];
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
        variances.push(if count == 0.0 || divisor <= 0.0 {
            f64::NAN
        } else {
            sum / divisor
        });
    }
    let array = ndarray_host(x)?;
    let dtype = match array.dtype() {
        DType::Float32 | DType::Complex64 => DType::Float32,
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let output = if dtype == DType::Float32 {
        NdArrayValue::from_vec_f32(variances.into_iter().map(|value| value as f32).collect())
    } else {
        NdArrayValue::from_vec_f64(variances)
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
    let array = ndarray_host(&variance)?;
    let output = match array.storage() {
        crate::_src::ndarray_host::NdArrayStorage::F32(values) => NdArrayValue::from_vec_f32(
            values
                .iter()
                .map(|&value| root(value as f64) as f32)
                .collect(),
        ),
        crate::_src::ndarray_host::NdArrayStorage::F64(values) => {
            NdArrayValue::from_vec_f64(values.iter().map(|&value| root(value)).collect())
        }
        other => return Err(shape_error(format!("std got unexpected storage {other:?}"))),
    };
    let shape: Vec<isize> = array.shape().iter().map(|&d| d as isize).collect();
    let output = output
        .reshape(&shape)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(output) as CoreIrValue)
}

fn finish_reduction(
    values: NdArrayValue,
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

fn nan_scalar_for(x: &CoreIrValue, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let scalar = if matches!(ndarray_host(x)?.dtype(), DType::Float64 | DType::Complex128) {
        crate::_src::ndarray_host::NdArrayScalar::F64(value)
    } else {
        crate::_src::ndarray_host::NdArrayScalar::F32(value as f32)
    };
    super::array_creation::full(&[], scalar)
}

fn replace_nan(x: &CoreIrValue, replacement: f64) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(
        ndarray_host(x)?.dtype(),
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Ok(x.clone());
    }
    let mask = super::ufuncs::isnan(x)?;
    let fill = nan_scalar_for(x, replacement)?;
    super::lax_numpy::where_(&mask, &fill, x)
}

fn nan_minmax(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    is_max: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = ndarray_host(x)?;
    if !matches!(array.dtype(), DType::Float32 | DType::Float64) {
        return if is_max {
            max(x, axis, keepdims)
        } else {
            min(x, axis, keepdims)
        };
    }
    let shape = array.shape().to_vec();
    let (reduced, keep_shape) = reduced_axes(&shape, axis)?;
    let input_strides = row_major_strides(&shape);
    let output_strides = row_major_strides(&keep_shape);
    let out_size: usize = keep_shape.iter().product();
    let init = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut acc = vec![init; out_size];
    let mut seen_finite_or_inf = vec![false; out_size];
    let values: Vec<f64> = storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect();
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
        if !value.is_nan() {
            seen_finite_or_inf[out_flat] = true;
            acc[out_flat] = if is_max {
                acc[out_flat].max(value)
            } else {
                acc[out_flat].min(value)
            };
        }
    }
    for (slot, &seen) in acc.iter_mut().zip(seen_finite_or_inf.iter()) {
        if !seen {
            *slot = f64::NAN;
        }
    }
    let output = if array.dtype() == DType::Float64 {
        NdArrayValue::from_vec_f64(acc)
    } else {
        NdArrayValue::from_vec_f32(acc.into_iter().map(|v| v as f32).collect())
    };
    finish_reduction(output, &shape, &keep_shape, &reduced, keepdims)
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
    nan_minmax(x, axis, keepdims, false)
}

/// `jnp.nanmax`: maximum of array elements over a given axis ignoring NaNs.
pub fn nanmax(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    nan_minmax(x, axis, keepdims, true)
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
        &nan_scalar_for(x, 0.0)?,
        &nan_scalar_for(x, 1.0)?,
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
    let array = ndarray_host(x)?;
    let shape = array.shape().to_vec();
    let (reduced, keep_shape) = reduced_axes(&shape, axis)?;
    let input_strides = row_major_strides(&shape);
    let output_strides = row_major_strides(&keep_shape);
    let out_size: usize = keep_shape.iter().product();
    let mut counts = vec![0.0f64; out_size];
    let mut squared = vec![0.0f64; out_size];
    let nums = storage_to_nums(array.storage());
    let out_index = |flat: usize| -> usize {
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
    };
    if matches!(array.dtype(), DType::Complex64 | DType::Complex128) {
        let mut sums_re = vec![0.0f64; out_size];
        let mut sums_im = vec![0.0f64; out_size];
        for (flat, &value) in nums.iter().enumerate() {
            let (re, im) = match value {
                crate::_src::ndarray_host::Num::C(r, i) => (r, i),
                other => (num_to_f64(other), 0.0),
            };
            if re.is_nan() || im.is_nan() {
                continue;
            }
            let slot = out_index(flat);
            sums_re[slot] += re;
            sums_im[slot] += im;
            counts[slot] += 1.0;
        }
        for (flat, &value) in nums.iter().enumerate() {
            let (re, im) = match value {
                crate::_src::ndarray_host::Num::C(r, i) => (r, i),
                other => (num_to_f64(other), 0.0),
            };
            if re.is_nan() || im.is_nan() {
                continue;
            }
            let slot = out_index(flat);
            let dr = re - sums_re[slot] / counts[slot];
            let di = im - sums_im[slot] / counts[slot];
            squared[slot] += dr * dr + di * di;
        }
    } else {
        let mut sums = vec![0.0f64; out_size];
        for (flat, &value) in nums.iter().enumerate() {
            let v = num_to_f64(value);
            if v.is_nan() {
                continue;
            }
            let slot = out_index(flat);
            sums[slot] += v;
            counts[slot] += 1.0;
        }
        for (flat, &value) in nums.iter().enumerate() {
            let v = num_to_f64(value);
            if v.is_nan() {
                continue;
            }
            let slot = out_index(flat);
            let d = v - sums[slot] / counts[slot];
            squared[slot] += d * d;
        }
    }
    let variances: Vec<f64> = squared
        .iter()
        .zip(counts.iter())
        .map(|(&sum, &count)| {
            let divisor = count - ddof;
            if count == 0.0 || divisor <= 0.0 {
                f64::NAN
            } else {
                sum / divisor
            }
        })
        .collect();
    let dtype = match array.dtype() {
        DType::Float32 | DType::Complex64 => DType::Float32,
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let output = if dtype == DType::Float32 {
        NdArrayValue::from_vec_f32(variances.into_iter().map(|v| v as f32).collect())
    } else {
        NdArrayValue::from_vec_f64(variances)
    };
    finish_reduction(output, &shape, &keep_shape, &reduced, keepdims)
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
    let arr = ndarray_host(x)?;
    let mut vals: Vec<f64> = crate::_src::ndarray_host::storage_to_nums(arr.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_f64)
        .collect();
    if skip_nan {
        vals.retain(|v| !v.is_nan());
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    Ok(vals)
}

/// `jnp.quantile`: compute the `q`-th quantile of the flattened data (linear interpolation).
/// Matches JAX's gather-index clamping for out-of-range `q` and returns NaN for `q = NaN`.
pub fn quantile(x: &CoreIrValue, q: f64, skip_nan: bool) -> Result<CoreIrValue, CoreIrError> {
    let in_dtype = ndarray_host(x)?.dtype();
    if matches!(in_dtype, DType::Complex64 | DType::Complex128) {
        return Err(shape_error(
            "quantile does not support complex input, as the operation is poorly defined.",
        ));
    }
    let out_dtype = match in_dtype {
        DType::Float64 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let make_scalar = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let storage = if out_dtype == DType::Float64 {
            crate::_src::ndarray_host::NdArrayStorage::F64(vec![v])
        } else {
            crate::_src::ndarray_host::NdArrayStorage::F32(vec![v as f32])
        };
        let arr = NdArrayValue::from_storage(vec![], storage).map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    };
    if q.is_nan() {
        return make_scalar(f64::NAN);
    }
    let vals = sorted_values_f64(x, skip_nan)?;
    if vals.is_empty() {
        return make_scalar(f64::NAN);
    }
    if !skip_nan && vals.iter().any(|v| v.is_nan()) {
        return make_scalar(f64::NAN);
    }
    let max_idx = (vals.len() - 1) as f64;
    let idx = (q * max_idx).clamp(0.0, max_idx);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    let result = if lo == hi {
        vals[lo]
    } else {
        (1.0 - frac) * vals[lo] + frac * vals[hi]
    };
    make_scalar(result)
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
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let nz = super::ufuncs::not_equal(a, &zero)?;
    sum(&nz, axis, keepdims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::ndarray_host::NdArrayStorage;
    use num_complex::Complex32;

    #[test]
    fn nanminmax_complex_var_and_quantile_semantics() {
        let nans = std::sync::Arc::new(NdArrayValue::from_vec_f32(vec![f32::NAN, f32::NAN])) as CoreIrValue;
        let lo_out = nanmin(&nans, None, false).unwrap();
        let lo_h = ndarray_host(&lo_out).unwrap();
        let NdArrayStorage::F32(lo) = lo_h.storage() else { panic!() };
        let hi_out = nanmax(&nans, None, false).unwrap();
        let hi_h = ndarray_host(&hi_out).unwrap();
        let NdArrayStorage::F32(hi) = hi_h.storage() else { panic!() };
        assert!(lo[0].is_nan());
        assert!(hi[0].is_nan());

        let c = std::sync::Arc::new(
            NdArrayValue::from_storage(
                vec![2],
                NdArrayStorage::C64(vec![Complex32::new(1.0, 0.0), Complex32::new(1.0, 2.0)]),
            )
            .unwrap(),
        ) as CoreIrValue;
        let v_out = var(&c, None, 0.0, false).unwrap();
        let v_h = ndarray_host(&v_out).unwrap();
        let NdArrayStorage::F32(v) = v_h.storage() else { panic!() };
        assert!((v[0] - 1.0).abs() < 1e-6);

        let one = std::sync::Arc::new(NdArrayValue::from_vec_f64(vec![1.0])) as CoreIrValue;
        let vn_out = var(&one, None, 2.0, false).unwrap();
        let vn_h = ndarray_host(&vn_out).unwrap();
        let NdArrayStorage::F64(vn) = vn_h.storage() else { panic!() };
        assert!(vn[0].is_nan());

        let q_empty = quantile(
            &(std::sync::Arc::new(NdArrayValue::from_vec_f64(vec![])) as CoreIrValue),
            0.5,
            false,
        )
        .unwrap();
        let qh = ndarray_host(&q_empty).unwrap();
        assert_eq!(qh.shape(), &[] as &[usize]);
        assert_eq!(qh.dtype(), DType::Float64);
    }
}
