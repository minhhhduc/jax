//! Indexing helpers from jax/_src/numpy/indexing.py.

use std::sync::Arc;

use super::lax_numpy::{canonicalize_axis, ndarray_host, host_shape, ravel, shape_error};
use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{
    NdArrayValue, NdArrayStorage, Num, num_to_i128, nums_to_storage, row_major_strides, storage_to_nums,
};



pub fn take(
    x: &CoreIrValue,
    indices: &[i64],
    axis: Option<isize>,
) -> Result<CoreIrValue, CoreIrError> {
    // Take along one axis with Python's `mode='fill'` semantics: out-of-bounds indices read a
    // fill value (NaN for inexact dtypes, zero otherwise). Built from transpose + gather + where
    // so it works for traced and device arrays, not just host buffers.
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let in_shape = crate::_src::lax::eval::host_shape(&source)?;
    let rank = in_shape.len();
    let axis_index = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let axis_size = in_shape[axis_index];
    let mut clipped: Vec<i32> = Vec::with_capacity(indices.len());
    let mut in_bounds: Vec<bool> = Vec::with_capacity(indices.len());
    for &raw in indices {
        let mut value = raw;
        if value < 0 {
            value += axis_size as i64;
        }
        if value >= 0 && (value as usize) < axis_size {
            clipped.push(value as i32);
            in_bounds.push(true);
        } else {
            clipped.push(0);
            in_bounds.push(false);
        }
    }
    let mut out_shape = in_shape.clone();
    out_shape[axis_index] = indices.len();
    if indices.is_empty() {
        return super::array_creation::zeros(&out_shape, super::lax_numpy::value_dtype(&source)?);
    }
    let mut perm: Vec<usize> = vec![axis_index];
    perm.extend((0..rank).filter(|&dim| dim != axis_index));
    let moved = crate::_src::lax::lax::transpose(&source, &perm)?;
    let mut slice_sizes = vec![1usize];
    for &dim in perm.iter().skip(1) {
        slice_sizes.push(in_shape[dim]);
    }
    let index = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_vec_i32(clipped)
            .reshape(&[indices.len() as isize, 1])
            .map_err(|error| shape_error(error.to_string()))?,
    ) as CoreIrValue;
    let gathered = crate::_src::lax::lax::gather(
        &moved,
        &index,
        crate::_src::lax::lax::GatherDimensionNumbers {
            offset_dims: (1..rank).collect(),
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
        },
        &slice_sizes,
        crate::_src::lax::lax::GatherScatterMode::Clip,
    )?;
    let mut mask_shape = vec![1usize; rank];
    mask_shape[0] = indices.len();
    let mask = crate::_src::numpy::lax_numpy::reshape(
        &(std::sync::Arc::new(crate::_src::ndarray_host::NdArrayValue::from_vec_bool(in_bounds))
            as CoreIrValue),
        &mask_shape.iter().map(|&dim| dim as isize).collect::<Vec<_>>(),
    )?;
    let dtype = super::lax_numpy::value_dtype(&source)?;
    let fill = take_fill_scalar(dtype)?;
    let filled = super::lax_numpy::where_(&mask, &gathered, &fill)?;
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in perm.iter().enumerate() {
        inverse[dim] = position;
    }
    crate::_src::lax::lax::transpose(&filled, &inverse)
}


/// Python's `take` fill default: NaN for inexact, signed min, unsigned max, True for bool.
fn take_fill_scalar(dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
    use num_complex::{Complex32, Complex64};
    let storage = match dtype {
        DType::Float32 | DType::Float16 | DType::Bfloat16 => NdArrayStorage::F32(vec![f32::NAN]),
        DType::Float64 => NdArrayStorage::F64(vec![f64::NAN]),
        DType::Complex64 => NdArrayStorage::C64(vec![Complex32::new(f32::NAN, f32::NAN)]),
        DType::Complex128 => NdArrayStorage::C128(vec![Complex64::new(f64::NAN, f64::NAN)]),
        DType::Bool => NdArrayStorage::Bool(vec![true]),
        DType::Int8 => NdArrayStorage::I8(vec![i8::MIN]),
        DType::Int16 => NdArrayStorage::I16(vec![i16::MIN]),
        DType::Int32 => NdArrayStorage::I32(vec![i32::MIN]),
        DType::Int64 => NdArrayStorage::I64(vec![i64::MIN]),
        DType::Uint8 => NdArrayStorage::U8(vec![u8::MAX]),
        DType::Uint16 => NdArrayStorage::U16(vec![u16::MAX]),
        DType::Uint32 => NdArrayStorage::U32(vec![u32::MAX]),
        DType::Uint64 => NdArrayStorage::U64(vec![u64::MAX]),
        other => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("jnp.take fill is not implemented for {other}"),
            )))
        }
    };
    let array = NdArrayValue::from_storage(Vec::new(), storage)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}


/// `invert_permutation` (Python's `jnp.empty_like(i).at[i].set(jnp.arange(i.size, i.dtype))`).
/// Duplicate or out-of-range entries are scattered as-is (clip / last write wins).
pub fn invert_permutation(indices: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::lax::eval::host_shape(indices)?;
    let size = shape.iter().product::<usize>();
    let dtype = super::lax_numpy::value_dtype(indices)?;
    let zeros = super::lax_numpy::binary(
        crate::_src::lax::lax::sub_p(),
        &crate::_src::lax::lax::iota(dtype, &[size], 0)?,
        &crate::_src::lax::lax::iota(dtype, &[size], 0)?,
    )?;
    let updates = crate::_src::lax::lax::iota(dtype, &[size], 0)?;
    let scatter_indices = super::lax_numpy::reshape(indices, &[size as isize, 1])?;
    crate::_src::lax::lax::scatter(
        &zeros,
        &scatter_indices,
        &updates,
        &crate::_src::lax::lax::ScatterDimensionNumbers {
            update_window_dims: Vec::new(),
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            operand_batching_dims: Vec::new(),
            scatter_indices_batching_dims: Vec::new(),
        },
        crate::_src::lax::lax::GatherScatterMode::Clip,
    )
}

/// `jnp.take_along_axis`.
///
/// `mode` is `"fill"` (default; out-of-bounds reads produce the fill value,
/// NaN for inexact dtypes and zero otherwise), `"clip"`, or `"one_hot"`. Negative
/// indices wrap when `wrap_negative` is set, matching the source.
pub fn take_along_axis(
    arr: &CoreIrValue,
    indices: &CoreIrValue,
    axis: Option<isize>,
    wrap_negative: bool,
    mode: &str,
    fill_value: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(mode, "fill" | "clip" | "one_hot") {
        return Err(value_error(format!(
            "take_along_axis mode must be 'fill' or 'clip', got {mode:?}"
        )));
    }
    let indices_host = ndarray_host(indices)?;
    if !matches!(
        indices_host.dtype(),
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "take_along_axis indices must be of integer type, got {}",
                indices_host.dtype()
            ),
        )));
    }
    let (array, axis) = match axis {
        None => {
            if indices_host.shape().len() != 1 {
                return Err(value_error(format!(
                    "take_along_axis indices must be 1D if axis=None, got shape {:?}",
                    indices_host.shape()
                )));
            }
            (ravel(arr)?, 0usize)
        }
        Some(axis) => {
            let rank = host_shape(arr)?.len();
            (arr.clone(), canonicalize_axis(axis, rank)?)
        }
    };
    let array_host = ndarray_host(&array)?.clone();
    let arr_shape = array_host.shape().to_vec();
    let idx_shape = indices_host.shape().to_vec();
    if arr_shape.len() != idx_shape.len() {
        return Err(value_error(format!(
            "indices and arr must have the same number of dimensions; {} vs. {}",
            idx_shape.len(),
            arr_shape.len()
        )));
    }
    let mut arr_broadcast = arr_shape.clone();
    arr_broadcast[axis] = 1;
    let out_shape = crate::_src::ndarray_host::broadcast_shapes(&arr_broadcast, &idx_shape)
        .map_err(|error| value_error(error.to_string()))?;
    let axis_size = arr_shape[axis];
    if axis_size == 0 {
        let out_size: usize = out_shape.iter().product();
        let fill = match fill_value {
            Some(value) => storage_to_nums(ndarray_host(value)?.storage())
                .first()
                .copied()
                .unwrap_or(fill_default(array_host.dtype())),
            None => match mode {
                "clip" => Num::I(0),
                _ => fill_default(array_host.dtype()),
            },
        };
        let storage = match mode {
            "clip" => NdArrayValue::zeros(out_shape, array_host.dtype())
                .map_err(|error| shape_error(error.to_string()))?,
            _ => NdArrayValue::from_storage(
                out_shape,
                nums_to_storage(&vec![fill; out_size], array_host.dtype()),
            )
            .map_err(|error| shape_error(error.to_string()))?,
        };
        return Ok(std::sync::Arc::new(storage) as CoreIrValue);
    }
    let fill = match fill_value {
        Some(value) => storage_to_nums(ndarray_host(value)?.storage())
            .first()
            .copied()
            .unwrap_or(fill_default(array_host.dtype())),
        None => fill_default(array_host.dtype()),
    };
    let arr_values = storage_to_nums(array_host.storage());
    let idx_values: Vec<i128> = storage_to_nums(indices_host.storage())
        .into_iter()
        .map(num_to_i128)
        .collect();
    let arr_strides = row_major_strides(&arr_shape);
    let idx_strides = row_major_strides(&idx_shape);
    let out_strides = row_major_strides(&out_shape);
    let out_size: usize = out_shape.iter().product();
    let mut output = Vec::with_capacity(out_size);
    for out_flat in 0..out_size {
        let mut remainder = out_flat;
        let mut coords = vec![0usize; out_shape.len()];
        for dim in 0..out_shape.len() {
            coords[dim] = remainder.checked_div(out_strides[dim]).unwrap_or(0);
            remainder %= out_strides[dim].max(1);
        }
        let mut idx_flat = 0usize;
        for dim in 0..idx_shape.len() {
            let coordinate = if idx_shape[dim] == 1 { 0 } else { coords[dim] };
            idx_flat += coordinate * idx_strides[dim];
        }
        let mut index = idx_values[idx_flat];
        // `_normalize_index` only shifts negative indices by one period.
        if wrap_negative && index < 0 {
            index += axis_size as i128;
        }
        let in_bounds = index >= 0 && index < axis_size as i128;
        let index = if !in_bounds {
            match mode {
                "clip" => index.clamp(0, axis_size as i128 - 1),
                _ => {
                    output.push(fill);
                    continue;
                }
            }
        } else {
            index
        };
        let mut arr_flat = 0usize;
        for dim in 0..arr_shape.len() {
            let coordinate = if dim == axis {
                index as usize
            } else if arr_shape[dim] == 1 {
                0
            } else {
                coords[dim]
            };
            arr_flat += coordinate * arr_strides[dim];
        }
        output.push(arr_values[arr_flat]);
    }
    NdArrayValue::from_storage(out_shape, nums_to_storage(&output, array_host.dtype()))
        .map(|array| std::sync::Arc::new(array) as CoreIrValue)
        .map_err(|error| shape_error(error.to_string()))
}

fn fill_default(dtype: DType) -> Num {
    match dtype {
        DType::Float32 | DType::Float64 => Num::F(f64::NAN),
        DType::Complex64 | DType::Complex128 => Num::C(f64::NAN, f64::NAN),
        DType::Bool => Num::I(0),
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => Num::U(0),
        _ => Num::I(0),
    }
}

/// `jnp.nonzero`: indices of non-zero elements, one index array per axis.
///
/// `size`/`fill_value` pad the result exactly like the source: when `size` is
/// given every axis result has length `size`, with `fill_value` (default 0)
/// in the unused slots.
pub fn nonzero(
    a: &CoreIrValue,
    size: Option<usize>,
    fill_value: Option<i64>,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    // Python's `nonzero(a, size=...)`: sort the flat indices of the non-zero entries (zeros map
    // to the sentinel `n`, which sorts last), keep the first `size`, then unravel each index.
    // Composed from primitives so the sized form traces and runs on device.
    let shape = crate::_src::lax::eval::host_shape(a)?;
    let rank = shape.len();
    if rank == 0 {
        return Err(value_error(
            "Calling nonzero on 0d arrays is not allowed. Use jnp.atleast_1d(scalar).nonzero() instead.",
        ));
    }
    let size = match size {
        Some(size) => size,
        None => {
            // Without a static size the count is needed concretely, exactly like Python's
            // `mask.sum()` before the primitive call.
            let host = ndarray_host(a).map_err(|_| {
                value_error(
                    "The size argument of jnp.nonzero must be statically specified to use jnp.nonzero within JAX transformations.",
                )
            })?;
            storage_to_nums(host.storage())
                .iter()
                .filter(|value| match value {
                    Num::I(value) => *value != 0,
                    Num::U(value) => *value != 0,
                    Num::F(value) => *value != 0.0,
                    Num::C(re, im) => *re != 0.0 || *im != 0.0,
                })
                .count()
        }
    };
    let flat = ravel(a)?;
    let n: usize = shape.iter().product();
    let dtype = super::lax_numpy::value_dtype(&flat)?;
    let mask = if dtype == DType::Bool {
        flat
    } else {
        let zero: CoreIrValue = std::sync::Arc::new(
            crate::_src::ndarray_host::NdArrayValue::zeros(Vec::new(), dtype)
                .map_err(|error| shape_error(error.to_string()))?,
        );
        super::lax_numpy::binary(crate::_src::lax::lax::ne_p(), &flat, &zero)?
    };
    let int_scalar = |value: usize| -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(
            crate::_src::ndarray_host::NdArrayValue::from_vec_i32(vec![value as i32])
                .reshape(&[])
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue)
    };
    let positions = crate::_src::lax::lax::iota(DType::Int32, &[n], 0)?;
    let sentinel = super::lax_numpy::broadcast_to(&int_scalar(n)?, &[n])?;
    let mut keys = super::lax_numpy::where_(&mask, &positions, &sentinel)?;
    if size > n {
        let padding = super::lax_numpy::broadcast_to(&int_scalar(n)?, &[size - n])?;
        keys = super::lax_numpy::concatenate(&[keys, padding], 0)?;
    }
    let sorted = crate::_src::lax::lax::sort(&[keys], 0, true, 1)?
        .into_iter()
        .next()
        .ok_or_else(|| value_error("sort lost its result"))?;
    let selected = crate::_src::lax::lax::slice(&sorted, &[0], &[size], None)?;
    let valid = super::lax_numpy::binary(
        crate::_src::lax::lax::lt_p(),
        &selected,
        &int_scalar(n)?,
    )?;
    let fill = fill_value.unwrap_or(0) as i32;
    let mut results = Vec::with_capacity(rank);
    for dim in 0..rank {
        let stride: usize = shape[dim + 1..].iter().product();
        let coordinate = if stride == 0 {
            super::lax_numpy::broadcast_to(&int_scalar(0)?, &[size])?
        } else if stride == 1 {
            CoreIrValue::clone(&selected)
        } else {
            super::ufuncs::floor_divide(&selected, &int_scalar(stride)?)?
        };
        let wrapped = if shape[dim] == 0 {
            coordinate
        } else if shape[dim] == 1 {
            super::lax_numpy::broadcast_to(&int_scalar(0)?, &[size])?
        } else {
            super::ufuncs::remainder(&coordinate, &int_scalar(shape[dim])?)?
        };
        let fill_array = super::lax_numpy::broadcast_to(&int_scalar(fill as usize)?, &[size])?;
        results.push(super::lax_numpy::where_(&valid, &wrapped, &fill_array)?);
    }
    Ok(results)
}

/// `jnp.argwhere`: the non-zero indices stacked as rows.
pub fn argwhere(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = ndarray_host(a)?;
    if array.shape().is_empty() {
        let truthy = storage_to_nums(array.storage())
            .first()
            .is_some_and(|&value| match value {
                Num::I(value) => value != 0,
                Num::U(value) => value != 0,
                Num::F(value) => value != 0.0,
                Num::C(re, im) => re != 0.0 || im != 0.0,
            });
        let rows = if truthy { 1isize } else { 0isize };
        return Ok(Arc::new(
            NdArrayValue::from_vec_i32(Vec::new())
                .reshape(&[rows, 0])
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue);
    }
    let columns = nonzero(a, None, None)?;
    let rank = columns.len();
    let count = ndarray_host(&columns[0])?.shape()[0];
    let mut stacked = Vec::with_capacity(rank * count);
    let datas: Vec<Vec<i64>> = columns
        .iter()
        .map(
            |column| match ndarray_host(column).map(|array| array.storage().clone()) {
                Ok(NdArrayStorage::I32(values)) => values.into_iter().map(i64::from).collect(),
                other => panic!("nonzero returned unexpected storage {other:?}"),
            },
        )
        .collect();
    for row in 0..count {
        for column in datas.iter().take(rank) {
            stacked.push(column[row] as i32);
        }
    }
    Ok(Arc::new(
        NdArrayValue::from_vec_i32(stacked)
            .reshape(&[count as isize, rank as isize])
            .map_err(|error| shape_error(error.to_string()))?,
    ) as CoreIrValue)
}

/// `jnp.diff` along one axis.
pub fn diff(
    a: &CoreIrValue,
    n: usize,
    axis: isize,
    prepend: Option<&CoreIrValue>,
    append: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    if n == 0 {
        return Ok(Arc::clone(a));
    }
    let mut current = match (prepend, append) {
        (None, None) => Arc::clone(a) as CoreIrValue,
        _ => {
            let a_shape = host_shape(a)?;
            let rank = a_shape.len();
            let axis = canonicalize_axis(axis, rank)?;
            let align_ext = |ext: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
                let ext_host = ndarray_host(ext)?;
                if ext_host.shape().is_empty() {
                    let mut target = a_shape.clone();
                    target[axis] = 1;
                    let b = ext_host
                        .broadcast_to(&target)
                        .map_err(|e| shape_error(e.to_string()))?;
                    Ok(Arc::new(b) as CoreIrValue)
                } else {
                    Ok(Arc::clone(ext))
                }
            };
            let mut parts: Vec<CoreIrValue> = Vec::new();
            if let Some(prepend) = prepend {
                parts.push(align_ext(prepend)?);
            }
            parts.push(Arc::clone(a));
            if let Some(append) = append {
                parts.push(align_ext(append)?);
            }
            crate::_src::lax::lax::concatenate(&parts, axis)?
        }
    };
    for _ in 0..n {
        let array = ndarray_host(&current)?.clone();
        let shape = array.shape().to_vec();
        let rank = shape.len();
        let axis = canonicalize_axis(axis, rank)?;
        if shape[axis] < 2 {
            let mut out_shape = shape;
            out_shape[axis] = 0;
            return Ok(Arc::new(
                NdArrayValue::zeros(out_shape, array.dtype())
                    .map_err(|error| shape_error(error.to_string()))?,
            ) as CoreIrValue);
        }
        let strides = row_major_strides(&shape);
        let values = storage_to_nums(array.storage());
        let mut out_shape = shape.clone();
        out_shape[axis] -= 1;
        let out_strides = row_major_strides(&out_shape);
        let out_size: usize = out_shape.iter().product();
        let mut output = Vec::with_capacity(out_size);
        for out_flat in 0..out_size {
            let mut remainder = out_flat;
            let mut base = 0usize;
            for dim in 0..rank {
                let coordinate = remainder.checked_div(out_strides[dim]).unwrap_or(0);
                remainder %= out_strides[dim].max(1);
                base += coordinate * strides[dim];
            }
            let low = values[base];
            let high = values[base + strides[axis]];
            output.push(num_subtract(high, low));
        }
        current = Arc::new(
            NdArrayValue::from_storage(out_shape, nums_to_storage(&output, array.dtype()))
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue;
    }
    Ok(current)
}

fn num_subtract(high: Num, low: Num) -> Num {
    match (high, low) {
        (Num::F(a), Num::F(b)) => Num::F(a - b),
        (Num::I(a), Num::I(b)) => Num::I(a - b),
        (Num::U(a), Num::U(b)) => Num::U(a.wrapping_sub(b)),
        (a, b) => Num::F(num_to_f64_local(a) - num_to_f64_local(b)),
    }
}

fn num_to_f64_local(value: Num) -> f64 {
    match value {
        Num::I(value) => value as f64,
        Num::U(value) => value as f64,
        Num::F(value) => value,
        Num::C(re, _) => re,
    }
}

/// `jnp.roll` along the given axes.
pub fn roll(
    a: &CoreIrValue,
    shifts: &[isize],
    axes: Option<&[isize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let orig = ndarray_host(a)?.into_owned();
    let orig_shape = orig.shape().to_vec();
    if orig_shape.is_empty() || orig.size() == 0 {
        return Ok(Arc::new(orig) as CoreIrValue);
    }
    let (mut current, ops, restore_shape) = match axes {
        None => {
            let flat = orig
                .reshape(&[-1])
                .map_err(|error| shape_error(error.to_string()))?;
            let total: isize = shifts.iter().copied().sum();
            (flat, vec![(0usize, total)], Some(orig_shape))
        }
        Some(axes) => {
            let rank = orig_shape.len();
            let norm_axes: Vec<usize> = axes
                .iter()
                .map(|&axis| canonicalize_axis(axis, rank))
                .collect::<Result<Vec<_>, _>>()?;
            let pairs: Vec<(usize, isize)> = if norm_axes.is_empty() || shifts.is_empty() {
                Vec::new()
            } else if shifts.len() == 1 {
                norm_axes.iter().map(|&ax| (ax, shifts[0])).collect()
            } else if norm_axes.len() == 1 {
                shifts.iter().map(|&sh| (norm_axes[0], sh)).collect()
            } else if shifts.len() == norm_axes.len() {
                norm_axes.into_iter().zip(shifts.iter().copied()).collect()
            } else {
                return Err(value_error("shift and axis must have the same length"));
            };
            (orig, pairs, None)
        }
    };
    let rank = current.shape().len();
    for (axis, shift) in ops {
        let shape = current.shape().to_vec();
        let length = shape[axis];
        if length == 0 || current.size() == 0 {
            continue;
        }
        let mut out_shape = shape.clone();
        out_shape[axis] = length;
        let strides = row_major_strides(&shape);
        let out_strides = row_major_strides(&out_shape);
        let values = storage_to_nums(current.storage());
        if values.is_empty() {
            continue;
        }
        let mut output = vec![values[0]; values.len()];
        let shift = ((shift % length as isize) + length as isize) as usize % length;
        let out_size: usize = out_shape.iter().product();
        for (out_flat, slot) in output.iter_mut().enumerate().take(out_size) {
            let mut remainder = out_flat;
            let mut base = 0usize;
            let mut axis_coordinate = 0usize;
            for dim in 0..rank {
                let coordinate = remainder.checked_div(out_strides[dim]).unwrap_or(0);
                remainder %= out_strides[dim].max(1);
                if dim == axis {
                    axis_coordinate = coordinate;
                    continue;
                }
                base += coordinate * strides[dim];
            }
            let source = (axis_coordinate + length - shift) % length;
            *slot = values[base + source * strides[axis]];
        }
        current = NdArrayValue::from_storage(out_shape, nums_to_storage(&output, current.dtype()))
            .map_err(|error| shape_error(error.to_string()))?;
    }
    if let Some(shape) = restore_shape {
        let signed: Vec<isize> = shape.into_iter().map(|d| d as isize).collect();
        current = current
            .reshape(&signed)
            .map_err(|error| shape_error(error.to_string()))?;
    }
    Ok(Arc::new(current) as CoreIrValue)
}

/// `jnp.flip` (reversal along the given axes, all axes when `None`).
pub fn flip(a: &CoreIrValue, axes: Option<&[isize]>) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(a)?.len();
    let axes: Vec<usize> = match axes {
        None => (0..rank).collect(),
        Some(axes) => axes
            .iter()
            .map(|&axis| canonicalize_axis(axis, rank))
            .collect::<Result<Vec<_>, _>>()?,
    };
    crate::_src::lax::lax::rev(a, &axes)
}

/// `jnp.put`: functional copy of `a` with flattened indices `ind` replaced by `v` (wrapping or clipping).
pub fn put(
    a: &CoreIrValue,
    ind: &[isize],
    v: &CoreIrValue,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    if ind.is_empty() {
        return Ok(Arc::clone(a));
    }
    let arr = ndarray_host(a)?;
    let repl = storage_to_nums(ndarray_host(v)?.storage());
    if arr.size() == 0 || repl.is_empty() {
        return Ok(Arc::clone(a));
    }
    if mode == "raise" {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "The 'raise' mode to jnp.put is not supported.",
        )));
    }
    if !matches!(mode, "" | "wrap" | "clip") {
        return Err(value_error(format!(
            "mode should be one of 'wrap' or 'clip'; got mode='{mode}'"
        )));
    }
    let shape = arr.shape().to_vec();
    let mut values = storage_to_nums(arr.storage());
    let n = values.len();
    for (k, &idx) in ind.iter().enumerate() {
        let pos = match mode {
            "wrap" => idx.rem_euclid(n as isize) as usize,
            "clip" => idx.clamp(0, (n - 1) as isize) as usize,
            _ => {
                let p = if idx < 0 { idx + n as isize } else { idx };
                if p < 0 || p >= n as isize {
                    continue;
                }
                p as usize
            }
        };
        values[pos] = repl[k % repl.len()];
    }
    let out = NdArrayValue::from_storage(shape, nums_to_storage(&values, arr.dtype()))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}

/// `jnp.place`: functional copy of `arr` where positions with `mask != 0` are replaced cyclically by `vals`.
pub fn place(
    arr: &CoreIrValue,
    mask: &CoreIrValue,
    vals: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let a = ndarray_host(arr)?;
    let shape = a.shape().to_vec();
    let mut values = storage_to_nums(a.storage());
    let masks = storage_to_nums(ndarray_host(mask)?.storage());
    let repl = storage_to_nums(ndarray_host(vals)?.storage());
    if values.len() != masks.len() {
        return Err(value_error("place: arr and mask must be the same size"));
    }
    if repl.is_empty() {
        return Err(value_error("Cannot place values from an empty array"));
    }
    let mut ri = 0usize;
    for (slot, m) in values.iter_mut().zip(masks.iter()) {
        if crate::_src::ndarray_host::num_to_f64(*m) != 0.0 {
            *slot = repl[ri % repl.len()];
            ri += 1;
        }
    }
    let out = NdArrayValue::from_storage(shape, nums_to_storage(&values, a.dtype()))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}

/// `jnp.put_along_axis`: functional copy of `arr` with values written at `indices` along `axis`.
pub fn put_along_axis(
    arr: &CoreIrValue,
    indices: &CoreIrValue,
    values: &CoreIrValue,
    axis: isize,
) -> Result<CoreIrValue, CoreIrError> {
    let a = ndarray_host(arr)?;
    let shape = a.shape().to_vec();
    let rank = shape.len();
    let ax = canonicalize_axis(axis, rank)?;
    let idx_arr = ndarray_host(indices)?;
    if !matches!(
        idx_arr.dtype(),
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("put_along_axis indices must be of integer type, got {}", idx_arr.dtype()),
        )));
    }
    let idx_shape = idx_arr.shape().to_vec();
    if idx_shape.len() != rank {
        return Err(value_error("indices and arr must have the same number of dimensions"));
    }
    if idx_shape.iter().enumerate().any(|(dim, &size)| {
        dim != ax && shape[dim] != 1 && size > shape[dim]
    }) {
        return Err(value_error(
            "indices shape cannot exceed arr shape outside the indexed axis",
        ));
    }
    let mut out_nums = storage_to_nums(a.storage());
    let idx_nums = storage_to_nums(idx_arr.storage());
    let val_host = ndarray_host(values)?;
    let val_shape = val_host.shape().to_vec();
    let format_shape = |s: &[usize]| match s {
        [] => "()".to_owned(),
        [d] => format!("({d},)"),
        many => format!(
            "({})",
            many.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
        ),
    };
    let val_broadcast = crate::_src::ndarray_host::broadcast_shapes(&val_shape, &idx_shape);
    if !matches!(val_broadcast.as_deref(), Ok(shape) if shape == idx_shape.as_slice()) {
        return Err(value_error(format!(
            "put_along_axis argument 'values' must be broadcastable to 'indices'. Got values.shape={} and indices.shape={}.",
            format_shape(&val_shape),
            format_shape(&idx_shape),
        )));
    }
    let val_b = val_host
        .broadcast_to(&idx_shape)
        .map_err(|e| shape_error(e.to_string()))?;
    let val_nums = storage_to_nums(val_b.storage());
    let out_strides = row_major_strides(&shape);
    let idx_strides = row_major_strides(&idx_shape);
    for (flat, &idx_num) in idx_nums.iter().enumerate() {
        let mut rem = flat;
        let mut target_flat = 0usize;
        for dim in 0..rank {
            let coord = rem.checked_div(idx_strides[dim]).unwrap_or(0);
            rem %= idx_strides[dim].max(1);
            let mapped = if dim == ax {
                let raw = crate::_src::ndarray_host::num_to_i128(idx_num) as isize;
                canonicalize_axis(raw, shape[ax])?
            } else {
                coord
            };
            target_flat += mapped * out_strides[dim];
        }
        out_nums[target_flat] = val_nums[flat];
    }
    let out = NdArrayValue::from_storage(shape, nums_to_storage(&out_nums, a.dtype()))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roll_empty_and_take_along_axis_zero_size_fill() {
        let empty = Arc::new(NdArrayValue::zeros(vec![0, 3], DType::Float32).unwrap()) as CoreIrValue;
        let rolled = roll(&empty, &[1], Some(&[1])).unwrap();
        assert_eq!(ndarray_host(&rolled).unwrap().shape(), &[0, 3]);

        let idx = Arc::new(
            NdArrayValue::from_storage(vec![2, 3], NdArrayStorage::I32(vec![0, 1, 0, 0, 1, 0])).unwrap(),
        ) as CoreIrValue;
        let taken = take_along_axis(&empty, &idx, Some(0), false, "fill", None).unwrap();
        let taken_h = ndarray_host(&taken).unwrap();
        let NdArrayStorage::F32(vals) = taken_h.storage() else {
            panic!("expected f32");
        };
        assert_eq!(vals.len(), 6);
        assert!(vals.iter().all(|v| v.is_nan()));
    }
}
