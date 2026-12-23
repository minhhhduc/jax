//! Indexing helpers from jax/_src/numpy/indexing.py.

use std::sync::Arc;

use super::lax_numpy::{canonicalize_axis, host_array, host_shape, ravel, shape_error};
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, HostStorage, Num, num_to_i128, nums_to_storage, row_major_strides, storage_to_nums,
};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn take(
    x: &CoreIrValue,
    indices: &[i64],
    axis: Option<isize>,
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
        .take(indices, axis)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.take_along_axis`.
///
/// `mode` is `"fill"` (default; out-of-bounds reads produce the fill value,
/// NaN for inexact dtypes and zero otherwise) or `"clip"`. Negative indices
/// wrap when `wrap_negative` is set, matching the source.
pub fn take_along_axis(
    arr: &CoreIrValue,
    indices: &CoreIrValue,
    axis: Option<isize>,
    wrap_negative: bool,
    mode: &str,
    fill_value: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(mode, "fill" | "clip") {
        return Err(value_error(format!(
            "take_along_axis mode must be 'fill' or 'clip', got {mode:?}"
        )));
    }
    let indices_host = host_array(indices)?;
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
    let array_host = host_array(&array)?.clone();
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
    let out_shape = crate::_src::host_array::broadcast_shapes(&arr_broadcast, &idx_shape)
        .map_err(|error| value_error(error.to_string()))?;
    let axis_size = arr_shape[axis];
    if axis_size == 0 {
        return Ok(std::sync::Arc::new(
            HostArray::zeros(out_shape, array_host.dtype())
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue);
    }
    let fill = match fill_value {
        Some(value) => storage_to_nums(host_array(value)?.storage())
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
    HostArray::from_storage(out_shape, nums_to_storage(&output, array_host.dtype()))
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
    let array = host_array(a)?;
    let shape = array.shape().to_vec();
    let rank = shape.len();
    let strides = row_major_strides(&shape);
    let values = storage_to_nums(array.storage());
    let truthy: Vec<bool> = values
        .iter()
        .map(|&value| match value {
            Num::I(value) => value != 0,
            Num::U(value) => value != 0,
            Num::F(value) => value != 0.0,
            Num::C(re, im) => re != 0.0 || im != 0.0,
        })
        .collect();
    let mut coordinates: Vec<Vec<i64>> = vec![Vec::new(); rank];
    for (flat, &non_zero) in truthy.iter().enumerate() {
        if !non_zero {
            continue;
        }
        let mut remainder = flat;
        for dim in 0..rank {
            let coordinate = remainder.checked_div(strides[dim]).unwrap_or(0);
            remainder %= strides[dim].max(1);
            coordinates[dim].push(coordinate as i64);
        }
    }
    let fill = fill_value.unwrap_or(0);
    if let Some(size) = size {
        for column in coordinates.iter_mut() {
            column.resize(size, fill);
        }
    }
    Ok(coordinates
        .into_iter()
        .map(|column| {
            Arc::new(HostArray::from_vec_i32(
                column.into_iter().map(|value| value as i32).collect(),
            )) as CoreIrValue
        })
        .collect())
}

/// `jnp.argwhere`: the non-zero indices stacked as rows.
pub fn argwhere(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let columns = nonzero(a, None, None)?;
    let rank = columns.len();
    if rank == 0 {
        return Ok(Arc::new(
            HostArray::from_vec_i32(Vec::new())
                .reshape(&[0, 0])
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue);
    }
    let count = host_array(&columns[0])?.shape()[0];
    let mut stacked = Vec::with_capacity(rank * count);
    let datas: Vec<Vec<i64>> = columns
        .iter()
        .map(
            |column| match host_array(column).map(|array| array.storage().clone()) {
                Ok(HostStorage::I32(values)) => values.into_iter().map(i64::from).collect(),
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
        HostArray::from_vec_i32(stacked)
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
    let mut current = match (prepend, append) {
        (None, None) => Arc::clone(a) as CoreIrValue,
        _ => {
            let rank = host_shape(a)?.len();
            let axis = canonicalize_axis(axis, rank)?;
            let mut parts: Vec<CoreIrValue> = Vec::new();
            if let Some(prepend) = prepend {
                parts.push(Arc::clone(prepend));
            }
            parts.push(Arc::clone(a));
            if let Some(append) = append {
                parts.push(Arc::clone(append));
            }
            crate::_src::lax::lax::concatenate(&parts, axis)?
        }
    };
    for _ in 0..n {
        let array = host_array(&current)?.clone();
        let shape = array.shape().to_vec();
        let rank = shape.len();
        let axis = canonicalize_axis(axis, rank)?;
        if shape[axis] < 2 {
            return Err(value_error(
                "diff requires at least 2 elements along the axis",
            ));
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
            HostArray::from_storage(out_shape, nums_to_storage(&output, array.dtype()))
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
    let array = host_array(a)?.clone();
    let mut current = array;
    let rank = current.shape().len();
    let axes: Vec<usize> = match axes {
        None => (0..rank).collect(),
        Some(axes) => axes
            .iter()
            .map(|&axis| canonicalize_axis(axis, rank))
            .collect::<Result<Vec<_>, _>>()?,
    };
    for (position, &shift) in shifts.iter().enumerate() {
        let axis = if axes.is_empty() {
            0
        } else {
            axes[position % axes.len()]
        };
        let shape = current.shape().to_vec();
        let length = shape[axis];
        if length == 0 {
            continue;
        }
        let mut out_shape = shape.clone();
        out_shape[axis] = length;
        let strides = row_major_strides(&shape);
        let out_strides = row_major_strides(&out_shape);
        let values = storage_to_nums(current.storage());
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
        current = HostArray::from_storage(out_shape, nums_to_storage(&output, current.dtype()))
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
    let arr = host_array(a)?;
    let shape = arr.shape().to_vec();
    let mut values = storage_to_nums(arr.storage());
    let repl = storage_to_nums(host_array(v)?.storage());
    let n = values.len();
    if n == 0 || repl.is_empty() {
        return Ok(Arc::clone(a));
    }
    for (k, &idx) in ind.iter().enumerate() {
        let pos = match mode {
            "wrap" => idx.rem_euclid(n as isize) as usize,
            "clip" => idx.clamp(0, (n - 1) as isize) as usize,
            _ => {
                let p = if idx < 0 { idx + n as isize } else { idx };
                if p < 0 || p >= n as isize {
                    return Err(value_error(format!("index {idx} is out of bounds for size {n}")));
                }
                p as usize
            }
        };
        values[pos] = repl[k % repl.len()];
    }
    let out = HostArray::from_storage(shape, nums_to_storage(&values, arr.dtype()))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}

/// `jnp.place`: functional copy of `arr` where positions with `mask != 0` are replaced cyclically by `vals`.
pub fn place(
    arr: &CoreIrValue,
    mask: &CoreIrValue,
    vals: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let a = host_array(arr)?;
    let shape = a.shape().to_vec();
    let mut values = storage_to_nums(a.storage());
    let masks = storage_to_nums(host_array(mask)?.storage());
    let repl = storage_to_nums(host_array(vals)?.storage());
    if values.len() != masks.len() {
        return Err(value_error("place: arr and mask must have the same number of elements"));
    }
    if repl.is_empty() {
        return Ok(Arc::clone(arr));
    }
    let mut ri = 0usize;
    for (slot, m) in values.iter_mut().zip(masks.iter()) {
        if crate::_src::host_array::num_to_f64(*m) != 0.0 {
            *slot = repl[ri % repl.len()];
            ri += 1;
        }
    }
    let out = HostArray::from_storage(shape, nums_to_storage(&values, a.dtype()))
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
    let a = host_array(arr)?;
    let shape = a.shape().to_vec();
    let rank = shape.len();
    let ax = canonicalize_axis(axis, rank)?;
    let idx_arr = host_array(indices)?;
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
    let val_nums = storage_to_nums(host_array(values)?.storage());
    if val_nums.is_empty() {
        return Err(value_error("put_along_axis values must not be empty"));
    }
    let out_strides = row_major_strides(&shape);
    let idx_strides = row_major_strides(&idx_shape);
    for (flat, &idx_num) in idx_nums.iter().enumerate() {
        let mut rem = flat;
        let mut target_flat = 0usize;
        for dim in 0..rank {
            let coord = rem.checked_div(idx_strides[dim]).unwrap_or(0);
            rem %= idx_strides[dim].max(1);
            let mapped = if dim == ax {
                let raw = crate::_src::host_array::num_to_i128(idx_num) as isize;
                canonicalize_axis(raw, shape[ax])?
            } else {
                coord
            };
            target_flat += mapped * out_strides[dim];
        }
        out_nums[target_flat] = val_nums[flat % val_nums.len()];
    }
    let out = HostArray::from_storage(shape, nums_to_storage(&out_nums, a.dtype()))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}
