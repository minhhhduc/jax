//! Indexing helpers from jax/_src/numpy/indexing.py.

use super::lax_numpy::{canonicalize_axis, host_array, host_shape, ravel, shape_error};
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, Num, num_to_i128, nums_to_storage, row_major_strides, storage_to_nums,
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
