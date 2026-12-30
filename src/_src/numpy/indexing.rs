//! Indexing helpers from jax/_src/numpy/indexing.py.

use std::sync::Arc;

use super::lax_numpy::{
    astype, broadcast_to, canonicalize_axis, host_shape, is_dynamic_tracer, ndarray_host, ravel,
    reshape, shape_error, value_dtype, where_,
};
use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{
    NdArrayStorage, NdArrayValue, Num, row_major_strides, storage_to_nums,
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
    use crate::_src::lax::lax;
    if !matches!(mode, "fill" | "clip" | "one_hot") {
        return Err(value_error(format!(
            "take_along_axis mode must be 'fill' or 'clip', got {mode:?}"
        )));
    }
    let idx_dt = value_dtype(indices)?;
    if !matches!(
        idx_dt,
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
            format!("take_along_axis indices must be of integer type, got {idx_dt}"),
        )));
    }
    let idx_shape = host_shape(indices)?;
    let (array, axis) = match axis {
        None => {
            if idx_shape.len() != 1 {
                return Err(value_error(format!(
                    "take_along_axis indices must be 1D if axis=None, got shape {idx_shape:?}"
                )));
            }
            (ravel(arr)?, 0usize)
        }
        Some(axis) => {
            let rank = host_shape(arr)?.len();
            (arr.clone(), canonicalize_axis(axis, rank)?)
        }
    };
    let arr_shape = host_shape(&array)?;
    let arr_dtype = value_dtype(&array)?;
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
    let fill_scalar = match fill_value {
        Some(value) => astype(&reshape(&lax::slice(&ravel(value)?, &[0], &[1], None)?, &[])?, arr_dtype)?,
        None => fill_default_scalar(arr_dtype)?,
    };
    let axis_size = arr_shape[axis];
    let out_size: usize = out_shape.iter().product();
    if axis_size == 0 || out_size == 0 {
        return match mode {
            "clip" => super::array_creation::zeros(&out_shape, arr_dtype),
            _ => broadcast_to(&fill_scalar, &out_shape),
        };
    }
    let mut arr_b_shape = out_shape.clone();
    arr_b_shape[axis] = axis_size;
    let arr_b = broadcast_to(&array, &arr_b_shape)?;
    let arr_b_total: usize = arr_b_shape.iter().product();
    let arr_flat = reshape(&arr_b, &[arr_b_total as isize])?;
    let idx_b = astype(&broadcast_to(indices, &out_shape)?, DType::Int32)?;
    let i32_out = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = Arc::new(
            NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![v]))
                .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue;
        if out_shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &out_shape, &[])
        }
    };
    let zero = i32_out(0)?;
    let ax_sz = i32_out(axis_size as i32)?;
    let idx_norm = if wrap_negative {
        where_(&lax::lt(&idx_b, &zero)?, &lax::add(&idx_b, &ax_sz)?, &idx_b)?
    } else {
        idx_b
    };
    let in_bounds = lax::bitwise_and(&lax::ge(&idx_norm, &zero)?, &lax::lt(&idx_norm, &ax_sz)?)?;
    let clipped = lax::clamp(&zero, &idx_norm, &i32_out((axis_size - 1) as i32)?)?;
    let strides = row_major_strides(&arr_b_shape);
    let mut flat_idx = lax::mul(&clipped, &i32_out(strides[axis] as i32)?)?;
    for (dim, &stride) in strides.iter().enumerate() {
        if dim != axis && stride != 0 && out_shape[dim] > 1 {
            let coord = lax::broadcast_in_dim(
                &lax::iota(DType::Int32, &[out_shape[dim]], 0)?,
                &out_shape,
                &[dim],
            )?;
            flat_idx = lax::add(&flat_idx, &lax::mul(&coord, &i32_out(stride as i32)?)?)?;
        }
    }
    let gathered_flat = lax::gather(
        &arr_flat,
        &reshape(&flat_idx, &[out_size as isize, 1])?,
        lax::GatherDimensionNumbers {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
        },
        &[1],
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let out_dims: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
    let gathered = reshape(&gathered_flat, &out_dims)?;
    if mode == "clip" {
        Ok(gathered)
    } else {
        where_(&in_bounds, &gathered, &broadcast_to(&fill_scalar, &out_shape)?)
    }
}

fn fill_default_scalar(dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    use num_complex::{Complex32, Complex64};
    let storage = match dtype {
        DType::Float32 | DType::Float16 | DType::Bfloat16 => NdArrayStorage::F32(vec![f32::NAN]),
        DType::Float64 => NdArrayStorage::F64(vec![f64::NAN]),
        DType::Complex64 => NdArrayStorage::C64(vec![Complex32::new(f32::NAN, f32::NAN)]),
        DType::Complex128 => NdArrayStorage::C128(vec![Complex64::new(f64::NAN, f64::NAN)]),
        _ => return super::array_creation::zeros(&[], dtype),
    };
    let array = NdArrayValue::from_storage(Vec::new(), storage)
        .map_err(|error| shape_error(error.to_string()))?;
    let val = Arc::new(array) as CoreIrValue;
    if matches!(dtype, DType::Float16 | DType::Bfloat16) {
        astype(&val, dtype)
    } else {
        Ok(val)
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
    let shape = host_shape(a)?;
    if shape.is_empty() {
        let array = ndarray_host(a)?;
        let truthy = storage_to_nums(array.storage())
            .first()
            .is_some_and(|&value| match value {
                Num::I(value) => value != 0,
                Num::U(value) => value != 0,
                Num::F(value) => value != 0.0,
                Num::C(re, im) => re != 0.0 || im != 0.0,
            });
        let rows = if truthy { 1usize } else { 0usize };
        return super::array_creation::zeros(&[rows, 0], DType::Int32);
    }
    let columns = nonzero(a, None, None)?;
    let count = host_shape(&columns[0])?[0];
    let reshaped: Vec<CoreIrValue> = columns
        .iter()
        .map(|c| reshape(c, &[count as isize, 1]))
        .collect::<Result<Vec<_>, _>>()?;
    crate::_src::lax::lax::concatenate(&reshaped, 1)
}

/// `jnp.diff` along one axis.
pub fn diff(
    a: &CoreIrValue,
    n: usize,
    axis: isize,
    prepend: Option<&CoreIrValue>,
    append: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    if n == 0 {
        return Ok(Arc::clone(a));
    }
    let mut current = match (prepend, append) {
        (None, None) => Arc::clone(a),
        _ => {
            let a_shape = host_shape(a)?;
            let rank = a_shape.len();
            let ax = canonicalize_axis(axis, rank)?;
            let align_ext = |ext: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
                if host_shape(ext)?.is_empty() {
                    let mut target = a_shape.clone();
                    target[ax] = 1;
                    broadcast_to(ext, &target)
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
            lax::concatenate(&parts, ax)?
        }
    };
    for _ in 0..n {
        let shape = host_shape(&current)?;
        let rank = shape.len();
        let ax = canonicalize_axis(axis, rank)?;
        if shape[ax] < 2 {
            let mut out_shape = shape;
            out_shape[ax] = 0;
            return super::array_creation::zeros(&out_shape, value_dtype(&current)?);
        }
        let mut s_hi = vec![0usize; rank];
        s_hi[ax] = 1;
        let s_lo = vec![0usize; rank];
        let mut l_lo = shape.clone();
        l_lo[ax] = shape[ax] - 1;
        let high = lax::slice(&current, &s_hi, &shape, None)?;
        let low = lax::slice(&current, &s_lo, &l_lo, None)?;
        current = if value_dtype(&current)? == DType::Bool {
            lax::ne(&high, &low)?
        } else {
            lax::sub(&high, &low)?
        };
    }
    Ok(current)
}

/// `jnp.roll` along the given axes.
pub fn roll(
    a: &CoreIrValue,
    shifts: &[isize],
    axes: Option<&[isize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let orig_shape = crate::_src::lax::eval::host_shape(a)?;
    if orig_shape.is_empty() || orig_shape.contains(&0) {
        return Ok(a.clone());
    }
    let (mut current, ops, restore_shape) = match axes {
        None => {
            let total_elems: usize = orig_shape.iter().product();
            let flat = crate::_src::lax::lax::reshape(a, &[total_elems as isize])?;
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
            (a.clone(), pairs, None)
        }
    };
    for (axis, shift) in ops {
        let shape = crate::_src::lax::eval::host_shape(&current)?;
        let length = shape[axis];
        if length <= 1 {
            continue;
        }
        let shift = ((shift % length as isize) + length as isize) as usize % length;
        if shift == 0 {
            continue;
        }
        let split = length - shift;
        let zeros = vec![0usize; shape.len()];
        let mut head_limit = shape.clone();
        head_limit[axis] = split;
        let mut tail_start = zeros.clone();
        tail_start[axis] = split;
        let tail = crate::_src::lax::lax::slice(&current, &tail_start, &shape, None)?;
        let head = crate::_src::lax::lax::slice(&current, &zeros, &head_limit, None)?;
        current = crate::_src::lax::lax::concatenate(&[tail, head], axis)?;
    }
    if let Some(shape) = restore_shape {
        let signed: Vec<isize> = shape.into_iter().map(|d| d as isize).collect();
        current = crate::_src::lax::lax::reshape(&current, &signed)?;
    }
    Ok(current)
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
    use crate::_src::lax::lax;
    if ind.is_empty() {
        return Ok(Arc::clone(a));
    }
    let a_shape = host_shape(a)?;
    let n: usize = a_shape.iter().product();
    let v_len: usize = host_shape(v)?.iter().product();
    if n == 0 || v_len == 0 {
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
    let mut last_write: std::collections::BTreeMap<i32, i32> = std::collections::BTreeMap::new();
    for (k, &idx) in ind.iter().enumerate() {
        let pos = match mode {
            "wrap" => idx.rem_euclid(n as isize) as i32,
            "clip" => idx.clamp(0, (n - 1) as isize) as i32,
            _ => {
                let p = if idx < 0 { idx + n as isize } else { idx };
                if p < 0 || p >= n as isize {
                    continue;
                }
                p as i32
            }
        };
        last_write.insert(pos, (k % v_len) as i32);
    }
    if last_write.is_empty() {
        return Ok(Arc::clone(a));
    }
    let m = last_write.len();
    let (positions, src_indices): (Vec<i32>, Vec<i32>) = last_write.into_iter().unzip();
    let a_dtype = value_dtype(a)?;
    let v_flat = astype(&ravel(v)?, a_dtype)?;
    let src_arr = Arc::new(
        NdArrayValue::from_vec_i32(src_indices)
            .reshape(&[m as isize, 1])
            .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let updates = lax::gather(
        &v_flat,
        &src_arr,
        lax::GatherDimensionNumbers {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
        },
        &[1],
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let pos_arr = Arc::new(
        NdArrayValue::from_vec_i32(positions)
            .reshape(&[m as isize, 1])
            .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let scattered = lax::scatter(
        &ravel(a)?,
        &pos_arr,
        &updates,
        &lax::ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            operand_batching_dims: vec![],
            scatter_indices_batching_dims: vec![],
        },
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let out_dims: Vec<isize> = a_shape.iter().map(|&d| d as isize).collect();
    reshape(&scattered, &out_dims)
}

/// `jnp.place`: functional copy of `arr` where positions with `mask != 0` are replaced cyclically by `vals`.
pub fn place(
    arr: &CoreIrValue,
    mask: &CoreIrValue,
    vals: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let shape = host_shape(arr)?;
    let n: usize = shape.iter().product();
    let mask_n: usize = host_shape(mask)?.iter().product();
    let repl_n: usize = host_shape(vals)?.iter().product();
    if n != mask_n {
        return Err(value_error("place: arr and mask must be the same size"));
    }
    if repl_n == 0 {
        return Err(value_error("Cannot place values from an empty array"));
    }
    if n == 0 {
        return Ok(Arc::clone(arr));
    }
    let mask_flat = ravel(mask)?;
    let mask_dt = value_dtype(&mask_flat)?;
    let mask_bool = if mask_dt == DType::Bool {
        mask_flat
    } else {
        let zero = super::array_creation::zeros(&[n], mask_dt)?;
        lax::ne(&mask_flat, &zero)?
    };
    let i32_n = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = Arc::new(
            NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![v]))
                .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue;
        lax::broadcast_in_dim(&s, &[n], &[])
    };
    let counts = super::reductions::cumsum(&astype(&mask_bool, DType::Int32)?, Some(0), None)?;
    let pos = lax::max(&lax::sub(&counts, &i32_n(1)?)?, &i32_n(0)?)?;
    let val_idx = lax::rem(&pos, &i32_n(repl_n as i32)?)?;
    let v_flat = astype(&ravel(vals)?, value_dtype(arr)?)?;
    let picked = lax::gather(
        &v_flat,
        &reshape(&val_idx, &[n as isize, 1])?,
        lax::GatherDimensionNumbers {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
        },
        &[1],
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let out_flat = where_(&mask_bool, &picked, &ravel(arr)?)?;
    let out_dims: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
    reshape(&out_flat, &out_dims)
}

/// `jnp.put_along_axis`: functional copy of `arr` with values written at `indices` along `axis`.
pub fn put_along_axis(
    arr: &CoreIrValue,
    indices: &CoreIrValue,
    values: &CoreIrValue,
    axis: isize,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let shape = host_shape(arr)?;
    let rank = shape.len();
    let ax = canonicalize_axis(axis, rank)?;
    let idx_dt = value_dtype(indices)?;
    if !matches!(
        idx_dt,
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
            format!("put_along_axis indices must be of integer type, got {idx_dt}"),
        )));
    }
    let idx_shape = host_shape(indices)?;
    if idx_shape.len() != rank {
        return Err(value_error("indices and arr must have the same number of dimensions"));
    }
    if idx_shape
        .iter()
        .enumerate()
        .any(|(dim, &size)| dim != ax && shape[dim] != 1 && size > shape[dim])
    {
        return Err(value_error(
            "indices shape cannot exceed arr shape outside the indexed axis",
        ));
    }
    let val_shape = host_shape(values)?;
    let format_shape = |s: &[usize]| match s {
        [] => "()".to_owned(),
        [d] => format!("({d},)"),
        many => format!(
            "({})",
            many.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
        ),
    };
    let val_broadcast = crate::_src::ndarray_host::broadcast_shapes(&val_shape, &idx_shape);
    if !matches!(val_broadcast.as_deref(), Ok(s) if s == idx_shape.as_slice()) {
        return Err(value_error(format!(
            "put_along_axis argument 'values' must be broadcastable to 'indices'. Got values.shape={} and indices.shape={}.",
            format_shape(&val_shape),
            format_shape(&idx_shape),
        )));
    }
    let idx_size: usize = idx_shape.iter().product();
    let arr_size: usize = shape.iter().product();
    if idx_size == 0 || arr_size == 0 {
        return Ok(Arc::clone(arr));
    }
    let arr_dtype = value_dtype(arr)?;
    let val_b = astype(&broadcast_to(values, &idx_shape)?, arr_dtype)?;
    let idx_i32 = astype(indices, DType::Int32)?;
    let i32_idx = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = Arc::new(
            NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![v]))
                .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue;
        if idx_shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &idx_shape, &[])
        }
    };
    let zero = i32_idx(0)?;
    let ax_sz = i32_idx(shape[ax] as i32)?;
    let idx_norm = where_(&lax::lt(&idx_i32, &zero)?, &lax::add(&idx_i32, &ax_sz)?, &idx_i32)?;
    if !is_dynamic_tracer(indices) {
        let oob = lax::bitwise_or(&lax::lt(&idx_norm, &zero)?, &lax::ge(&idx_norm, &ax_sz)?)?;
        let all_axes: Vec<usize> = (0..idx_shape.len()).collect();
        let any_oob = if all_axes.is_empty() {
            oob
        } else {
            lax::reduce_or(&oob, &all_axes)?
        };
        if let Ok(h) = crate::_src::lax::eval::value_as_ndarray_host(&any_oob) {
            if matches!(h.storage(), NdArrayStorage::Bool(v) if v.first() == Some(&true)) {
                return Err(value_error(format!(
                    "axis {} is out of bounds for array of dimension {}",
                    shape[ax], shape[ax]
                )));
            }
        }
    }
    let out_strides = row_major_strides(&shape);
    let mut flat_idx = lax::mul(&idx_norm, &i32_idx(out_strides[ax] as i32)?)?;
    for (dim, &stride) in out_strides.iter().enumerate() {
        if dim != ax && stride != 0 && idx_shape[dim] > 1 {
            let coord = lax::broadcast_in_dim(
                &lax::iota(DType::Int32, &[idx_shape[dim]], 0)?,
                &idx_shape,
                &[dim],
            )?;
            flat_idx = lax::add(&flat_idx, &lax::mul(&coord, &i32_idx(stride as i32)?)?)?;
        }
    }
    let scattered = lax::scatter(
        &ravel(arr)?,
        &reshape(&flat_idx, &[idx_size as isize, 1])?,
        &reshape(&val_b, &[idx_size as isize])?,
        &lax::ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            operand_batching_dims: vec![],
            scatter_indices_batching_dims: vec![],
        },
        lax::GatherScatterMode::Clip,
    )?;
    let out_dims: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
    reshape(&scattered, &out_dims)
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
