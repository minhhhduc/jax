use super::*;
use crate::_src::ndarray_host;

pub(super) fn integers_from_u128(
    values: &[u32],
    shape: &[usize],
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let bigints: Vec<num_bigint::BigInt> = values
        .iter()
        .map(|value| num_bigint::BigInt::from(*value))
        .collect();
    match dtype {
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
            let converted: Vec<u128> = bigints
                .iter()
                .map(|value| u128::try_from(value.clone()).unwrap_or(u128::MAX))
                .collect();
            let storage = match dtype {
                DType::Uint8 => {
                    NdArrayStorage::U8(converted.into_iter().map(|value| value as u8).collect())
                }
                DType::Uint16 => {
                    NdArrayStorage::U16(converted.into_iter().map(|value| value as u16).collect())
                }
                DType::Uint32 => {
                    NdArrayStorage::U32(converted.into_iter().map(|value| value as u32).collect())
                }
                _ => NdArrayStorage::U64(converted.into_iter().map(|value| value as u64).collect()),
            };
            NdArrayValue::from_storage(shape.to_vec(), storage)
        }
        _ => {
            let signed = to_signed(&bigints, 64)?;
            let storage = match dtype {
                DType::Int8 => NdArrayStorage::I8(signed.iter().map(|value| *value as i8).collect()),
                DType::Int16 => {
                    NdArrayStorage::I16(signed.iter().map(|value| *value as i16).collect())
                }
                DType::Int32 => {
                    NdArrayStorage::I32(signed.iter().map(|value| *value as i32).collect())
                }
                _ => NdArrayStorage::I64(signed.iter().map(|value| *value as i64).collect()),
            };
            NdArrayValue::from_storage(shape.to_vec(), storage)
        }
    }
}

/// Source `convert_element_type`.
pub fn convert_element_type(
    operand: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    operand.cast(dtype)
}

/// Source `bitcast_convert_type` for equal total bit widths.
pub fn bitcast_convert_type(
    operand: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let from_bits = dtype_bits(operand.dtype())?;
    let to_bits = dtype_bits(dtype)?;
    let total_bits = from_bits * operand.size() as u32;
    if !total_bits.is_multiple_of(to_bits) {
        return Err(NdArrayValueError::Message(format!(
            "bitcast_convert_type: cannot cast {} bytes of {} into {}",
            operand.size(),
            operand.dtype(),
            dtype
        )));
    }
    let mut shape = operand.shape().to_vec();
    if let Some(last) = shape.last_mut() {
        let last_bits = from_bits * (*last as u32);
        if last_bits.is_multiple_of(to_bits) {
            *last = (last_bits / to_bits) as usize;
        }
    }
    NdArrayValue::from_bytes(shape, dtype, &operand.to_bytes())
}

fn dtype_bits(dtype: DType) -> Result<u32, NdArrayValueError> {
    Ok(match dtype {
        DType::Bool => 1,
        DType::Int8 | DType::Uint8 => 8,
        DType::Int16 | DType::Uint16 => 16,
        DType::Int32 | DType::Uint32 => 32,
        DType::Int64 | DType::Uint64 => 64,
        DType::Float32 => 32,
        DType::Float64 => 64,
        DType::Complex64 => 64,
        DType::Complex128 => 128,
        other => return Err(NdArrayValueError::UnsupportedDtype(other)),
    })
}

/// Source `clamp`.
pub fn clamp(
    minimum: &NdArrayValue,
    operand: &NdArrayValue,
    maximum: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    operand
        .binary(minimum, BinOp::Maximum)?
        .binary(maximum, BinOp::Minimum)
}

// ---------------------------------------------------------------------------
// Shape, slicing and reduction references
// ---------------------------------------------------------------------------

/// Source `broadcast` (leading replication dimensions).
pub fn broadcast(operand: &NdArrayValue, sizes: &[usize]) -> Result<NdArrayValue, NdArrayValueError> {
    let mut reshape: Vec<isize> = vec![1; sizes.len()];
    reshape.extend(operand.shape().iter().map(|size| *size as isize));
    let expanded = operand.reshape(&reshape)?;
    let mut target: Vec<usize> = sizes.to_vec();
    target.extend(operand.shape());
    expanded.broadcast_to(&target)
}

/// Source `broadcast_in_dim`.
pub fn broadcast_in_dim(
    operand: &NdArrayValue,
    shape: &[usize],
    broadcast_dimensions: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    if broadcast_dimensions.len() != operand.ndim() {
        return Err(NdArrayValueError::Message(
            "broadcast_in_dim: broadcast_dimensions must match the operand rank".to_owned(),
        ));
    }
    let mut in_reshape = vec![1usize; shape.len()];
    for (index, dim) in broadcast_dimensions.iter().enumerate() {
        if *dim >= shape.len() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis: *dim,
                ndim: shape.len(),
            });
        }
        in_reshape[*dim] = operand.shape()[index];
    }
    let reshaped = operand.reshape(
        &in_reshape
            .iter()
            .map(|size| *size as isize)
            .collect::<Vec<_>>(),
    )?;
    reshaped.broadcast_to(shape)
}

/// Source `np.sum`.
pub fn sum(
    operand: &NdArrayValue,
    axes: Option<&[isize]>,
    keepdims: bool,
) -> Result<NdArrayValue, NdArrayValueError> {
    operand.sum(axes, keepdims)
}

/// Source `np.squeeze`.
pub fn squeeze(operand: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let shape: Vec<usize> = operand
        .shape()
        .iter()
        .copied()
        .filter(|size| *size != 1)
        .collect();
    operand.reshape(&shape.iter().map(|size| *size as isize).collect::<Vec<_>>())
}

/// Source `reshape` with optional dimension permutation first.
pub fn reshape(
    operand: &NdArrayValue,
    new_sizes: &[usize],
    dimensions: Option<&[usize]>,
) -> Result<NdArrayValue, NdArrayValueError> {
    let permuted = match dimensions {
        None => operand.clone(),
        Some(dimensions) => operand.transpose(Some(dimensions))?,
    };
    permuted.reshape(
        &new_sizes
            .iter()
            .map(|size| *size as isize)
            .collect::<Vec<_>>(),
    )
}

/// Source `pad` (edge padding plus interior dilation).
pub fn pad(
    operand: &NdArrayValue,
    padding_value: NdArrayScalar,
    padding_config: &[(i64, i64, i64)],
) -> Result<NdArrayValue, NdArrayValueError> {
    if padding_config.len() != operand.ndim() {
        return Err(NdArrayValueError::Message(
            "pad: padding_config must match the operand rank".to_owned(),
        ));
    }
    let mut out_shape = Vec::with_capacity(operand.ndim());
    for (dim, (lo, hi, interior)) in padding_config.iter().enumerate() {
        let lo_pos = (*lo).max(0) as usize;
        let hi_pos = (*hi).max(0) as usize;
        let interior = usize::try_from(*interior).unwrap_or(0);
        let size = operand.shape()[dim];
        out_shape.push(lo_pos + hi_pos + size + interior * size.saturating_sub(1));
    }
    let dtype = operand.dtype();
    let mut buffer = NdArrayValue::full(out_shape.clone(), padding_value)?.cast(dtype)?;
    let out_strides = row_major_strides(&out_shape);
    let in_strides = row_major_strides(operand.shape());
    // Place the operand at `lo_pos + coordinate * (1 + interior)`.
    let mut values = storage_nums(buffer.storage());
    let source_values = storage_nums(operand.storage());
    for (flat, source_value) in source_values.iter().enumerate() {
        let mut remainder = flat;
        let mut offset = 0usize;
        for dim in (0..operand.ndim()).rev() {
            let size = operand.shape()[dim];
            let coordinate = if size == 0 { 0 } else { remainder % size };
            remainder /= size.max(1);
            let (lo, _, interior) = padding_config[dim];
            let position =
                if lo > 0 { lo as usize } else { 0 } + coordinate * (1 + interior as usize);
            offset += position * out_strides[dim];
        }
        values[offset] = *source_value;
    }
    buffer = NdArrayValue::from_storage(out_shape.clone(), numeric_storage(&values, dtype))?;
    let _ = in_strides;
    // Trim negative edge padding.
    let mut ranges = Vec::with_capacity(operand.ndim());
    for (dim, (lo, hi, _)) in padding_config.iter().enumerate() {
        let start = if *lo < 0 { (-*lo) as usize } else { 0 };
        let stop = out_shape[dim] - if *hi < 0 { (-*hi) as usize } else { 0 };
        ranges.push((start, stop.min(out_shape[dim])));
    }
    buffer.slice_ranges(&ranges)
}

pub(super) fn storage_nums(storage: &NdArrayStorage) -> Vec<ndarray_host::Num> {
    ndarray_host::storage_to_nums(storage)
}

pub(super) fn numeric_storage(values: &[ndarray_host::Num], dtype: DType) -> NdArrayStorage {
    ndarray_host::nums_to_storage(values, dtype)
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    ndarray_host::row_major_strides(shape)
}

/// Source `rev`.
pub fn rev(operand: &NdArrayValue, dimensions: &[usize]) -> Result<NdArrayValue, NdArrayValueError> {
    operand.flip(dimensions)
}

/// Source `select`/`np.where`.
pub fn select(
    pred: &NdArrayValue,
    on_true: &NdArrayValue,
    on_false: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    where_select(pred, on_true, on_false)
}

/// Source `slice` with optional strides.
pub fn slice(
    operand: &NdArrayValue,
    start_indices: &[i64],
    limit_indices: &[i64],
    strides: Option<&[i64]>,
) -> Result<NdArrayValue, NdArrayValueError> {
    let strides: Vec<i64> = strides
        .map(|values| values.to_vec())
        .unwrap_or_else(|| vec![1; start_indices.len()]);
    if start_indices.len() != operand.ndim() || limit_indices.len() != operand.ndim() {
        return Err(NdArrayValueError::Message(
            "slice: index lists must match the operand rank".to_owned(),
        ));
    }
    if strides.iter().all(|stride| *stride == 1) {
        let ranges: Vec<(usize, usize)> = start_indices
            .iter()
            .zip(limit_indices.iter())
            .map(|(start, limit)| {
                Ok::<_, NdArrayValueError>((
                    usize::try_from(*start).map_err(|_| {
                        NdArrayValueError::Message("slice: negative start index".to_owned())
                    })?,
                    usize::try_from(*limit).map_err(|_| {
                        NdArrayValueError::Message("slice: negative limit index".to_owned())
                    })?,
                ))
            })
            .collect::<Result<_, _>>()?;
        return operand.slice_ranges(&ranges);
    }
    let mut out_shape = Vec::with_capacity(operand.ndim());
    for store in 0..operand.ndim() {
        let start = start_indices[store];
        let limit = limit_indices[store];
        let stride = strides[store];
        if stride <= 0 {
            return Err(NdArrayValueError::Message(
                "slice: only positive strides are supported".to_owned(),
            ));
        }
        let start = usize::try_from(start)
            .map_err(|_| NdArrayValueError::Message("slice: negative start index".to_owned()))?;
        let limit = usize::try_from(limit)
            .map_err(|_| NdArrayValueError::Message("slice: negative limit index".to_owned()))?;
        let stride = stride as usize;
        out_shape.push(limit.saturating_sub(start).div_ceil(stride));
    }
    let out_size: usize = out_shape.iter().product();
    let in_strides = row_major_strides(operand.shape());
    let mut indices = Vec::with_capacity(out_size);
    for flat in 0..out_size {
        let mut remainder = flat;
        let mut offset = 0usize;
        for dim in (0..out_shape.len()).rev() {
            let size = out_shape[dim];
            let coordinate = if size == 0 { 0 } else { remainder % size };
            remainder /= size.max(1);
            let start = start_indices[dim] as usize;
            let stride = strides[dim] as usize;
            offset += (start + coordinate * stride) * in_strides[dim];
        }
        indices.push(offset);
    }
    let storage = ndarray_host::gather_storage(operand.storage(), &indices);
    NdArrayValue::from_storage(out_shape, storage)
}

/// Source `dynamic_slice`.
pub fn dynamic_slice(
    operand: &NdArrayValue,
    start_indices: &[i64],
    slice_sizes: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let mut ranges = Vec::with_capacity(operand.ndim());
    for (dim, (start, size)) in start_indices.iter().zip(slice_sizes.iter()).enumerate() {
        let dim_len = operand.shape()[dim];
        let adjusted = if *start < 0 {
            start + dim_len as i64
        } else {
            *start
        };
        let start = usize::try_from(adjusted).map_err(|_| {
            NdArrayValueError::Message("dynamic_slice: negative start index".to_owned())
        })?;
        let stop = (start + size).min(dim_len);
        let start = start.min(dim_len);
        ranges.push((start, stop));
    }
    let section = operand.slice_ranges(&ranges)?;
    let mut pads = Vec::with_capacity(section.ndim());
    for (size, section_size) in slice_sizes.iter().zip(section.shape().iter()) {
        pads.push((0usize, size - section_size));
    }
    section.pad(&pads, &NdArrayScalar::F64(0.0))
}

/// Source `dynamic_update_slice`.
pub fn dynamic_update_slice(
    operand: &NdArrayValue,
    update: &NdArrayValue,
    start_indices: &[i64],
) -> Result<NdArrayValue, NdArrayValueError> {
    let starts: Vec<usize> = start_indices
        .iter()
        .enumerate()
        .map(|(dim, start)| {
            let adjusted = if *start < 0 {
                start + operand.shape()[dim] as i64
            } else {
                *start
            };
            usize::try_from(adjusted).map_err(|_| {
                NdArrayValueError::Message("dynamic_update_slice: negative start index".to_owned())
            })
        })
        .collect::<Result<_, _>>()?;
    operand.dynamic_update_slice(update, &starts)
}

/// Source `np.transpose`.
pub fn transpose(operand: &NdArrayValue, axes: Option<&[usize]>) -> Result<NdArrayValue, NdArrayValueError> {
    operand.transpose(axes)
}

/// The reduction computations used by `lax.reduce`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReduceComputation {
    Add,
    Mul,
    Max,
    Min,
    And,
    Or,
    Xor,
}

/// Source `reduce`.
pub fn reduce(
    operand: &NdArrayValue,
    init_value: NdArrayScalar,
    computation: ReduceComputation,
    dimensions: &[isize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let reduced = match computation {
        ReduceComputation::Add => operand.sum(Some(dimensions), false)?,
        ReduceComputation::Mul => operand.prod(Some(dimensions), false)?,
        ReduceComputation::Max => operand.max(Some(dimensions), false)?,
        ReduceComputation::Min => operand.min(Some(dimensions), false)?,
        ReduceComputation::And => operand.all(Some(dimensions), false)?,
        ReduceComputation::Or => operand.any(Some(dimensions), false)?,
        ReduceComputation::Xor => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "reduce:xor",
                dtype: operand.dtype(),
            });
        }
    };
    let init = NdArrayValue::scalar(init_value)?;
    let combined = match computation {
        ReduceComputation::Add => reduced.binary(&init, BinOp::Add)?,
        ReduceComputation::Mul => reduced.binary(&init, BinOp::Multiply)?,
        ReduceComputation::Max => reduced.binary(&init, BinOp::Maximum)?,
        ReduceComputation::Min => reduced.binary(&init, BinOp::Minimum)?,
        ReduceComputation::And => reduced.binary(&init, BinOp::LogicalAnd)?,
        ReduceComputation::Or => reduced.binary(&init, BinOp::LogicalOr)?,
        ReduceComputation::Xor => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "reduce:xor",
                dtype: operand.dtype(),
            });
        }
    };
    combined.cast(operand.dtype())
}

/// Source `sort`.
pub fn sort(operand: &NdArrayValue, axis: isize) -> Result<NdArrayValue, NdArrayValueError> {
    let keys = argsort(operand, axis)?;
    gather_along_axis(operand, &keys, axis)
}

/// Source `np.argsort` along one axis (ascending, stable).
pub fn argsort(operand: &NdArrayValue, axis: isize) -> Result<NdArrayValue, NdArrayValueError> {
    let rank = operand.ndim() as isize;
    let axis = if axis < 0 { rank + axis } else { axis };
    if axis < 0 || axis >= rank {
        return Err(NdArrayValueError::AxisOutOfBounds {
            axis: axis as usize,
            ndim: operand.ndim(),
        });
    }
    let axis = axis as usize;
    let axis_size = operand.shape()[axis];
    let inner: usize = operand.shape()[axis + 1..].iter().product();
    let outer: usize = operand.shape()[..axis].iter().product();
    let values = storage_nums(operand.storage());
    let mut indices = vec![0i64; values.len()];
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * axis_size * inner + inner_index;
            let mut order: Vec<usize> = (0..axis_size).collect();
            order.sort_by(|left, right| {
                let left_value = values[base + left * inner];
                let right_value = values[base + right * inner];
                compare_nums(left_value, right_value, operand.dtype())
            });
            for (position, value) in order.into_iter().enumerate() {
                indices[base + position * inner] = value as i64;
            }
        }
    }
    let shape = operand.shape().to_vec();
    NdArrayValue::from_storage(
        shape,
        numeric_storage(
            &indices
                .into_iter()
                .map(|value| num_i(value as i128))
                .collect::<Vec<_>>(),
            DType::Int64,
        ),
    )
}

fn num_i(value: i128) -> ndarray_host::Num {
    ndarray_host::Num::I(value)
}

fn compare_nums(left: Num, right: Num, dtype: DType) -> std::cmp::Ordering {
    match (left, right) {
        (Num::F(a), Num::F(b)) => match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => a.total_cmp(&b),
        },
        _ => ndarray_host::num_ordering(left, right, dtype)
            .unwrap_or(std::cmp::Ordering::Equal),
    }
}

pub(super) fn gather_along_axis(
    operand: &NdArrayValue,
    indices: &NdArrayValue,
    axis: isize,
) -> Result<NdArrayValue, NdArrayValueError> {
    let rank = operand.ndim() as isize;
    let axis = if axis < 0 { rank + axis } else { axis } as usize;
    let axis_size = indices.shape()[axis];
    let source_axis_size = operand.shape()[axis];
    let inner: usize = operand.shape()[axis + 1..].iter().product();
    let outer: usize = operand.shape()[..axis].iter().product();
    let values = storage_nums(operand.storage());
    let index_values = match indices.storage() {
        NdArrayStorage::I64(values) => values.clone(),
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "gather_along_axis",
                dtype: other.dtype(),
            });
        }
    };
    let mut out = Vec::with_capacity(values.len());
    for outer_index in 0..outer {
        for position in 0..axis_size {
            for inner_index in 0..inner {
                let base = outer_index * axis_size * inner + position * inner + inner_index;
                let taken = index_values[base];
                if taken < 0 || taken as usize >= source_axis_size {
                    return Err(NdArrayValueError::Message(format!(
                        "gather index {taken} is out of bounds for axis of size {source_axis_size}"
                    )));
                }
                let source =
                    outer_index * source_axis_size * inner + taken as usize * inner + inner_index;
                out.push(values[source]);
            }
        }
    }
    let shape = indices.shape().to_vec();
    NdArrayValue::from_storage(shape, numeric_storage(&out, operand.dtype()))
}

/// Source `sort_key_val`.
pub fn sort_key_val(
    keys: &NdArrayValue,
    values: &NdArrayValue,
    dimension: isize,
) -> Result<(NdArrayValue, NdArrayValue), NdArrayValueError> {
    let order = argsort(keys, dimension)?;
    Ok((
        gather_along_axis(keys, &order, dimension)?,
        gather_along_axis(values, &order, dimension)?,
    ))
}

