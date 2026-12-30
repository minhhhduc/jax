use super::*;

pub(super) fn fast_dot_general(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    dimension_numbers: &reference::DotDimensionNumbers,
) -> Option<Result<NdArrayValue, CoreIrError>> {
    use crate::_src::ndarray_host::NdArrayStorage;
    let dtype = lhs.dtype();
    if dtype != rhs.dtype() || !matches!(dtype, DType::Float32 | DType::Float64) {
        return None;
    }
    let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers;
    if lhs_contract.len() != 1 || rhs_contract.len() != 1 || lhs_batch.len() != rhs_batch.len() {
        return None;
    }
    let b = lhs_batch.len();
    if lhs.ndim() != b + 2 || rhs.ndim() != b + 2 {
        return None;
    }
    if !(0..b).all(|i| {
        lhs_batch[i] == i && rhs_batch[i] == i && lhs.shape()[i] == rhs.shape()[i]
    }) {
        return None;
    }
    if lhs_contract[0] != b + 1 || rhs_contract[0] != b {
        return None;
    }
    let m = lhs.shape()[b];
    let k = lhs.shape()[b + 1];
    let n = rhs.shape()[b + 1];
    if rhs.shape()[b] != k {
        return None;
    }
    if b == 0 {
        return Some(lhs.matmul(rhs).map_err(host_error));
    }
    let batch_count: usize = lhs.shape()[..b].iter().product();
    let mut out_shape = lhs.shape()[..b].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    let lhs_stride = m * k;
    let rhs_stride = k * n;
    let out_stride = m * n;
    let storage = match (lhs.storage(), rhs.storage()) {
        (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) => {
            if batch_count == 0 || m == 0 || n == 0 {
                NdArrayStorage::F64(Vec::new())
            } else if k == 0 {
                NdArrayStorage::F64(vec![0.0; batch_count * out_stride])
            } else {
                let mut out = Vec::with_capacity(batch_count * out_stride);
                for batch in 0..batch_count {
                    let a = &lv[batch * lhs_stride..(batch + 1) * lhs_stride];
                    let b_mat = &rv[batch * rhs_stride..(batch + 1) * rhs_stride];
                    out.extend_from_slice(&crate::_src::linalg_adapter::matmul(a, m, k, b_mat, n));
                }
                NdArrayStorage::F64(out)
            }
        }
        (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) => {
            if batch_count == 0 || m == 0 || n == 0 {
                NdArrayStorage::F32(Vec::new())
            } else if k == 0 {
                NdArrayStorage::F32(vec![0.0; batch_count * out_stride])
            } else {
                let mut out = Vec::with_capacity(batch_count * out_stride);
                for batch in 0..batch_count {
                    let a = &lv[batch * lhs_stride..(batch + 1) * lhs_stride];
                    let b_mat = &rv[batch * rhs_stride..(batch + 1) * rhs_stride];
                    out.extend(crate::_src::linalg_adapter::matmul_f32(a, m, k, b_mat, n));
                }
                NdArrayStorage::F32(out)
            }
        }
        _ => return None,
    };
    Some(NdArrayValue::from_storage(out_shape, storage).map_err(host_error))
}

pub(super) fn host_iota(shape: &[BigInt], dtype: DType, dimension: BigInt) -> Result<NdArrayValue, CoreIrError> {
    use crate::_src::ndarray_host::NdArrayStorage;
    let shape: Vec<usize> = shape
        .iter()
        .map(|dim| to_usize(dim, "iota shape dimension"))
        .collect::<Result<_, _>>()?;
    let dimension = to_usize(&dimension, "iota dimension")?;
    if dimension >= shape.len() {
        return Err(invalid_parameter(format!(
            "iota dimension {dimension} is out of bounds for rank {}",
            shape.len()
        )));
    }
    let size: usize = shape.iter().product();
    let strides = crate::_src::ndarray_host::row_major_strides(&shape);
    let dim_stride = *strides.get(dimension).unwrap_or(&0);
    let dim_len = shape[dimension].max(1);
    let coord_at = |flat: usize| -> usize {
        if dim_stride == 0 {
            0
        } else {
            (flat / dim_stride) % dim_len
        }
    };
    let storage = match dtype {
        DType::Int32 => NdArrayStorage::I32((0..size).map(|flat| coord_at(flat) as i32).collect()),
        DType::Int64 => NdArrayStorage::I64((0..size).map(|flat| coord_at(flat) as i64).collect()),
        DType::Uint32 => NdArrayStorage::U32((0..size).map(|flat| coord_at(flat) as u32).collect()),
        DType::Uint64 => NdArrayStorage::U64((0..size).map(|flat| coord_at(flat) as u64).collect()),
        DType::Float32 => NdArrayStorage::F32((0..size).map(|flat| coord_at(flat) as f32).collect()),
        DType::Float64 => NdArrayStorage::F64((0..size).map(|flat| coord_at(flat) as f64).collect()),
        _ => {
            let values: Vec<crate::_src::ndarray_host::Num> = (0..size)
                .map(|flat| crate::_src::ndarray_host::Num::I(coord_at(flat) as i128))
                .collect();
            crate::_src::ndarray_host::nums_to_storage(&values, dtype)
        }
    };
    NdArrayValue::from_storage(shape, storage).map_err(host_error)
}

pub(super) fn host_select(which: &NdArrayValue, cases: &[NdArrayValue]) -> Result<NdArrayValue, CoreIrError> {
    if cases.is_empty() {
        return Err(type_error("select requires at least one case"));
    }
    let bool_predicate = which.dtype() == DType::Bool;
    if bool_predicate {
        if cases.len() > 2 {
            return Err(type_error(
                "select with boolean `which` cannot have > 2 cases.",
            ));
        }
        if cases.len() == 2 {
            return NdArrayValue::where_select(which, &cases[1], &cases[0]).map_err(host_error);
        }
        return Ok(cases[0].clone());
    }
    let predicate = which.cast(DType::Int64).map_err(host_error)?;
    let last = cases.len() - 1;
    let mut result = cases[last].clone();
    for (index, case) in cases.iter().enumerate().take(last) {
        let cmp = if index == 0 {
            BinOp::LessEqual
        } else {
            BinOp::Equal
        };
        let selected = predicate
            .binary(
                &NdArrayValue::scalar(NdArrayScalar::I64(index as i64)).map_err(host_error)?,
                cmp,
            )
            .map_err(host_error)?;
        result = NdArrayValue::where_select(&selected, case, &result).map_err(host_error)?;
    }
    Ok(result)
}

/// Shape of a host-array or traced value (binding helper for the public `lax` API).

pub(super) fn host_sort(
    arrays: &[NdArrayValue],
    axis: usize,
    num_keys: usize,
) -> Result<Vec<NdArrayValue>, CoreIrError> {
    let shape = arrays[0].shape().to_vec();
    let rank = shape.len();
    let axis_len = shape[axis];
    let size: usize = shape.iter().product();
    let rest = size.checked_div(axis_len).unwrap_or(0);

    if rest == 0 {
        // Nothing to sort (an empty lane); return the inputs unchanged.
        return Ok(arrays.to_vec());
    }
    let mut order: Vec<usize> = vec![axis];
    order.extend((0..rank).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }

    let fronts: Vec<NdArrayValue> = arrays
        .iter()
        .map(|array| {
            array
                .transpose(Some(&order))
                .and_then(|transposed| transposed.reshape(&[axis_len as isize, rest as isize]))
                .map_err(host_error)
        })
        .collect::<Result<_, _>>()?;
    let values: Vec<Vec<crate::_src::ndarray_host::Num>> = fronts
        .iter()
        .map(|front| crate::_src::ndarray_host::storage_to_nums(front.storage()))
        .collect();

    let mut lane_indices: Vec<Vec<i64>> = Vec::with_capacity(rest);
    for lane in 0..rest {
        let mut indices: Vec<usize> = (0..axis_len).collect();
        indices.sort_by(|&left, &right| {
            for key_values in values.iter().take(num_keys) {
                let ordering = crate::_src::ndarray_host::num_compare(
                    key_values[left * rest + lane],
                    key_values[right * rest + lane],
                );
                if ordering != std::cmp::Ordering::Equal {
                    return ordering;
                }
            }
            std::cmp::Ordering::Equal
        });
        lane_indices.push(indices.into_iter().map(|index| index as i64).collect());
    }

    let mut restored = Vec::with_capacity(fronts.len());
    let mut restored_shape = vec![axis_len];
    restored_shape.extend(
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != axis)
            .map(|(_, &dim)| dim),
    );
    for front in fronts {
        let mut columns = Vec::with_capacity(rest);
        for (lane, indices) in lane_indices.iter().enumerate() {
            let column = front.take(&[lane as i64], 1).map_err(host_error)?;
            columns.push(column.take(indices, 0).map_err(host_error)?);
        }
        let sorted = NdArrayValue::concatenate(&columns, 1).map_err(host_error)?;
        let dims: Vec<isize> = restored_shape.iter().map(|&dim| dim as isize).collect();
        restored.push(
            sorted
                .reshape(&dims)
                .and_then(|reshaped| reshaped.transpose(Some(&inverse)))
                .map_err(host_error)?,
        );
    }
    Ok(restored)
}

/// Host `lax.gather` (empty operand/start batching dims).
pub(super) fn host_gather(
    operand: &NdArrayValue,
    indices: &NdArrayValue,
    numbers: &crate::_src::lax::lax::GatherDimensionNumbers,
    slice_sizes: &[usize],
    mode: &str,
    fill_value: Option<&NdArrayValue>,
) -> Result<NdArrayValue, CoreIrError> {
    if !numbers.operand_batching_dims.is_empty() {
        return Err(type_error(
            "gather with operand_batching_dims is not implemented by the host provider",
        ));
    }
    if !matches!(mode, "promise_in_bounds" | "clip" | "fill") {
        return Err(type_error(format!(
            "gather mode {mode:?} is not implemented by the host provider"
        )));
    }
    let operand_shape = operand.shape().to_vec();
    let operand_rank = operand_shape.len();
    let index_shape = indices.shape().to_vec();
    if index_shape.is_empty() {
        return Err(type_error("gather indices must have rank >= 1"));
    }
    let index_vector_dim = index_shape.len() - 1;
    let k = index_shape[index_vector_dim];
    if k != numbers.start_index_map.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Gather op start_index_map length must match the index vector dimension",
        )));
    }
    if slice_sizes.len() != operand_rank {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Gather op must have one slice size for every input dimension",
        )));
    }
    if numbers
        .start_index_map
        .iter()
        .any(|&dim| dim >= operand_rank)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Invalid start_index_map entry",
        )));
    }
    for &dim in &numbers.collapsed_slice_dims {
        if dim >= operand_rank || slice_sizes[dim] != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "Gather op can only collapse slice dims with bound 1",
            )));
        }
    }
    let index_space = &index_shape[..index_vector_dim];
    let index_count: usize = index_space.iter().product();
    let index_space_strides = crate::_src::ndarray_host::row_major_strides(index_space);
    let operand_strides = crate::_src::ndarray_host::row_major_strides(&operand_shape);

    // Output shape and the offset mapping, mirroring `_gather_shape_computation`.
    let output_rank = numbers.offset_dims.len() + index_space.len();
    let mut output_shape = Vec::with_capacity(output_rank);
    // For each output position: `Some(offset_index)` for an offset dim, else the
    // index-space position it consumes.
    let mut offset_positions: Vec<(usize, usize)> = Vec::new();
    let mut index_positions: Vec<(usize, usize)> = Vec::new();
    let batching = &numbers.operand_batching_dims;
    let offset_operand_dims: Vec<usize> = (0..operand_rank)
        .filter(|dim| !numbers.collapsed_slice_dims.contains(dim) && !batching.contains(dim))
        .collect();
    let mut next_index_dim = 0usize;
    let mut next_offset = 0usize;
    for position in 0..output_rank {
        if numbers.offset_dims.contains(&position) {
            let operand_dim = *offset_operand_dims.get(next_offset).ok_or_else(|| {
                type_error("gather offset_dims exceed the sliced operand rank")
            })?;
            output_shape.push(slice_sizes[operand_dim]);
            offset_positions.push((position, next_offset));
            next_offset += 1;
        } else {
            output_shape.push(index_space[next_index_dim]);
            index_positions.push((position, next_index_dim));
            next_index_dim += 1;
        }
    }
    let output_strides = crate::_src::ndarray_host::row_major_strides(&output_shape);
    let output_size: usize = output_shape.iter().product();

    let operand_values = crate::_src::ndarray_host::storage_to_nums(operand.storage());
    let index_values: Vec<i128> = crate::_src::ndarray_host::storage_to_nums(indices.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_i128)
        .collect();
    let fill_num = fill_value
        .and_then(|array| {
            crate::_src::ndarray_host::storage_to_nums(array.storage())
                .first()
                .copied()
        })
        .or_else(|| match operand.dtype() {
            DType::Bool => Some(crate::_src::ndarray_host::Num::I(0)),
            DType::Float32 | DType::Float64 => Some(crate::_src::ndarray_host::Num::F(0.0)),
            DType::Complex64 | DType::Complex128 => {
                Some(crate::_src::ndarray_host::Num::C(0.0, 0.0))
            }
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
                Some(crate::_src::ndarray_host::Num::U(0))
            }
            _ => Some(crate::_src::ndarray_host::Num::I(0)),
        });

    // Slice extents in output order.
    let slice_extents: Vec<usize> = offset_operand_dims
        .iter()
        .map(|&dim| slice_sizes[dim])
        .collect();
    let slice_strides = crate::_src::ndarray_host::row_major_strides(&slice_extents);
    let slice_size: usize = slice_extents.iter().product();

    let mut output = vec![fill_num.expect("fill default"); output_size];
    let mut index_coords = vec![0usize; index_space.len()];
    let mut offset_coords = vec![0usize; slice_extents.len()];
    let mut base = vec![0i128; operand_rank];
    for index_flat in 0..index_count {
        let mut remainder = index_flat;
        for dim in 0..index_space.len() {
            let stride = index_space_strides[dim];
            index_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
            remainder %= stride.max(1);
        }
        base.fill(0);
        let mut skip = false;
        for (position, &operand_dim) in numbers.start_index_map.iter().enumerate() {
            let value = index_values[index_flat * k + position];
            let limit = operand_shape[operand_dim] as i128;
            let slice = slice_sizes[operand_dim] as i128;
            let value = match mode {
                "clip" => value.clamp(0, (limit - slice).max(0)),
                _ => value,
            };
            if mode != "promise_in_bounds" && (value < 0 || value + slice > limit) {
                if mode == "fill" {
                    skip = true;
                    break;
                }
                return Err(type_error(format!(
                    "gather index {value} is out of bounds for operand dimension {operand_dim}"
                )));
            }
            if value < 0 || value + slice > limit {
                return Err(type_error(format!(
                    "gather index {value} is out of bounds for operand dimension {operand_dim}                      (promise_in_bounds)"
                )));
            }
            base[operand_dim] = value;
        }
        if skip {
            continue;
        }
        // Every start index contributes its base coordinate, including
        // collapsed dims (which take no offset).
        let mut base_operand_flat = 0usize;
        for (operand_dim, &coordinate) in base.iter().enumerate() {
            base_operand_flat += coordinate as usize * operand_strides[operand_dim];
        }
        let mut base_output_flat = 0usize;
        for &(position, index_dim) in &index_positions {
            base_output_flat += index_coords[index_dim] * output_strides[position];
        }
        for slice_flat in 0..slice_size {
            let mut remainder = slice_flat;
            for dim in 0..slice_extents.len() {
                let stride = slice_strides[dim];
                offset_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                remainder %= stride.max(1);
            }
            let mut operand_flat = base_operand_flat;
            for (offset_index, &operand_dim) in offset_operand_dims.iter().enumerate() {
                operand_flat += offset_coords[offset_index] * operand_strides[operand_dim];
            }
            let mut output_flat = base_output_flat;
            for &(position, offset_index) in &offset_positions {
                output_flat += offset_coords[offset_index] * output_strides[position];
            }
            output[output_flat] = operand_values[operand_flat];
        }
    }

    NdArrayValue::from_storage(
        output_shape,
        crate::_src::ndarray_host::nums_to_storage(&output, operand.dtype()),
    )
    .map_err(host_error)
}

fn num_add(
    left: crate::_src::ndarray_host::Num,
    right: crate::_src::ndarray_host::Num,
) -> crate::_src::ndarray_host::Num {
    use crate::_src::ndarray_host::Num;
    match (left, right) {
        (Num::F(a), Num::F(b)) => Num::F(a + b),
        (Num::C(ar, ai), Num::C(br, bi)) => Num::C(ar + br, ai + bi),
        (Num::U(a), Num::U(b)) => Num::U(a.wrapping_add(b)),
        (Num::U(a), Num::I(b)) => Num::I((a as i128).wrapping_add(b)),
        (Num::I(a), Num::U(b)) => Num::I(a.wrapping_add(b as i128)),
        (Num::I(a), Num::I(b)) => Num::I(a.wrapping_add(b)),
        (a, b) => Num::F(
            crate::_src::ndarray_host::num_to_f64(a) + crate::_src::ndarray_host::num_to_f64(b),
        ),
    }
}

fn num_mul(
    left: crate::_src::ndarray_host::Num,
    right: crate::_src::ndarray_host::Num,
) -> crate::_src::ndarray_host::Num {
    use crate::_src::ndarray_host::Num;
    match (left, right) {
        (Num::F(a), Num::F(b)) => Num::F(a * b),
        (Num::C(ar, ai), Num::C(br, bi)) => Num::C(ar * br - ai * bi, ar * bi + ai * br),
        (Num::U(a), Num::U(b)) => Num::U(a.wrapping_mul(b)),
        (Num::U(a), Num::I(b)) => Num::I((a as i128).wrapping_mul(b)),
        (Num::I(a), Num::U(b)) => Num::I(a.wrapping_mul(b as i128)),
        (Num::I(a), Num::I(b)) => Num::I(a.wrapping_mul(b)),
        (a, b) => Num::F(
            crate::_src::ndarray_host::num_to_f64(a) * crate::_src::ndarray_host::num_to_f64(b),
        ),
    }
}

/// Host `lax.scatter*` for update/add/mul with empty batching dims.
pub(super) fn host_scatter(
    operand: &NdArrayValue,
    indices: &NdArrayValue,
    updates: &NdArrayValue,
    numbers: &crate::_src::lax::lax::ScatterDimensionNumbers,
    combine: &str,
    mode: &str,
) -> Result<NdArrayValue, CoreIrError> {
    use crate::_src::ndarray_host::{num_to_i128, nums_to_storage, storage_to_nums};
    if !numbers.operand_batching_dims.is_empty() {
        return Err(type_error(
            "scatter with operand_batching_dims is not implemented by the host provider",
        ));
    }
    if !matches!(mode, "promise_in_bounds" | "clip" | "fill" | "drop") {
        return Err(type_error(format!(
            "scatter mode {mode:?} is not implemented by the host provider"
        )));
    }
    if !matches!(combine, "update" | "add" | "mul") {
        return Err(type_error(format!(
            "scatter combine {combine:?} is not implemented by the host provider"
        )));
    }
    let operand_shape = operand.shape().to_vec();
    let operand_rank = operand_shape.len();
    let index_shape = indices.shape().to_vec();
    if index_shape.is_empty() {
        return Err(type_error("scatter indices must have rank >= 1"));
    }
    let index_vector_dim = index_shape.len() - 1;
    let k = index_shape[index_vector_dim];
    if k != numbers.scatter_dims_to_operand_dims.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "scatter scatter_dims_to_operand_dims length must match the index vector",
        )));
    }
    let index_space = &index_shape[..index_vector_dim];
    let index_count: usize = index_space.iter().product();
    let index_space_strides = crate::_src::ndarray_host::row_major_strides(index_space);

    let window_operand_dims: Vec<usize> = (0..operand_rank)
        .filter(|dim| !numbers.inserted_window_dims.contains(dim))
        .collect();
    let window_extents: Vec<usize> = window_operand_dims
        .iter()
        .map(|&dim| operand_shape[dim])
        .collect();
    let window_rank = window_extents.len();
    let updates_shape = updates.shape().to_vec();
    if updates_shape.len() != index_space.len() + window_rank {
        return Err(type_error(
            "scatter updates rank must equal the index space rank plus the window rank",
        ));
    }
    // Decode the updates layout: window dims hold window coordinates, the rest
    // hold index-space coordinates in order.
    let mut updates_is_window = vec![false; updates_shape.len()];
    for &position in &numbers.update_window_dims {
        if position >= updates_shape.len() {
            return Err(type_error("scatter update_window_dims out of range"));
        }
        updates_is_window[position] = true;
    }
    let mut index_positions = Vec::new();
    let mut window_positions = Vec::new();
    let mut next_index = 0usize;
    let mut next_window = 0usize;
    for (position, &is_window) in updates_is_window.iter().enumerate() {
        if is_window {
            if next_window >= window_rank {
                return Err(type_error("scatter has too many update window dims"));
            }
            if updates_shape[position] != window_extents[next_window] {
                return Err(type_error(
                    "scatter window dimension size must match the operand dimension",
                ));
            }
            window_positions.push(position);
            next_window += 1;
        } else {
            if next_index >= index_space.len() || updates_shape[position] != index_space[next_index]
            {
                return Err(type_error(
                    "scatter non-window update dims must match the index space",
                ));
            }
            index_positions.push(position);
            next_index += 1;
        }
    }
    let updates_strides = crate::_src::ndarray_host::row_major_strides(&updates_shape);
    let operand_strides = crate::_src::ndarray_host::row_major_strides(&operand_shape);
    let window_strides = crate::_src::ndarray_host::row_major_strides(&window_extents);
    let window_size: usize = window_extents.iter().product();
    let operand_values = storage_to_nums(operand.storage());
    let index_values: Vec<i128> = storage_to_nums(indices.storage())
        .into_iter()
        .map(num_to_i128)
        .collect();
    let update_values = storage_to_nums(updates.storage());
    let mut output = operand_values;
    let mut is_window_operand = vec![false; operand_rank];
    for &operand_dim in &window_operand_dims {
        is_window_operand[operand_dim] = true;
    }
    let mut index_coords = vec![0usize; index_space.len()];
    let mut window_coords = vec![0usize; window_rank];
    let mut base = vec![0i128; operand_rank];

    for index_flat in 0..index_count {
        let mut remainder = index_flat;
        for dim in 0..index_space.len() {
            let stride = index_space_strides[dim];
            index_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
            remainder %= stride.max(1);
        }
        base.fill(0);
        let mut skip = false;
        for (position, &operand_dim) in numbers.scatter_dims_to_operand_dims.iter().enumerate() {
            if operand_dim >= operand_rank {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "Invalid scatter_dims_to_operand_dims entry",
                )));
            }
            let value = index_values[index_flat * k + position];
            let inserted = numbers.inserted_window_dims.contains(&operand_dim);
            let extent = if inserted {
                1
            } else {
                operand_shape[operand_dim]
            };
            let limit = operand_shape[operand_dim] as i128;
            let value = match mode {
                "clip" => value.clamp(0, (limit - extent as i128).max(0)),
                "fill" | "drop" => value,
                _ => value,
            };
            if value < 0 || value + extent as i128 > limit {
                match mode {
                    "fill" | "drop" => {
                        skip = true;
                        break;
                    }
                    "clip" => {}
                    _ => {
                        return Err(type_error(format!(
                            "scatter index {value} is out of bounds for operand dimension \
                             {operand_dim}"
                        )));
                    }
                }
            }
            if value < 0 || value + extent as i128 > limit {
                return Err(type_error(format!(
                    "scatter index {value} is out of bounds for operand dimension {operand_dim}"
                )));
            }
            base[operand_dim] = value;
        }
        if skip {
            continue;
        }
        let mut base_operand_flat = 0usize;
        for (operand_dim, &start) in base.iter().enumerate() {
            if !is_window_operand[operand_dim] {
                base_operand_flat += start as usize * operand_strides[operand_dim];
            }
        }
        let mut base_updates_flat = 0usize;
        for (index_dim, &updates_dim) in index_positions.iter().enumerate() {
            base_updates_flat += index_coords[index_dim] * updates_strides[updates_dim];
        }
        for window_flat in 0..window_size {
            let mut remainder = window_flat;
            for dim in 0..window_rank {
                let stride = window_strides[dim];
                window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                remainder %= stride.max(1);
            }
            let mut operand_flat = base_operand_flat;
            for (window_index, &operand_dim) in window_operand_dims.iter().enumerate() {
                operand_flat += window_coords[window_index] * operand_strides[operand_dim];
            }
            let mut updates_flat = base_updates_flat;
            for (window_dim, &updates_dim) in window_positions.iter().enumerate() {
                updates_flat += window_coords[window_dim] * updates_strides[updates_dim];
            }
            let update = update_values[updates_flat];
            output[operand_flat] = match combine {
                "add" => num_add(output[operand_flat], update),
                "mul" => num_mul(output[operand_flat], update),
                _ => update,
            };
        }
    }

    NdArrayValue::from_storage(operand_shape, nums_to_storage(&output, operand.dtype()))
        .map_err(host_error)
}

/// Evaluate a closed jaxpr over host arrays with the host provider.
pub(super) fn eval_host_jaxpr(
    jaxpr: &crate::_src::core::Jaxpr,
    values: &[NdArrayValue],
) -> Result<Vec<NdArrayValue>, CoreIrError> {
    let consts = jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    let args: Vec<CoreIrValue> = values
        .iter()
        .cloned()
        .map(|array| Arc::new(array) as CoreIrValue)
        .collect();
    let mut provider = NdArrayEvalProvider;
    let outs = crate::_src::core::eval_jaxpr(jaxpr, &consts, &args, false, &mut provider)
        .map_err(|error| match error {
            crate::_src::core::JaxprError::Core(error) => error,
            other => type_error(other.to_string()),
        })?;
    outs.into_iter()
        .map(|value| {
            (&*value as &dyn std::any::Any)
                .downcast_ref::<NdArrayValue>()
                .cloned()
                .ok_or_else(|| type_error("control-flow jaxpr returned a non-host array"))
        })
        .collect()
}

/// Monoid identity scalar for `lax.reduce_window_sum/max/min` (`lax._zero`,
/// `lax._get_max_identity`, `lax._get_min_identity`).
pub(super) fn monoid_identity(dtype: DType, op: BinOp) -> Result<NdArrayValue, CoreIrError> {
    use crate::_src::ndarray_host::{nums_to_storage, Num};
    let integer = matches!(
        dtype,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
    );
    let unsigned = matches!(
        dtype,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64
    );
    let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
    let value = match op {
        BinOp::Add => {
            if complex {
                Num::C(0.0, 0.0)
            } else if unsigned {
                Num::U(0)
            } else if integer {
                Num::I(0)
            } else {
                Num::F(0.0)
            }
        }
        BinOp::Maximum => {
            if unsigned {
                Num::U(0)
            } else if integer {
                Num::I(i64::MIN as i128)
            } else {
                Num::F(f64::NEG_INFINITY)
            }
        }
        BinOp::Minimum => {
            if unsigned {
                Num::U(u128::from(u64::MAX))
            } else if integer {
                Num::I(i64::MAX as i128)
            } else {
                Num::F(f64::INFINITY)
            }
        }
        other => {
            return Err(type_error(format!(
                "windowed reduction has no identity for {}",
                other.name()
            )))
        }
    };
    NdArrayValue::from_storage(Vec::new(), nums_to_storage(&[value], dtype)).map_err(host_error)
}

/// Reducer used by the host windowed reduction.
pub(super) enum WindowReducer<'a> {
    /// Fold the reducer jaxpr over each window (`lax.reduce_window`).
    Jaxpr(&'a crate::_src::core::Jaxpr),
    /// Fold a monoid primitive (`add`/`max`/`min`) over each window.
    Monoid(BinOp),
}

/// Identity scalar for the fixed reduction primitives (`lax._zero`,
/// `lax._get_max_identity`, `lax._get_min_identity`, `lax._one`).
pub(super) fn host_reduce_bitwise(
    operand: &NdArrayValue,
    computation: reference::ReduceComputation,
    axes: &[isize],
) -> Result<NdArrayValue, CoreIrError> {
    use crate::_src::ndarray_host::{NdArrayStorage, row_major_strides};
    let in_shape = operand.shape();
    let rank = in_shape.len();
    let mut reduced = vec![false; rank];
    for &axis in axes {
        let idx = if axis < 0 {
            axis + rank as isize
        } else {
            axis
        };
        if idx < 0 || idx as usize >= rank {
            return Err(invalid_parameter(format!(
                "reduction axis {axis} is out of bounds for rank {rank}"
            )));
        }
        reduced[idx as usize] = true;
    }
    let out_shape: Vec<usize> = in_shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (!reduced[i]).then_some(d))
        .collect();
    let out_size: usize = out_shape.iter().product();
    let out_strides = row_major_strides(&out_shape);
    let in_strides = row_major_strides(in_shape);
    let out_index_of = |in_flat: usize| -> usize {
        let mut rem = in_flat;
        let mut out_flat = 0usize;
        let mut out_dim = 0usize;
        for d in 0..rank {
            let coord = if in_strides[d] == 0 {
                0
            } else {
                rem / in_strides[d]
            };
            rem -= coord * in_strides[d];
            if !reduced[d] {
                out_flat += coord * out_strides[out_dim];
                out_dim += 1;
            }
        }
        out_flat
    };
    let in_size = operand.size();
    let op = computation;
    macro_rules! fold_bits {
        ($vals:expr, $init:expr, $variant:path) => {{
            let mut acc = vec![$init; out_size];
            for in_flat in 0..in_size {
                let dst = out_index_of(in_flat);
                let v = $vals[in_flat];
                acc[dst] = match op {
                    reference::ReduceComputation::And => acc[dst] & v,
                    reference::ReduceComputation::Or => acc[dst] | v,
                    _ => acc[dst] ^ v,
                };
            }
            $variant(acc)
        }};
    }
    let storage = match operand.storage() {
        NdArrayStorage::Bool(vs) => fold_bits!(vs, matches!(op, reference::ReduceComputation::And), NdArrayStorage::Bool),
        NdArrayStorage::I8(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, NdArrayStorage::I8),
        NdArrayStorage::I16(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, NdArrayStorage::I16),
        NdArrayStorage::I32(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, NdArrayStorage::I32),
        NdArrayStorage::I64(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { -1 } else { 0 }, NdArrayStorage::I64),
        NdArrayStorage::U8(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u8::MAX } else { 0 }, NdArrayStorage::U8),
        NdArrayStorage::U16(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u16::MAX } else { 0 }, NdArrayStorage::U16),
        NdArrayStorage::U32(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u32::MAX } else { 0 }, NdArrayStorage::U32),
        NdArrayStorage::U64(vs) => fold_bits!(vs, if matches!(op, reference::ReduceComputation::And) { u64::MAX } else { 0 }, NdArrayStorage::U64),
        other => {
            return Err(type_error(format!(
                "bitwise reduction does not support dtype {:?}",
                other.dtype()
            )));
        }
    };
    NdArrayValue::from_storage(out_shape, storage).map_err(host_error)
}

pub(super) fn reduce_identity_scalar(
    dtype: DType,
    computation: reference::ReduceComputation,
) -> NdArrayScalar {
    use reference::ReduceComputation as Op;
    let integer = matches!(
        dtype,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
    );
    let unsigned = matches!(
        dtype,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64
    );
    let boolean = dtype == DType::Bool;
    match computation {
        Op::Add => {
            if unsigned {
                NdArrayScalar::U64(0)
            } else if boolean {
                NdArrayScalar::Bool(false)
            } else if integer {
                NdArrayScalar::I64(0)
            } else {
                NdArrayScalar::F64(0.0)
            }
        }
        Op::Mul => {
            if unsigned {
                NdArrayScalar::U64(1)
            } else if boolean {
                NdArrayScalar::Bool(true)
            } else if integer {
                NdArrayScalar::I64(1)
            } else {
                NdArrayScalar::F64(1.0)
            }
        }
        Op::Max => match dtype {
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => NdArrayScalar::U64(0),
            DType::Int8 => NdArrayScalar::I64(i8::MIN as i64),
            DType::Int16 => NdArrayScalar::I64(i16::MIN as i64),
            DType::Int32 => NdArrayScalar::I64(i32::MIN as i64),
            DType::Int64 => NdArrayScalar::I64(i64::MIN),
            DType::Bool => NdArrayScalar::Bool(false),
            _ => NdArrayScalar::F64(f64::NEG_INFINITY),
        },
        Op::Min => match dtype {
            DType::Uint8 => NdArrayScalar::U64(u8::MAX as u64),
            DType::Uint16 => NdArrayScalar::U64(u16::MAX as u64),
            DType::Uint32 => NdArrayScalar::U64(u32::MAX as u64),
            DType::Uint64 => NdArrayScalar::U64(u64::MAX),
            DType::Int8 => NdArrayScalar::I64(i8::MAX as i64),
            DType::Int16 => NdArrayScalar::I64(i16::MAX as i64),
            DType::Int32 => NdArrayScalar::I64(i32::MAX as i64),
            DType::Int64 => NdArrayScalar::I64(i64::MAX),
            DType::Bool => NdArrayScalar::Bool(true),
            _ => NdArrayScalar::F64(f64::INFINITY),
        },
        Op::And => match dtype {
            DType::Uint8 => NdArrayScalar::U64(u8::MAX as u64),
            DType::Uint16 => NdArrayScalar::U64(u16::MAX as u64),
            DType::Uint32 => NdArrayScalar::U64(u32::MAX as u64),
            DType::Uint64 => NdArrayScalar::U64(u64::MAX),
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => NdArrayScalar::I64(-1),
            _ => NdArrayScalar::Bool(true),
        },
        Op::Or | Op::Xor => {
            if unsigned {
                NdArrayScalar::U64(0)
            } else if integer {
                NdArrayScalar::I64(0)
            } else {
                NdArrayScalar::Bool(false)
            }
        }
    }
}

/// Host `lax.reduce_window`: fold the reducer over each window.
#[allow(clippy::too_many_arguments)]
pub(super) fn host_reduce_window(
    operands: &[NdArrayValue],
    inits: &[NdArrayValue],
    reducer: WindowReducer<'_>,
    dimensions: &[usize],
    strides: &[usize],
    base_dilation: &[usize],
    window_dilation: &[usize],
    padding: &[(i64, i64, i64)],
) -> Result<Vec<NdArrayValue>, CoreIrError> {
    use crate::_src::ndarray_host::{nums_to_storage, storage_to_nums};
    let operand_shape = operands[0].shape().to_vec();
    let rank = operand_shape.len();
    if dimensions.len() != rank
        || strides.len() != rank
        || base_dilation.len() != rank
        || window_dilation.len() != rank
        || padding.len() != rank
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "reduce_window parameter lengths must match the operand rank",
        )));
    }
    let mut padded_sizes = Vec::with_capacity(rank);
    let mut output_shape = Vec::with_capacity(rank);
    let mut pads = Vec::with_capacity(rank);
    for dim in 0..rank {
        let size = operand_shape[dim] as i64;
        let window = (dimensions[dim] as i64 - 1) * window_dilation[dim] as i64 + 1;
        let (low, high) = if padding[dim].2 == 1 {
            // `SAME` padding: distribute the total padding, larger half last.
            let out = (size + strides[dim] as i64 - 1) / strides[dim] as i64;
            let total = ((out - 1) * strides[dim] as i64 + window - size).max(0);
            (total / 2, total - total / 2)
        } else {
            (padding[dim].0, padding[dim].1)
        };
        pads.push((low, high));
        let dilated_operand = (size - 1) * base_dilation[dim] as i64 + 1;
        let padded = dilated_operand + low + high;
        if padded < window {
            output_shape.push(0usize);
        } else {
            output_shape.push(((padded - window) / strides[dim] as i64 + 1) as usize);
        }
        // `effective` below is measured in the *dilated operand* frame, so the
        // bound excludes the padding that was subtracted off.
        padded_sizes.push(dilated_operand.max(0) as usize);
    }
    let output_size: usize = output_shape.iter().product();
    let output_strides = crate::_src::ndarray_host::row_major_strides(&output_shape);
    let operand_strides = crate::_src::ndarray_host::row_major_strides(&operand_shape);
    let window_strides_flat = crate::_src::ndarray_host::row_major_strides(dimensions);
    let window_size: usize = dimensions.iter().product();
    if inits.len() != operands.len() {
        return Err(type_error(
            "reduce_window requires one init_value per operand",
        ));
    }
    let mut output_coords = vec![0usize; rank];
    let mut window_coords = vec![0usize; rank];

    // Fast path for single-operand monoid reductions: avoid boxing every window
    // element into a NdArrayValue and dispatching NdArrayValue::binary in the inner loop.
    if let WindowReducer::Monoid(op) = &reducer
        && operands.len() == 1
    {
        use crate::_src::ndarray_host::NdArrayStorage;
        let storage = match (operands[0].storage(), inits[0].storage(), *op) {
            (
                NdArrayStorage::F32(src),
                NdArrayStorage::F32(init_slice),
                BinOp::Add | BinOp::Maximum | BinOp::Minimum,
            ) if inits[0].shape().is_empty() && init_slice.len() == 1 => {
                let init_val = init_slice[0];
                let mut out = Vec::with_capacity(output_size);
                for output_flat in 0..output_size {
                    let mut remainder = output_flat;
                    for dim in 0..rank {
                        let stride = output_strides[dim];
                        output_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                        remainder %= stride.max(1);
                    }
                    let mut acc = init_val;
                    for window_flat in 0..window_size {
                        let mut remainder = window_flat;
                        for dim in 0..rank {
                            let stride = window_strides_flat[dim];
                            window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                            remainder %= stride.max(1);
                        }
                        let mut element_flat = 0usize;
                        let mut inside = true;
                        for dim in 0..rank {
                            let effective = output_coords[dim] as i64 * strides[dim] as i64
                                - pads[dim].0
                                + window_coords[dim] as i64 * window_dilation[dim] as i64;
                            let base = base_dilation[dim] as i64;
                            if effective < 0
                                || effective >= padded_sizes[dim] as i64
                                || effective % base != 0
                            {
                                inside = false;
                                break;
                            }
                            element_flat += (effective / base) as usize * operand_strides[dim];
                        }
                        let val = if inside { src[element_flat] } else { init_val };
                        acc = match *op {
                            BinOp::Add => acc + val,
                            BinOp::Maximum => {
                                if acc.is_nan() || val.is_nan() {
                                    f32::NAN
                                } else {
                                    acc.max(val)
                                }
                            }
                            _ => {
                                if acc.is_nan() || val.is_nan() {
                                    f32::NAN
                                } else {
                                    acc.min(val)
                                }
                            }
                        };
                    }
                    out.push(acc);
                }
                Some(NdArrayStorage::F32(out))
            }
            (
                NdArrayStorage::F64(src),
                NdArrayStorage::F64(init_slice),
                BinOp::Add | BinOp::Maximum | BinOp::Minimum,
            ) if inits[0].shape().is_empty() && init_slice.len() == 1 => {
                let init_val = init_slice[0];
                let mut out = Vec::with_capacity(output_size);
                for output_flat in 0..output_size {
                    let mut remainder = output_flat;
                    for dim in 0..rank {
                        let stride = output_strides[dim];
                        output_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                        remainder %= stride.max(1);
                    }
                    let mut acc = init_val;
                    for window_flat in 0..window_size {
                        let mut remainder = window_flat;
                        for dim in 0..rank {
                            let stride = window_strides_flat[dim];
                            window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                            remainder %= stride.max(1);
                        }
                        let mut element_flat = 0usize;
                        let mut inside = true;
                        for dim in 0..rank {
                            let effective = output_coords[dim] as i64 * strides[dim] as i64
                                - pads[dim].0
                                + window_coords[dim] as i64 * window_dilation[dim] as i64;
                            let base = base_dilation[dim] as i64;
                            if effective < 0
                                || effective >= padded_sizes[dim] as i64
                                || effective % base != 0
                            {
                                inside = false;
                                break;
                            }
                            element_flat += (effective / base) as usize * operand_strides[dim];
                        }
                        let val = if inside { src[element_flat] } else { init_val };
                        acc = match *op {
                            BinOp::Add => acc + val,
                            BinOp::Maximum => {
                                if acc.is_nan() || val.is_nan() {
                                    f64::NAN
                                } else {
                                    acc.max(val)
                                }
                            }
                            _ => {
                                if acc.is_nan() || val.is_nan() {
                                    f64::NAN
                                } else {
                                    acc.min(val)
                                }
                            }
                        };
                    }
                    out.push(acc);
                }
                Some(NdArrayStorage::F64(out))
            }
            _ => None,
        };
        if let Some(storage) = storage {
            return Ok(vec![
                NdArrayValue::from_storage(output_shape, storage).map_err(host_error)?,
            ]);
        }
    }

    let operand_values: Vec<Vec<crate::_src::ndarray_host::Num>> = operands
        .iter()
        .map(|operand| storage_to_nums(operand.storage()))
        .collect();
    let init_values: Vec<crate::_src::ndarray_host::Num> = inits
        .iter()
        .map(|init| {
            storage_to_nums(init.storage())
                .first()
                .copied()
                .ok_or_else(|| type_error("reduce_window init_values must be scalars"))
        })
        .collect::<Result<_, _>>()?;

    let mut result: Vec<Vec<crate::_src::ndarray_host::Num>> = operands
        .iter()
        .map(|_| Vec::with_capacity(output_size))
        .collect();
    for output_flat in 0..output_size {
        let mut remainder = output_flat;
        for dim in 0..rank {
            let stride = output_strides[dim];
            output_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
            remainder %= stride.max(1);
        }
        let mut accumulators: Vec<NdArrayValue> = inits.to_vec();
        for window_flat in 0..window_size {
            let mut remainder = window_flat;
            for dim in 0..rank {
                let stride = window_strides_flat[dim];
                window_coords[dim] = remainder.checked_div(stride).unwrap_or(0);
                remainder %= stride.max(1);
            }
            let mut element_flat = 0usize;
            let mut inside = true;
            for dim in 0..rank {
                let effective = output_coords[dim] as i64 * strides[dim] as i64 - pads[dim].0
                    + window_coords[dim] as i64 * window_dilation[dim] as i64;
                let base = base_dilation[dim] as i64;
                if effective < 0 || effective >= padded_sizes[dim] as i64 || effective % base != 0 {
                    inside = false;
                    break;
                }
                element_flat += (effective / base) as usize * operand_strides[dim];
            }
            let mut args: Vec<NdArrayValue> = accumulators.clone();
            for (operand_index, operand) in operands.iter().enumerate() {
                let value = if inside {
                    operand_values[operand_index][element_flat]
                } else {
                    init_values[operand_index]
                };
                let scalar =
                    NdArrayValue::from_storage(Vec::new(), nums_to_storage(&[value], operand.dtype()))
                        .map_err(host_error)?;
                args.push(scalar);
            }
            accumulators = match &reducer {
                WindowReducer::Jaxpr(jaxpr) => eval_host_jaxpr(jaxpr, &args)?,
                WindowReducer::Monoid(op) => args[accumulators.len()..]
                    .iter()
                    .zip(accumulators.iter())
                    .map(|(update, accumulator)| {
                        accumulator.binary(update, *op).map_err(host_error)
                    })
                    .collect::<Result<_, _>>()?,
            };
        }
        for (operand_index, accumulator) in accumulators.iter().enumerate() {
            let value = storage_to_nums(accumulator.storage())
                .first()
                .copied()
                .ok_or_else(|| type_error("reduce_window reducer returned no value"))?;
            result[operand_index].push(value);
        }
    }
    operands
        .iter()
        .enumerate()
        .map(|(index, operand)| {
            NdArrayValue::from_storage(
                output_shape.clone(),
                nums_to_storage(&result[index], operand.dtype()),
            )
            .map_err(host_error)
        })
        .collect()
}

fn storage_to_f64_vec(storage: &crate::_src::ndarray_host::NdArrayStorage) -> Vec<f64> {
    use crate::_src::ndarray_host::NdArrayStorage;
    match storage {
        NdArrayStorage::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        NdArrayStorage::I8(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::I16(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::I32(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::I64(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::U8(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::U16(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::U32(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::U64(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::F32(v) => v.iter().map(|&x| x as f64).collect(),
        NdArrayStorage::F64(v) => v.clone(),
        NdArrayStorage::C64(v) => v.iter().map(|x| x.re as f64).collect(),
        NdArrayStorage::C128(v) => v.iter().map(|x| x.re).collect(),
    }
}

/// Host `lax.conv_general_dilated` (batch_group_count == 1).
#[allow(clippy::too_many_arguments)]
pub(super) fn host_conv(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
    strides: &[usize],
    padding: &[(i64, i64)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
    feature_group_count: usize,
) -> Result<NdArrayValue, CoreIrError> {
    let lhs_shape = lhs.shape().to_vec();
    let rhs_shape = rhs.shape().to_vec();
    let spatial_rank = out_spec.len().saturating_sub(2);
    if lhs_spec.len() != spatial_rank + 2 || rhs_spec.len() != spatial_rank + 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "conv specs must have two batch/channel axes plus the spatial axes",
        )));
    }
    let axis_of = |spec: &str, needle: char| -> Result<usize, CoreIrError> {
        spec.find(needle).ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("conv spec {spec:?} is missing {needle:?}"),
            ))
        })
    };
    let lhs_batch_axis = axis_of(lhs_spec, 'N').or_else(|_| axis_of(lhs_spec, 'B'))?;
    let lhs_channel_axis = axis_of(lhs_spec, 'C')?;
    let rhs_out_axis = axis_of(rhs_spec, 'O')?;
    let rhs_in_axis = axis_of(rhs_spec, 'I')?;
    let out_batch_axis = axis_of(out_spec, 'N').or_else(|_| axis_of(out_spec, 'B'))?;
    let out_channel_axis = axis_of(out_spec, 'C')?;
    let mut lhs_spatial = Vec::with_capacity(spatial_rank);
    let mut rhs_spatial = Vec::with_capacity(spatial_rank);
    let mut out_spatial = Vec::with_capacity(spatial_rank);
    for spatial in 0..spatial_rank {
        let digit = char::from_digit(spatial as u32, 10).unwrap_or('0');
        lhs_spatial.push(axis_of(lhs_spec, digit)?);
        rhs_spatial.push(axis_of(rhs_spec, digit)?);
        out_spatial.push(axis_of(out_spec, digit)?);
    }
    let out_shape = crate::_src::lax::lax::conv_output_shape(
        &lhs_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect::<Vec<_>>(),
        &rhs_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect::<Vec<_>>(),
        lhs_spec,
        rhs_spec,
        out_spec,
        strides,
        padding,
        lhs_dilation,
        rhs_dilation,
    )
    .map_err(CoreIrError::Source)?;
    let out_shape: Vec<usize> = out_shape
        .iter()
        .map(|value| value.to_string().parse::<usize>().unwrap_or(0))
        .collect();
    let out_size: usize = out_shape.iter().product();
    let out_strides = crate::_src::ndarray_host::row_major_strides(&out_shape);
    let lhs_strides = crate::_src::ndarray_host::row_major_strides(&lhs_shape);
    let rhs_strides = crate::_src::ndarray_host::row_major_strides(&rhs_shape);
    let lhs_values = storage_to_f64_vec(lhs.storage());
    let rhs_values = storage_to_f64_vec(rhs.storage());
    let in_channels_total = lhs_shape[lhs_channel_axis];
    let out_channels_total = rhs_shape[rhs_out_axis];
    if feature_group_count == 0
        || !in_channels_total.is_multiple_of(feature_group_count)
        || !out_channels_total.is_multiple_of(feature_group_count)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "conv feature_group_count must divide both channel counts",
        )));
    }
    let in_per_group = in_channels_total / feature_group_count;
    let out_per_group = out_channels_total / feature_group_count;
    if rhs_shape[rhs_in_axis] != in_per_group {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "conv rhs input channels must equal in_channels / feature_group_count",
        )));
    }
    let kernel_shape: Vec<usize> = rhs_spatial.iter().map(|&axis| rhs_shape[axis]).collect();
    let kernel_size: usize = kernel_shape.iter().product();
    let kernel_strides = crate::_src::ndarray_host::row_major_strides(&kernel_shape);
    let out_spatial_shape: Vec<usize> = out_spatial.iter().map(|&axis| out_shape[axis]).collect();
    let out_spatial_size: usize = out_spatial_shape.iter().product();
    let out_spatial_strides = crate::_src::ndarray_host::row_major_strides(&out_spatial_shape);
    let batch_size = out_shape[out_batch_axis];
    let k_dim = kernel_size * in_per_group;
    let mut output = vec![0.0f64; out_size];

    if batch_size > 0 && out_spatial_size > 0 && k_dim > 0 && out_per_group > 0 {
        let mut out_spatial_coords = vec![0usize; spatial_rank];
        let mut spatial_coords = vec![0usize; spatial_rank];
        let mut lhs_spatial_coords = vec![0usize; spatial_rank];
        let mut out_spatial_base_offsets = Vec::with_capacity(out_spatial_size);
        for m in 0..out_spatial_size {
            let mut rem = m;
            let mut offset = 0usize;
            for dim in 0..spatial_rank {
                let c = rem.checked_div(out_spatial_strides[dim]).unwrap_or(0);
                rem %= out_spatial_strides[dim].max(1);
                offset += c * out_strides[out_spatial[dim]];
            }
            out_spatial_base_offsets.push(offset);
        }
        let mut col = vec![0.0f64; out_spatial_size * k_dim];
        let mut weights = vec![0.0f64; k_dim * out_per_group];
        for group in 0..feature_group_count {
            let mut w_all_finite = true;
            for kernel_flat in 0..kernel_size {
                let mut kr = kernel_flat;
                let mut rhs_spatial_base = 0usize;
                for dim in 0..spatial_rank {
                    let c = kr.checked_div(kernel_strides[dim]).unwrap_or(0);
                    kr %= kernel_strides[dim].max(1);
                    rhs_spatial_base += c * rhs_strides[rhs_spatial[dim]];
                }
                for in_local in 0..in_per_group {
                    let row = kernel_flat * in_per_group + in_local;
                    let rhs_in_base = rhs_spatial_base + in_local * rhs_strides[rhs_in_axis];
                    for out_local in 0..out_per_group {
                        let out_channel = group * out_per_group + out_local;
                        let v = rhs_values[rhs_in_base + out_channel * rhs_strides[rhs_out_axis]];
                        w_all_finite &= v.is_finite();
                        weights[row * out_per_group + out_local] = v;
                    }
                }
            }
            for batch in 0..batch_size {
                let lhs_batch_base = batch * lhs_strides[lhs_batch_axis];
                let out_batch_base = batch * out_strides[out_batch_axis];
                if w_all_finite {
                    col.fill(0.0);
                    for m in 0..out_spatial_size {
                        let mut rem = m;
                        for dim in 0..spatial_rank {
                            out_spatial_coords[dim] =
                                rem.checked_div(out_spatial_strides[dim]).unwrap_or(0);
                            rem %= out_spatial_strides[dim].max(1);
                        }
                        let col_row = &mut col[m * k_dim..(m + 1) * k_dim];
                        for kernel_flat in 0..kernel_size {
                            let mut kr = kernel_flat;
                            let mut inside = true;
                            for dim in 0..spatial_rank {
                                let sc = kr.checked_div(kernel_strides[dim]).unwrap_or(0);
                                kr %= kernel_strides[dim].max(1);
                                let (low, _) = padding.get(dim).copied().unwrap_or((0, 0));
                                let effective = out_spatial_coords[dim] as i64 * strides[dim] as i64
                                    - low
                                    + sc as i64 * rhs_dilation[dim] as i64;
                                let dilation = lhs_dilation[dim] as i64;
                                if effective < 0
                                    || effective % dilation != 0
                                    || effective / dilation >= lhs_shape[lhs_spatial[dim]] as i64
                                {
                                    inside = false;
                                    break;
                                }
                                lhs_spatial_coords[dim] = (effective / dilation) as usize;
                            }
                            if !inside {
                                continue;
                            }
                            let mut lhs_spatial_offset = lhs_batch_base;
                            for dim in 0..spatial_rank {
                                lhs_spatial_offset +=
                                    lhs_spatial_coords[dim] * lhs_strides[lhs_spatial[dim]];
                            }
                            let col_slice = &mut col_row
                                [kernel_flat * in_per_group..(kernel_flat + 1) * in_per_group];
                            for in_local in 0..in_per_group {
                                let in_channel = group * in_per_group + in_local;
                                col_slice[in_local] = lhs_values
                                    [lhs_spatial_offset + in_channel * lhs_strides[lhs_channel_axis]];
                            }
                        }
                    }
                    let gemm = crate::_src::linalg_adapter::matmul(
                        &col,
                        out_spatial_size,
                        k_dim,
                        &weights,
                        out_per_group,
                    );
                    for (m, &out_spatial_off) in out_spatial_base_offsets.iter().enumerate() {
                        let base = out_batch_base + out_spatial_off;
                        let gemm_row = &gemm[m * out_per_group..(m + 1) * out_per_group];
                        for out_local in 0..out_per_group {
                            let out_channel = group * out_per_group + out_local;
                            output[base + out_channel * out_strides[out_channel_axis]] =
                                gemm_row[out_local];
                        }
                    }
                } else {
                    // Preserve exact skip semantics for padded taps when weights contain NaN/Inf.
                    for m in 0..out_spatial_size {
                        let mut rem = m;
                        for dim in 0..spatial_rank {
                            out_spatial_coords[dim] =
                                rem.checked_div(out_spatial_strides[dim]).unwrap_or(0);
                            rem %= out_spatial_strides[dim].max(1);
                        }
                        let base = out_batch_base + out_spatial_base_offsets[m];
                        for out_local in 0..out_per_group {
                            let out_channel = group * out_per_group + out_local;
                            let mut acc = 0.0f64;
                            for kernel_flat in 0..kernel_size {
                                let mut kr = kernel_flat;
                                let mut inside = true;
                                for dim in 0..spatial_rank {
                                    let sc = kr.checked_div(kernel_strides[dim]).unwrap_or(0);
                                    kr %= kernel_strides[dim].max(1);
                                    spatial_coords[dim] = sc;
                                    let (low, _) = padding.get(dim).copied().unwrap_or((0, 0));
                                    let effective =
                                        out_spatial_coords[dim] as i64 * strides[dim] as i64 - low
                                            + sc as i64 * rhs_dilation[dim] as i64;
                                    let dilation = lhs_dilation[dim] as i64;
                                    if effective < 0
                                        || effective % dilation != 0
                                        || effective / dilation
                                            >= lhs_shape[lhs_spatial[dim]] as i64
                                    {
                                        inside = false;
                                        break;
                                    }
                                    lhs_spatial_coords[dim] = (effective / dilation) as usize;
                                }
                                if !inside {
                                    continue;
                                }
                                let mut lhs_off = lhs_batch_base;
                                let mut rhs_off = out_channel * rhs_strides[rhs_out_axis];
                                for dim in 0..spatial_rank {
                                    lhs_off +=
                                        lhs_spatial_coords[dim] * lhs_strides[lhs_spatial[dim]];
                                    rhs_off += spatial_coords[dim] * rhs_strides[rhs_spatial[dim]];
                                }
                                for in_local in 0..in_per_group {
                                    let in_channel = group * in_per_group + in_local;
                                    acc += lhs_values
                                        [lhs_off + in_channel * lhs_strides[lhs_channel_axis]]
                                        * rhs_values[rhs_off + in_local * rhs_strides[rhs_in_axis]];
                                }
                            }
                            output[base + out_channel * out_strides[out_channel_axis]] = acc;
                        }
                    }
                }
            }
        }
    }
    NdArrayValue::from_storage(out_shape, nums_to_storage_from_f64(&output, lhs.dtype()))
        .map_err(host_error)
}

fn nums_to_storage_from_f64(values: &[f64], dtype: DType) -> crate::_src::ndarray_host::NdArrayStorage {
    use crate::_src::ndarray_host::{Num, nums_to_storage};
    let nums: Vec<Num> = match dtype {
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 | DType::Bool => {
            values.iter().map(|&value| Num::I(value as i128)).collect()
        }
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
            values.iter().map(|&value| Num::U(value as u128)).collect()
        }
        DType::Complex64 | DType::Complex128 => {
            values.iter().map(|&value| Num::C(value, 0.0)).collect()
        }
        _ => values.iter().map(|&value| Num::F(value)).collect(),
    };
    nums_to_storage(&nums, dtype)
}
