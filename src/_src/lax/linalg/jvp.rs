use super::*;

// ---------------------------------------------------------------------------
// JVP rules (`jax/_src/lax/linalg.py`: `_lu_jvp_rule`, `qr_jvp_rule`,
// `_eigh_jvp_rule`, `_svd_jvp_rule` and their helpers). The source module
// assigns `ad.primitive_jvps[<prim>] = <rule>` next to each primitive
// definition; the primitive initializers below do the same.
// ---------------------------------------------------------------------------

fn is_complex_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Complex64 | DType::Complex128)
}

fn diff_params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    Arc::new(std::sync::RwLock::new(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    ))
}

fn diff_shape(
    provider: &dyn ad::AdProvider,
    value: &CoreIrValue,
) -> Result<Vec<usize>, CoreIrError> {
    let aval = ad::typeof_core(provider, value)?;
    crate::_src::lax::eval::aval_shape(&aval)
}

fn diff_dtype(provider: &dyn ad::AdProvider, value: &CoreIrValue) -> Result<DType, CoreIrError> {
    ad::typeof_core(provider, value)?
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| {
            CoreIrError::Source(source_type_error("linalg differentiation requires shaped arrays"))
        })
}

fn diff_bind(
    parent: Option<&CoreIrValue>,
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    diff_bind_params(parent, primitive, args, JaxprParams::default(), provider)
}

fn diff_bind_params(
    parent: Option<&CoreIrValue>,
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    ad::bind_primitive_with_parent(parent, primitive, args, &params, provider)
}

fn diff_bind_multi(
    parent: Option<&CoreIrValue>,
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
    provider: &dyn ad::AdProvider,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let packed = diff_bind_params(parent, primitive, args, params, provider)?;
    ad::unpack_multi_values(&packed)
}

fn diff_pack(values: Vec<CoreIrValue>) -> CoreIrValue {
    Arc::new(JaxprTuple::new(values)) as CoreIrValue
}

/// Rank-0 constant of `dtype` (`lax._const` and the other scalar literals).
///
/// Constants are host scalars so rule bodies never need a device backend.
fn diff_scalar(value: f64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{NdArrayStorage, NdArrayValue};
    let storage = match dtype {
        DType::Complex64 => NdArrayStorage::C64(vec![num_complex::Complex32::new(
            value as f32,
            0.0,
        )]),
        DType::Complex128 => NdArrayStorage::C128(vec![num_complex::Complex64::new(value, 0.0)]),
        other => return linalg_scalar(value, other),
    };
    let array = NdArrayValue::from_storage(Vec::new(), storage).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            error.to_string(),
        ))
    })?;
    Ok(Arc::new(array) as CoreIrValue)
}

fn diff_iota(
    parent: Option<&CoreIrValue>,
    shape: &[usize],
    dimension: usize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![
        ("dtype", Arc::new(DType::Int32) as CoreIrValue),
        ("shape", crate::_src::lax::lax::usizes(shape)),
        ("dimension", Arc::new(BigInt::from(dimension)) as CoreIrValue),
    ]);
    diff_bind_params(parent, crate::_src::lax::lax::iota_p(), &[], params, provider)
}

/// `lax._eye(dtype, (n, n))`.
fn diff_eye(
    parent: Option<&CoreIrValue>,
    dtype: DType,
    n: usize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let rows = diff_iota(parent, &[n, n], 0, provider)?;
    let columns = diff_iota(parent, &[n, n], 1, provider)?;
    let mask = diff_bind(parent, crate::_src::lax::lax::eq_p(), &[rows, columns], provider)?;
    diff_convert(parent, &mask, dtype, provider)
}

/// `lax.convert_element_type(x, dtype)` with `weak_type=False`.
fn diff_convert(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    dtype: DType,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![
        ("new_dtype", Arc::new(dtype) as CoreIrValue),
        ("weak_type", Arc::new(false) as CoreIrValue),
    ]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::convert_element_type_p(),
        std::slice::from_ref(x),
        params,
        provider,
    )
}

fn diff_reshape(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    shape: &[isize],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let sizes = Arc::new(crate::_src::tree_util::RustTreeTuple(
        shape
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue;
    let params = diff_params(vec![("new_sizes", sizes)]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::reshape_p(),
        std::slice::from_ref(x),
        params,
        provider,
    )
}

fn diff_expand_dims(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    axis: usize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let mut shape = diff_shape(provider, x)?;
    shape.insert(axis, 1);
    let shape: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
    diff_reshape(parent, x, &shape, provider)
}

fn diff_transpose(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    permutation: &[usize],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![("permutation", crate::_src::lax::lax::usizes(permutation))]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::transpose_p(),
        std::slice::from_ref(x),
        params,
        provider,
    )
}

/// `_T`: swap the last two axes.
fn diff_transpose_last_two(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let rank = diff_shape(provider, x)?.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "matrix transpose requires at least 2 dimensions",
        )));
    }
    let mut permutation: Vec<usize> = (0..rank).collect();
    permutation.swap(rank - 1, rank - 2);
    diff_transpose(parent, x, &permutation, provider)
}

/// `_H`: conjugate transpose of the last two axes (`jnp.conj` is a no-op on
/// real dtypes, so only complex operands bind `conj`).
fn diff_hermitian(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let transposed = diff_transpose_last_two(parent, x, provider)?;
    if is_complex_dtype(diff_dtype(provider, x)?) {
        diff_bind(
            parent,
            crate::_src::lax::lax::conj_p(),
            std::slice::from_ref(&transposed),
            provider,
        )
    } else {
        Ok(transposed)
    }
}

/// `x.real`: identity for real dtypes, `lax.real` for complex ones.
fn diff_real(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(diff_dtype(provider, x)?) {
        diff_bind(
            parent,
            crate::_src::lax::lax::real_p(),
            std::slice::from_ref(x),
            provider,
        )
    } else {
        Ok(x.clone())
    }
}

fn diff_broadcast(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    shape: &[usize],
    dimensions: &[usize],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![
        ("shape", crate::_src::lax::lax::usizes(shape)),
        ("broadcast_dimensions", crate::_src::lax::lax::usizes(dimensions)),
    ]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::broadcast_in_dim_p(),
        std::slice::from_ref(x),
        params,
        provider,
    )
}

fn diff_slice(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    start: &[usize],
    limits: &[usize],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![
        ("start_indices", crate::_src::lax::lax::usizes(start)),
        ("limit_indices", crate::_src::lax::lax::usizes(limits)),
    ]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::slice_p(),
        std::slice::from_ref(x),
        params,
        provider,
    )
}

/// `x[..., rows.0:rows.1, cols.0:cols.1]`.
fn diff_slice_last_two(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    rows: (usize, usize),
    cols: (usize, usize),
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "matrix slice requires at least 2 dimensions",
        )));
    }
    let mut start = vec![0usize; rank];
    start[rank - 2] = rows.0;
    start[rank - 1] = cols.0;
    let mut limits = shape.clone();
    limits[rank - 2] = rows.1;
    limits[rank - 1] = cols.1;
    diff_slice(parent, x, &start, &limits, provider)
}

fn diff_pad(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    padding_value: &CoreIrValue,
    config: &[(isize, isize, isize)],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let config_value = Arc::new(crate::_src::tree_util::RustTreeTuple(
        config
            .iter()
            .map(|(low, high, interior)| {
                Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
                    Arc::new(BigInt::from(*low)) as CoreIrValue,
                    Arc::new(BigInt::from(*high)) as CoreIrValue,
                    Arc::new(BigInt::from(*interior)) as CoreIrValue,
                ])) as CoreIrValue
            })
            .collect(),
    )) as CoreIrValue;
    let params = diff_params(vec![("padding_config", config_value)]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::pad_p(),
        &[x.clone(), padding_value.clone()],
        params,
        provider,
    )
}

fn diff_concatenate(
    parent: Option<&CoreIrValue>,
    values: &[CoreIrValue],
    dimension: usize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![(
        "dimension",
        Arc::new(BigInt::from(dimension)) as CoreIrValue,
    )]);
    diff_bind_params(parent, crate::_src::lax::lax::concatenate_p(), values, params, provider)
}

fn diff_gather(
    parent: Option<&CoreIrValue>,
    operand: &CoreIrValue,
    start_indices: &CoreIrValue,
    dimension_numbers: crate::_src::lax::lax::GatherDimensionNumbers,
    slice_sizes: &[usize],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let numbers = Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
        crate::_src::lax::lax::usizes(&dimension_numbers.offset_dims),
        crate::_src::lax::lax::usizes(&dimension_numbers.collapsed_slice_dims),
        crate::_src::lax::lax::usizes(&dimension_numbers.start_index_map),
        crate::_src::lax::lax::usizes(&dimension_numbers.operand_batching_dims),
        crate::_src::lax::lax::usizes(&dimension_numbers.start_indices_batching_dims),
    ])) as CoreIrValue;
    let params = diff_params(vec![
        ("dimension_numbers", numbers),
        ("slice_sizes", crate::_src::lax::lax::usizes(slice_sizes)),
        (
            "mode",
            Arc::new(crate::_src::lax::lax::GatherScatterMode::Clip.as_str().to_owned()) as CoreIrValue,
        ),
    ]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::gather_p(),
        &[operand.clone(), start_indices.clone()],
        params,
        provider,
    )
}

/// `lax.dot`/`lax.batch_matmul` with `precision=lax.Precision.HIGHEST`.
fn diff_matmul(
    parent: Option<&CoreIrValue>,
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_shape = diff_shape(provider, lhs)?;
    let rhs_shape = diff_shape(provider, rhs)?;
    if lhs_shape.len() < 2 || rhs_shape.len() < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "Arguments to batch_matmul must be at least 2D",
        )));
    }
    let batch_dims: Vec<usize> = (0..lhs_shape.len() - 2).collect();
    let pair = |lhs_dims: &[usize], rhs_dims: &[usize]| -> CoreIrValue {
        Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
            crate::_src::lax::lax::usizes(lhs_dims),
            crate::_src::lax::lax::usizes(rhs_dims),
        ])) as CoreIrValue
    };
    let dimension_numbers = Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
        pair(&[lhs_shape.len() - 1], &[rhs_shape.len() - 2]),
        pair(&batch_dims, &batch_dims),
    ])) as CoreIrValue;
    let params = diff_params(vec![
        ("dimension_numbers", dimension_numbers),
        ("precision", Arc::new("HIGHEST".to_owned()) as CoreIrValue),
    ]);
    diff_bind_params(
        parent,
        crate::_src::lax::lax::dot_general_p(),
        &[lhs.clone(), rhs.clone()],
        params,
        provider,
    )
}

/// `lax._tri(bool, (rows, cols), offset)`: `ge(rows_index + offset, cols_index)`.
fn diff_tri_mask(
    parent: Option<&CoreIrValue>,
    rows: usize,
    cols: usize,
    offset: isize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let row_index = diff_iota(parent, &[rows, cols], 0, provider)?;
    let col_index = diff_iota(parent, &[rows, cols], 1, provider)?;
    let offset = i32::try_from(offset)
        .map_err(|_| CoreIrError::Source(source_value_error("triangular mask offset is out of range")))?;
    let shifted = diff_bind(
        parent,
        crate::_src::lax::lax::add_p(),
        &[row_index, scalar_i32(offset)],
        provider,
    )?;
    diff_bind(parent, crate::_src::lax::lax::ge_p(), &[shifted, col_index], provider)
}

fn diff_triangular_mask(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    offset: isize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "triangular mask requires at least 2 dimensions",
        )));
    }
    let mask = diff_tri_mask(
        parent,
        shape[rank - 2],
        shape[rank - 1],
        offset,
        provider,
    )?;
    diff_broadcast(parent, &mask, &shape, &[rank - 2, rank - 1], provider)
}

/// `_tril(m, k) = select(_tri(bool, (N, M), k), m, 0)`.
fn diff_tril(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    k: isize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let mask = diff_triangular_mask(parent, x, k, provider)?;
    let zero = diff_scalar(0.0, diff_dtype(provider, x)?)?;
    diff_bind(
        parent,
        crate::_src::lax::lax::select_p(),
        &[mask, zero, x.clone()],
        provider,
    )
}

/// `_triu(m, k) = select(_tri(bool, (N, M), k - 1), 0, m)`.
fn diff_triu(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    k: isize,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let mask = diff_triangular_mask(parent, x, k - 1, provider)?;
    let zero = diff_scalar(0.0, diff_dtype(provider, x)?)?;
    diff_bind(
        parent,
        crate::_src::lax::lax::select_p(),
        &[mask, x.clone(), zero],
        provider,
    )
}

/// Flattened batch size of a rank >= 2 value.
fn batch_size(shape: &[usize]) -> usize {
    shape[..shape.len().saturating_sub(2)].iter().product()
}

/// `x[..., permutation, :]` for an integer `permutation` shaped like `x.shape[:-2] + [m]`.
fn diff_take_rows(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    permutation: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "row gather requires at least 2 dimensions",
        )));
    }
    let batch = batch_size(&shape);
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    let flat = diff_reshape(
        parent,
        x,
        &[(batch * rows) as isize, cols as isize],
        provider,
    )?;
    let indices = diff_reshape(
        parent,
        permutation,
        &[(batch * rows) as isize, 1],
        provider,
    )?;
    let gathered = diff_gather(
        parent,
        &flat,
        &indices,
        crate::_src::lax::lax::GatherDimensionNumbers {
            offset_dims: vec![1],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
        },
        &[1, cols],
        provider,
    )?;
    let shape: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
    diff_reshape(parent, &gathered, &shape, provider)
}

/// `x[..., :, permutation]` for an integer `permutation` shaped like `x.shape[:-2] + [n]`.
fn diff_take_columns(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    permutation: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "column gather requires at least 2 dimensions",
        )));
    }
    let batch = batch_size(&shape);
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    // Transpose so the selected axis is not batched: y[..., j, i] = x[..., i, j].
    let transposed = diff_transpose_last_two(parent, x, provider)?;
    let flat = diff_reshape(
        parent,
        &transposed,
        &[(batch * cols) as isize, rows as isize],
        provider,
    )?;
    let permutation = diff_reshape(parent, permutation, &[batch as isize, cols as isize], provider)?;
    let batch_index = diff_iota(parent, &[batch, cols], 0, provider)?;
    let batch_offset = diff_bind(
        parent,
        crate::_src::lax::lax::mul_p(),
        &[batch_index, scalar_i32(cols as i32)],
        provider,
    )?;
    let indices = diff_bind(parent, crate::_src::lax::lax::add_p(), &[batch_offset, permutation], provider)?;
    let indices = diff_reshape(
        parent,
        &indices,
        &[(batch * cols) as isize, 1],
        provider,
    )?;
    let gathered = diff_gather(
        parent,
        &flat,
        &indices,
        crate::_src::lax::lax::GatherDimensionNumbers {
            offset_dims: vec![1],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
        },
        &[1, rows],
        provider,
    )?;
    let gathered = diff_reshape(
        parent,
        &gathered,
        &[batch as isize, cols as isize, rows as isize],
        provider,
    )?;
    let gathered = diff_transpose_last_two(parent, &gathered, provider)?;
    let shape: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
    diff_reshape(parent, &gathered, &shape, provider)
}

/// `_extract_diagonal(s)`: `s[..., i, i]` for `i < min(rows, cols)`.
fn diff_extract_diagonal(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "diagonal extraction requires at least 2 dimensions",
        )));
    }
    let batch = batch_size(&shape);
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    let k = rows.min(cols);
    let flat = diff_reshape(
        parent,
        x,
        &[batch as isize, rows as isize, cols as isize],
        provider,
    )?;
    let batch_index = diff_iota(parent, &[batch, k], 0, provider)?;
    let diagonal_index = diff_iota(parent, &[k], 0, provider)?;
    let diagonal_index = diff_broadcast(parent, &diagonal_index, &[batch, k], &[1], provider)?;
    let stacked = [
        diff_expand_dims(parent, &batch_index, 2, provider)?,
        diff_expand_dims(parent, &diagonal_index, 2, provider)?,
        diff_expand_dims(parent, &diagonal_index, 2, provider)?,
    ];
    let indices = diff_concatenate(parent, &stacked, 2, provider)?;
    let gathered = diff_gather(
        parent,
        &flat,
        &indices,
        crate::_src::lax::lax::GatherDimensionNumbers {
            offset_dims: Vec::new(),
            collapsed_slice_dims: vec![0, 1, 2],
            start_index_map: vec![0, 1, 2],
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
        },
        &[1, 1, 1],
        provider,
    )?;
    let mut out_shape: Vec<isize> = shape[..rank - 2]
        .iter()
        .map(|&dim| dim as isize)
        .collect();
    out_shape.push(k as isize);
    diff_reshape(parent, &gathered, &out_shape, provider)
}

/// `_construct_diagonal(s)`: batched diagonal matrix with `s` on the diagonal.
fn diff_construct_diagonal(
    parent: Option<&CoreIrValue>,
    s: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, s)?;
    let rank = shape.len();
    if rank < 1 {
        return Err(CoreIrError::Source(source_value_error(
            "diagonal construction requires at least 1 dimension",
        )));
    }
    let k = shape[rank - 1];
    let mut target = shape.clone();
    target.push(k);
    let broadcast_dims: Vec<usize> = (0..=rank).collect();
    let expanded = diff_expand_dims(parent, s, rank - 1, provider)?;
    let values = diff_broadcast(parent, &expanded, &target, &broadcast_dims, provider)?;
    let mask = diff_eye(parent, DType::Bool, k, provider)?;
    let mask = diff_broadcast(parent, &mask, &target, &[rank - 1, rank], provider)?;
    let zero = diff_scalar(0.0, diff_dtype(provider, s)?)?;
    diff_bind(
        parent,
        crate::_src::lax::lax::select_p(),
        &[mask, zero, values],
        provider,
    )
}

/// `lax.linalg.triangular_solve` with every keyword exposed.
#[allow(clippy::too_many_arguments)]
fn diff_triangular_solve(
    parent: Option<&CoreIrValue>,
    a: &CoreIrValue,
    b: &CoreIrValue,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = diff_params(vec![
        ("left_side", Arc::new(left_side) as CoreIrValue),
        ("lower", Arc::new(lower) as CoreIrValue),
        ("transpose_a", Arc::new(transpose_a) as CoreIrValue),
        ("conjugate_a", Arc::new(conjugate_a) as CoreIrValue),
        ("unit_diagonal", Arc::new(unit_diagonal) as CoreIrValue),
    ]);
    diff_bind_params(
        parent,
        triangular_solve_p(),
        &[a.clone(), b.clone()],
        params,
        provider,
    )
}

/// `lax.linalg.lu` inside a rule: `(lu, pivots, permutation)`.
fn diff_lu(
    parent: Option<&CoreIrValue>,
    a: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let outputs = diff_bind_multi(parent, lu_p(), std::slice::from_ref(a), JaxprParams::default(), provider)?;
    if outputs.len() != 3 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "lu returned {} results but three were expected",
            outputs.len()
        ))));
    }
    Ok((
        outputs[0].clone(),
        outputs[1].clone(),
        outputs[2].clone(),
    ))
}

/// `lu_solve(lu, permutation, b)` for a square `a` batched like `b`.
fn diff_solve(
    parent: Option<&CoreIrValue>,
    a: &CoreIrValue,
    b: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let (lu_factor, _pivots, permutation) = diff_lu(parent, a, provider)?;
    let permuted = diff_take_rows(parent, b, &permutation, provider)?;
    let unit = diff_triangular_solve(
        parent,
        &lu_factor,
        &permuted,
        true,
        true,
        false,
        false,
        true,
        provider,
    )?;
    diff_triangular_solve(
        parent,
        &lu_factor,
        &unit,
        true,
        false,
        false,
        false,
        false,
        provider,
    )
}

/// `symmetrize(x) = (x + _H(x)) / 2`.
fn diff_symmetrize(
    parent: Option<&CoreIrValue>,
    x: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let hermitian = diff_hermitian(parent, x, provider)?;
    let sum = diff_bind(
        parent,
        crate::_src::lax::lax::add_p(),
        &[x.clone(), hermitian],
        provider,
    )?;
    let two = diff_scalar(2.0, diff_dtype(provider, x)?)?;
    diff_bind(parent, crate::_src::lax::lax::div_p(), &[sum, two], provider)
}

fn diff_param_bool(
    params: &JaxprParams,
    key: &str,
) -> Result<Option<bool>, CoreIrError> {
    crate::_src::lax::lax::param_bool(params, key).map_err(CoreIrError::Source)
}

/// `subset_by_index` option as stored by [`eigh_with_options`]/[`svd_with_options`].
fn diff_param_subset(params: &JaxprParams) -> Result<Option<(i64, i64)>, CoreIrError> {
    let Ok(guard) = params.read() else {
        return Err(CoreIrError::Source(source_type_error(
            "linalg differentiation parameters lock poisoned",
        )));
    };
    let Some(value) = guard.get("subset_by_index") else {
        return Ok(None);
    };
    let range = (&**value as &dyn std::any::Any)
        .downcast_ref::<Vec<i64>>()
        .filter(|range| range.len() == 2)
        .ok_or_else(|| {
            CoreIrError::Source(source_type_error(
                "subset_by_index must be a pair of integers",
            ))
        })?;
    Ok(Some((range[0], range[1])))
}

/// Source `_lu_jvp_inner` (differentiation of matrix functionals using a
/// triangular factorization), batched like the source's `api.vmap` loop.
fn lu_jvp_inner(
    parent: Option<&CoreIrValue>,
    lu_factor: &CoreIrValue,
    a_dot: &CoreIrValue,
    permutation: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, a_dot)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "lu differentiation requires at least 2 dimensions",
        )));
    }
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let k = m.min(n);
    let dtype = diff_dtype(provider, a_dot)?;
    let zero = diff_scalar(0.0, dtype)?;

    // l = pad(_tril(lu[:, :k], -1), last) + eye(m)
    let lower = diff_slice_last_two(parent, lu_factor, (0, m), (0, k), provider)?;
    let lower = diff_tril(parent, &lower, -1, provider)?;
    let mut lower_padding = vec![(0isize, 0isize, 0isize); rank];
    lower_padding[rank - 1] = (0, (m - k) as isize, 0);
    let lower = diff_pad(parent, &lower, &zero, &lower_padding, provider)?;
    let eye_m = diff_eye(parent, dtype, m, provider)?;
    let l = diff_bind(parent, crate::_src::lax::lax::add_p(), &[lower, eye_m], provider)?;

    // u = pad(_triu(lu[:k, :]), second last) + pad(eye(n - k), ((k, 0, 0), (k, 0, 0)))
    let upper = diff_slice_last_two(parent, lu_factor, (0, k), (0, n), provider)?;
    let upper = diff_triu(parent, &upper, 0, provider)?;
    let mut upper_padding = vec![(0isize, 0isize, 0isize); rank];
    upper_padding[rank - 2] = (0, (n - k) as isize, 0);
    let upper = diff_pad(parent, &upper, &zero, &upper_padding, provider)?;
    let rest = diff_eye(parent, dtype, n - k, provider)?;
    let rest = diff_pad(
        parent,
        &rest,
        &zero,
        &[(k as isize, 0, 0), (k as isize, 0, 0)],
        provider,
    )?;
    let u = diff_bind(parent, crate::_src::lax::lax::add_p(), &[upper, rest], provider)?;

    let permuted = diff_take_rows(parent, a_dot, permutation, provider)?;
    let la = diff_triangular_solve(
        parent, &l, &permuted, true, true, false, false, true, provider,
    )?;
    let lau = diff_triangular_solve(parent, &u, &la, false, false, false, false, false, provider)?;
    let l_dot = diff_matmul(parent, &l, &diff_tril(parent, &lau, -1, provider)?, provider)?;
    let u_dot = diff_matmul(parent, &diff_triu(parent, &lau, 0, provider)?, &u, provider)?;
    diff_bind(parent, crate::_src::lax::lax::add_p(), &[l_dot, u_dot], provider)
}

/// Source `_lu_jvp_rule`.
pub(super) fn lu_jvp_rule() -> ad::JvpRule {
    Arc::new(
        |parent, primals, tangents, _params, provider| {
            let a = &primals[0];
            let a_dot = &tangents[0];
            let (lu_factor, pivots, permutation) = diff_lu(parent, a, provider)?;
            let lu_dot = lu_jvp_inner(parent, &lu_factor, a_dot, &permutation, provider)?;
            let primal = diff_pack(vec![lu_factor, pivots.clone(), permutation.clone()]);
            let tangent = diff_pack(vec![
                lu_dot,
                ad::p2tz_core(&pivots, provider)?,
                ad::p2tz_core(&permutation, provider)?,
            ]);
            Ok((primal, tangent))
        },
    )
}

/// Source `_eigh_jvp_rule`.
pub(super) fn eigh_jvp_rule() -> ad::JvpRule {
    Arc::new(|parent, primals, tangents, params, provider| {
        let a = &primals[0];
        let a_dot = &tangents[0];
        let shape = diff_shape(provider, a)?;
        let n = *shape.last().ok_or_else(|| {
            CoreIrError::Source(source_value_error(
                "eigh differentiation requires at least 1 dimension",
            ))
        })?;
        let subset = diff_param_subset(params)?;
        if !(subset.is_none() || subset == Some((0, n as i64))) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Derivatives not defined for partial eigen decomposition.",
            )));
        }

        let symmetric = diff_symmetrize(parent, a, provider)?;
        let outputs = diff_bind_multi(
            parent,
            eigh_p(),
            &[symmetric],
            params.clone(),
            provider,
        )?;
        if outputs.len() != 2 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "eigh returned {} results but two were expected",
                outputs.len()
            ))));
        }
        let v = outputs[0].clone();
        let w_real = outputs[1].clone();

        let a_dtype = diff_dtype(provider, a)?;
        // For complex numbers the eigenvalues need the full dtype of v, a.
        let w = diff_convert(parent, &w_real, a_dtype, provider)?;
        let eye_n = diff_eye(parent, a_dtype, n, provider)?;
        let w_rank = diff_shape(provider, &w)?.len();
        // w[..., np.newaxis, :] - w[..., np.newaxis]: delta_w[i, j] = w[j] - w[i].
        let w_rows = diff_expand_dims(parent, &w, w_rank - 1, provider)?;
        let w_columns = diff_expand_dims(parent, &w, w_rank, provider)?;
        let delta_w = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[w_rows, w_columns],
            provider,
        )?;
        // Carefully build the reciprocal delta-eigenvalue matrix, avoiding NaNs.
        let one = diff_scalar(1.0, a_dtype)?;
        let shifted = diff_bind(
            parent,
            crate::_src::lax::lax::add_p(),
            &[delta_w, eye_n.clone()],
            provider,
        )?;
        let reciprocal = diff_bind(parent, crate::_src::lax::lax::div_p(), &[one, shifted], provider)?;
        let fmat = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[reciprocal, eye_n],
            provider,
        )?;

        let vdag = diff_hermitian(parent, &v, provider)?;
        let vdag_adot = diff_matmul(parent, &vdag, a_dot, provider)?;
        let vdag_adot_v = diff_matmul(parent, &vdag_adot, &v, provider)?;
        let dv = diff_matmul(
            parent,
            &v,
            &diff_bind(
                parent,
                crate::_src::lax::lax::mul_p(),
                &[fmat, vdag_adot_v.clone()],
                provider,
            )?,
            provider,
        )?;
        let dw = diff_extract_diagonal(parent, &diff_real(parent, &vdag_adot_v, provider)?, provider)?;

        Ok((diff_pack(vec![v, w_real]), diff_pack(vec![dv, dw])))
    })
}

/// Source `_svd_jvp_rule`.
pub(super) fn svd_jvp_rule() -> ad::JvpRule {
    Arc::new(|parent, primals, tangents, params, provider| {
        let a = &primals[0];
        let a_dot = &tangents[0];
        let shape = diff_shape(provider, a)?;
        let rank = shape.len();
        if rank < 2 {
            return Err(CoreIrError::Source(source_value_error(
                "svd differentiation requires at least 2 dimensions",
            )));
        }
        let m = shape[rank - 2];
        let n = shape[rank - 1];
        let k = m.min(n);
        let full_matrices = diff_param_bool(params, "full_matrices")?.unwrap_or(true);
        let compute_uv = diff_param_bool(params, "compute_uv")?.unwrap_or(true);
        let subset = diff_param_subset(params)?;

        // The rule always works with the thin decomposition.
        let mut primal_params = indexmap::IndexMap::new();
        primal_params.insert("full_matrices".to_owned(), Arc::new(false) as CoreIrValue);
        primal_params.insert("compute_uv".to_owned(), Arc::new(true) as CoreIrValue);
        if let Some((start, stop)) = subset {
            primal_params.insert(
                "subset_by_index".to_owned(),
                Arc::new(vec![start, stop]) as CoreIrValue,
            );
        }
        let outputs = diff_bind_multi(
            parent,
            svd_p(),
            std::slice::from_ref(a),
            Arc::new(std::sync::RwLock::new(primal_params)),
            provider,
        )?;
        if outputs.len() != 3 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "svd returned {} results but three were expected",
                outputs.len()
            ))));
        }
        let s = outputs[0].clone();
        let u = outputs[1].clone();
        let vt = outputs[2].clone();

        if compute_uv && full_matrices && m != n {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Singular value decomposition JVP not implemented for full matrices",
            )));
        }
        if compute_uv && !(subset.is_none() || subset == Some((0, k as i64))) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Singular value decomposition JVP not implemented for subset_by_index with compute_uv=True",
            )));
        }

        let a_dtype = diff_dtype(provider, a)?;
        let ut = diff_hermitian(parent, &u, provider)?;
        let v = diff_hermitian(parent, &vt, provider)?;
        let s_rank = diff_shape(provider, &s)?.len();
        let s_dim = diff_expand_dims(parent, &s, s_rank - 1, provider)?;
        let ds_full = diff_matmul(
            parent,
            &diff_matmul(parent, &ut, a_dot, provider)?,
            &v,
            provider,
        )?;
        let ds = diff_extract_diagonal(parent, &diff_real(parent, &ds_full, provider)?, provider)?;

        if !compute_uv {
            return Ok((diff_pack(vec![s]), diff_pack(vec![ds])));
        }

        let s_columns = diff_transpose_last_two(parent, &s_dim, provider)?;
        let s_diffs = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::add_p(),
                    &[s_dim.clone(), s_columns.clone()],
                    provider,
                )?,
                diff_bind(
                    parent,
                    crate::_src::lax::lax::sub_p(),
                    &[s_dim.clone(), s_columns.clone()],
                    provider,
                )?,
            ],
            provider,
        )?;
        let s_dtype = diff_dtype(provider, &s)?;
        let k_s = diff_shape(provider, &s)?[s_rank - 1];
        let eye_k = diff_eye(parent, s_dtype, k_s, provider)?;
        let one = diff_scalar(1.0, s_dtype)?;
        let f = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::div_p(),
                    &[one, diff_bind(parent, crate::_src::lax::lax::add_p(), &[s_diffs, eye_k.clone()], provider)?],
                    provider,
                )?,
                eye_k,
            ],
            provider,
        )?;

        let dss = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[diff_convert(parent, &s_dim, a_dtype, provider)?, ds_full.clone()],
            provider,
        )?;
        let sds = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[diff_convert(parent, &s_columns, a_dtype, provider)?, ds_full.clone()],
            provider,
        )?;

        let zero_s = diff_scalar(0.0, s_dtype)?;
        let s_zeros = diff_convert(
            parent,
            &diff_bind(
                parent,
                crate::_src::lax::lax::eq_p(),
                &[s.clone(), zero_s],
                provider,
            )?,
            s_dtype,
            provider,
        )?;
        let s_inv = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::div_p(),
                    &[
                        diff_scalar(1.0, s_dtype)?,
                        diff_bind(
                            parent,
                            crate::_src::lax::lax::add_p(),
                            &[s.clone(), s_zeros.clone()],
                            provider,
                        )?,
                    ],
                    provider,
                )?,
                s_zeros,
            ],
            provider,
        )?;
        let s_inv_mat = diff_construct_diagonal(parent, &s_inv, provider)?;
        let half = diff_scalar(0.5, a_dtype)?;
        let dudv_diag = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::mul_p(),
                    &[
                        half,
                        diff_bind(
                            parent,
                            crate::_src::lax::lax::sub_p(),
                            &[
                                ds_full.clone(),
                                diff_hermitian(parent, &ds_full, provider)?,
                            ],
                            provider,
                        )?,
                    ],
                    provider,
                )?,
                diff_convert(parent, &s_inv_mat, a_dtype, provider)?,
            ],
            provider,
        )?;

        let f_cast = diff_convert(parent, &f, a_dtype, provider)?;
        let du = diff_matmul(
            parent,
            &u,
            &diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::mul_p(),
                        &[
                            f_cast.clone(),
                            diff_bind(
                                parent,
                                crate::_src::lax::lax::add_p(),
                                &[
                                    dss.clone(),
                                    diff_hermitian(parent, &dss, provider)?,
                                ],
                                provider,
                            )?,
                        ],
                        provider,
                    )?,
                    dudv_diag,
                ],
                provider,
            )?,
            provider,
        )?;
        let dv = diff_matmul(
            parent,
            &v,
            &diff_bind(
                parent,
                crate::_src::lax::lax::mul_p(),
                &[
                    f_cast,
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::add_p(),
                        &[sds.clone(), diff_hermitian(parent, &sds, provider)?],
                        provider,
                    )?,
                ],
                provider,
            )?,
            provider,
        )?;

        let mut du = du;
        let mut dv = dv;
        let s_dim_cast = diff_convert(parent, &s_dim, a_dtype, provider)?;
        if m > n {
            let dav = diff_matmul(parent, a_dot, &v, provider)?;
            let projected = diff_matmul(parent, &ut, &dav, provider)?;
            let projected = diff_matmul(parent, &u, &projected, provider)?;
            du = diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    du,
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::div_p(),
                        &[diff_bind(parent, crate::_src::lax::lax::sub_p(), &[dav, projected], provider)?, s_dim_cast.clone()],
                        provider,
                    )?,
                ],
                provider,
            )?;
        }
        if n > m {
            let dahu = diff_matmul(
                parent,
                &diff_hermitian(parent, a_dot, provider)?,
                &u,
                provider,
            )?;
            let projected = diff_matmul(parent, &vt, &dahu, provider)?;
            let projected = diff_matmul(parent, &v, &projected, provider)?;
            dv = diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    dv,
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::div_p(),
                        &[diff_bind(parent, crate::_src::lax::lax::sub_p(), &[dahu, projected], provider)?, s_dim_cast],
                        provider,
                    )?,
                ],
                provider,
            )?;
        }

        Ok((
            diff_pack(vec![s, u, vt]),
            diff_pack(vec![ds, du, diff_hermitian(parent, &dv, provider)?]),
        ))
    })
}

/// Parameters of `qr_p` (`pivoting`, `full_matrices`, `use_magma`).
fn qr_params(pivoting: bool, full_matrices: bool, use_magma: bool) -> JaxprParams {
    diff_params(vec![
        ("pivoting", Arc::new(pivoting) as CoreIrValue),
        ("full_matrices", Arc::new(full_matrices) as CoreIrValue),
        ("use_magma", Arc::new(use_magma) as CoreIrValue),
    ])
}

/// `qr_p.bind(x, pivoting=..., full_matrices=..., use_magma=...)`, returning
/// `(q, r)` and the column permutation when `pivoting`.
pub fn qr_prim(
    x: &CoreIrValue,
    pivoting: bool,
    full_matrices: bool,
    use_magma: bool,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    crate::_src::numpy::lax_numpy::apply_multi(
        qr_p(),
        std::slice::from_ref(x),
        qr_params(pivoting, full_matrices, use_magma),
    )
}

/// Source `_thin_qr_jvp` (JVP for `[..., m, n]` matrices with `m >= n`).
fn thin_qr_jvp(
    parent: Option<&CoreIrValue>,
    q: &CoreIrValue,
    r: &CoreIrValue,
    dx: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    // Right side solve by default.
    let dx_rinv =
        diff_triangular_solve(parent, r, dx, false, false, false, false, false, provider)?;
    let qt_dx_rinv = diff_matmul(
        parent,
        &diff_hermitian(parent, q, provider)?,
        &dx_rinv,
        provider,
    )?;
    let qt_lower = diff_tril(parent, &qt_dx_rinv, -1, provider)?;
    let mut do_ = diff_bind(
        parent,
        crate::_src::lax::lax::sub_p(),
        &[qt_lower.clone(), diff_hermitian(parent, &qt_lower, provider)?],
        provider,
    )?;

    // The following correction is necessary for complex inputs.
    let n = *diff_shape(provider, r)?.last().ok_or_else(|| {
        CoreIrError::Source(source_value_error("qr differentiation requires a matrix"))
    })?;
    let dtype = diff_dtype(provider, &qt_dx_rinv)?;
    let eye = diff_eye(parent, dtype, n, provider)?;
    let real_part = diff_convert(
        parent,
        &diff_real(parent, &qt_dx_rinv, provider)?,
        dtype,
        provider,
    )?;
    let correction = diff_bind(
        parent,
        crate::_src::lax::lax::mul_p(),
        &[
            eye,
            diff_bind(
                parent,
                crate::_src::lax::lax::sub_p(),
                &[qt_dx_rinv.clone(), real_part],
                provider,
            )?,
        ],
        provider,
    )?;
    do_ = diff_bind(parent, crate::_src::lax::lax::add_p(), &[do_, correction], provider)?;

    let dq = diff_bind(
        parent,
        crate::_src::lax::lax::add_p(),
        &[
            diff_matmul(
                parent,
                q,
                &diff_bind(
                    parent,
                    crate::_src::lax::lax::sub_p(),
                    &[do_.clone(), qt_dx_rinv.clone()],
                    provider,
                )?,
                provider,
            )?,
            dx_rinv,
        ],
        provider,
    )?;
    let dr = diff_matmul(
        parent,
        &diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[qt_dx_rinv, do_],
            provider,
        )?,
        r,
        provider,
    )?;
    Ok((dq, dr))
}

/// Source `qr_jvp_rule`.
pub(super) fn qr_jvp_rule() -> ad::JvpRule {
    Arc::new(|parent, primals, tangents, params, provider| {
        let x = &primals[0];
        let dx = &tangents[0];
        let pivoting = diff_param_bool(params, "pivoting")?.unwrap_or(false);
        let full_matrices = diff_param_bool(params, "full_matrices")?.unwrap_or(true);
        let outputs =
            diff_bind_multi(parent, qr_p(), std::slice::from_ref(x), params.clone(), provider)?;
        let q = outputs[0].clone();
        let r = outputs[1].clone();
        let p = outputs.get(2).cloned();
        if pivoting != p.is_some() {
            return Err(CoreIrError::Source(source_value_error(format!(
                "qr returned {} results for pivoting={pivoting}",
                outputs.len()
            ))));
        }

        let shape = diff_shape(provider, x)?;
        let rank = shape.len();
        if rank < 2 {
            return Err(CoreIrError::Source(source_value_error(
                "qr differentiation requires at least 2 dimensions",
            )));
        }
        let m = shape[rank - 2];
        let n = shape[rank - 1];
        let last_dim = rank - 1;

        let (x, dx) = if pivoting {
            let p = p.clone().expect("checked pivoting output");
            (
                diff_take_columns(parent, x, &p, provider)?,
                diff_take_columns(parent, dx, &p, provider)?,
            )
        } else {
            (x.clone(), dx.clone())
        };

        if m < n {
            // Wide matrix case: differentiate the square `X1 = Q R1` block and
            // propagate the unitary `Q` to `R2`.
            let x2 = diff_slice_last_two(parent, &x, (0, m), (m, n), provider)?;
            let dx1 = diff_slice_last_two(parent, &dx, (0, m), (0, m), provider)?;
            let dx2 = diff_slice_last_two(parent, &dx, (0, m), (m, n), provider)?;
            let r1 = diff_slice_last_two(parent, &r, (0, m), (0, m), provider)?;
            let (dq, dr1) = thin_qr_jvp(parent, &q, &r1, &dx1, provider)?;
            let dr2 = diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    diff_matmul(parent, &diff_hermitian(parent, &dq, provider)?, &x2, provider)?,
                    diff_matmul(parent, &diff_hermitian(parent, &q, provider)?, &dx2, provider)?,
                ],
                provider,
            )?;
            let dr = diff_concatenate(parent, &[dr1, dr2], last_dim, provider)?;
            return Ok(if pivoting {
                let p = p.expect("checked pivoting output");
                (
                    diff_pack(vec![q, r, p.clone()]),
                    diff_pack(vec![dq, dr, ad::p2tz_core(&p, provider)?]),
                )
            } else {
                (diff_pack(vec![q, r]), diff_pack(vec![dq, dr]))
            });
        }

        let q_mn = if full_matrices {
            diff_slice_last_two(parent, &q, (0, m), (0, n), provider)?
        } else {
            q.clone()
        };
        let r_nn = if full_matrices {
            diff_slice_last_two(parent, &r, (0, n), (0, n), provider)?
        } else {
            r.clone()
        };
        let (dq_mn, dr_nn) = thin_qr_jvp(parent, &q_mn, &r_nn, &dx, provider)?;

        let (dq, dr) = if !full_matrices || m == n {
            (dq_mn, dr_nn)
        } else {
            let q_nn = diff_slice_last_two(parent, &q_mn, (0, n), (0, n), provider)?;
            let q_pn = diff_slice_last_two(parent, &q_mn, (n, m), (0, n), provider)?;
            let q_mp = diff_slice_last_two(parent, &q, (0, m), (n, m), provider)?;
            let dq_nn = diff_slice_last_two(parent, &dq_mn, (0, n), (0, n), provider)?;
            let dq_pn = diff_slice_last_two(parent, &dq_mn, (n, m), (0, n), provider)?;

            // Eq 33: Z_pn = Q_pn @ (Q_nn - I)^{-1}, computed with a linear solve.
            let dtype = diff_dtype(provider, &q_nn)?;
            let identity = diff_eye(parent, dtype, n, provider)?;
            let q_nn_minus_i = diff_bind(
                parent,
                crate::_src::lax::lax::sub_p(),
                &[q_nn, identity],
                provider,
            )?;
            let z_pn_h = diff_solve(
                parent,
                &diff_hermitian(parent, &q_nn_minus_i, provider)?,
                &diff_hermitian(parent, &q_pn, provider)?,
                provider,
            )?;
            let z_pn = diff_hermitian(parent, &z_pn_h, provider)?;

            // Eq 32.
            let dq_mp = diff_bind(
                parent,
                crate::_src::lax::lax::sub_p(),
                &[
                    diff_matmul(parent, &dq_mn, &z_pn_h, provider)?,
                    diff_matmul(
                        parent,
                        &diff_bind(
                            parent,
                            crate::_src::lax::lax::add_p(),
                            &[
                                q_mn,
                                diff_matmul(parent, &q_mp, &z_pn, provider)?,
                            ],
                            provider,
                        )?,
                        &diff_hermitian(
                            parent,
                            &diff_bind(
                                parent,
                                crate::_src::lax::lax::sub_p(),
                                &[
                                    dq_pn,
                                    diff_matmul(parent, &z_pn, &dq_nn, provider)?,
                                ],
                                provider,
                            )?,
                            provider,
                        )?,
                        provider,
                    )?,
                ],
                provider,
            )?;
            let dq = diff_concatenate(parent, &[dq_mn, dq_mp], last_dim, provider)?;

            let dr_dtype = diff_dtype(provider, &dr_nn)?;
            let mut zeros_shape = diff_shape(provider, &dr_nn)?;
            let zeros_rank = zeros_shape.len();
            zeros_shape[zeros_rank - 2] = m - n;
            let zeros = diff_broadcast(
                parent,
                &diff_scalar(0.0, dr_dtype)?,
                &zeros_shape,
                &[],
                provider,
            )?;
            let dr = diff_concatenate(parent, &[dr_nn, zeros], rank - 2, provider)?;
            (dq, dr)
        };

        Ok(if pivoting {
            let p = p.expect("checked pivoting output");
            (
                diff_pack(vec![q, r, p.clone()]),
                diff_pack(vec![dq, dr, ad::p2tz_core(&p, provider)?]),
            )
        } else {
            (diff_pack(vec![q, r]), diff_pack(vec![dq, dr]))
        })
    })
}
