use super::*;

// ---------------------------------------------------------------------------
// JVP rules (`jax/_src/lax/linalg.py`: `_lu_jvp_rule`, `qr_jvp_rule`,
// `_eigh_jvp_rule`, `_svd_jvp_rule` and their helpers). The source module
// assigns `ad.primitive_jvps[<prim>] = <rule>` next to each primitive
// definition; the primitive initializers below do the same.
// ---------------------------------------------------------------------------

use crate::_src::ndarray_host::is_complex_dtype;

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


mod rules;
pub use self::rules::*;
