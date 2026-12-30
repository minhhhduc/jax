//! Portable contracts from `jax/_src/lax/linalg.py`.
//!
//! Shape/rank validation and pivot bookkeeping stay in this layer. Matrix
//! decompositions remain delegated to the existing `faer`-backed SciPy and
//! NumPy providers below; GPU/TPU lowering is intentionally a provider seam.

use crate::_src::core::{source_value_error, source_type_error};
use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, JaxprTuple, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::interpreters::ad;

pub use crate::numpy::linalg::{det, inv, matrix_power, norm, solve};
pub use crate::scipy::linalg::solve_triangular;

/// Source `cholesky_p`: primitive for Cholesky factorization.
pub fn cholesky_p() -> &'static PrimitiveRef {
    static CHOLESKY_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("cholesky");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            if avals.len() != 1 {
                return Err(source_type_error("cholesky expects exactly 1 operand"));
            }
            let cmp = avals[0]
                .comparison()
                .ok_or_else(|| source_type_error("cholesky requires a shaped array"))?;
            let out_shape = cholesky_shape_rule(&cmp.shape)?;
            Ok(AbstractValueRef::new(ShapedArray::new(
                out_shape, cmp.dtype, false,
            )))
        });
        PrimitiveRef::new(primitive)
    });
    &CHOLESKY_P
}

fn real_basetype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 => DType::Float32,
        DType::Complex128 => DType::Float64,
        other => other,
    }
}

/// Source `svd_p`: singular value decomposition returning `(s, u, vt)`
/// (or `(s,)` when `compute_uv=False`).
pub fn svd_p() -> &'static PrimitiveRef {
    static SVD_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("svd");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("svd expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("svd requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "svd does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "Input 0 to svd must have rank at least 2, but got shape={shape:?}"
                    ))));
                }
                let guard = params.read().ok();
                let get_bool = |key: &str, default: bool| -> bool {
                    guard
                        .as_ref()
                        .and_then(|g| g.get(key))
                        .and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied())
                        .unwrap_or(default)
                };
                let full_matrices = get_bool("full_matrices", true);
                let compute_uv = get_bool("compute_uv", true);
                let batch = &shape[..shape.len() - 2];
                let m = shape[shape.len() - 2].clone();
                let n = shape[shape.len() - 1].clone();
                let k = m.clone().min(n.clone());
                let subset = guard
                    .as_ref()
                    .and_then(|g| g.get("subset_by_index").cloned())
                    .and_then(|value| {
                        (&*value as &dyn std::any::Any)
                            .downcast_ref::<Vec<i64>>()
                            .cloned()
                    });
                let mut rank = k.clone();
                if let Some(range) = &subset {
                    if full_matrices
                        && (BigInt::from(range[0]) != BigInt::from(0)
                            || BigInt::from(range[1]) != k)
                    {
                        return Err(CoreIrError::Source(SourceError::new(
                            SourceErrorClass::ValueError,
                            "full_matrices and subset_by_index cannot both be set",
                        )));
                    }
                    let width = BigInt::from((range[1] - range[0]).max(0));
                    rank = rank.min(width);
                }
                let mut s_shape: Vec<BigInt> = batch.to_vec();
                s_shape.push(rank.clone());
                let s_aval = AbstractValueRef::new(ShapedArray::new(
                    s_shape,
                    real_basetype(comparison.dtype),
                    false,
                ));
                if !compute_uv {
                    let outputs: Vec<CoreIrValue> =
                        vec![Arc::new(s_aval) as CoreIrValue];
                    return Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue);
                }
                let u_cols = if full_matrices { m.clone() } else { rank.clone() };
                let vt_rows = if full_matrices { n.clone() } else { rank };
                let mut u_shape: Vec<BigInt> = batch.to_vec();
                u_shape.push(m);
                u_shape.push(u_cols);
                let mut vt_shape: Vec<BigInt> = batch.to_vec();
                vt_shape.push(vt_rows);
                vt_shape.push(n);
                let u_aval = AbstractValueRef::new(ShapedArray::new(
                    u_shape,
                    comparison.dtype,
                    false,
                ));
                let vt_aval = AbstractValueRef::new(ShapedArray::new(
                    vt_shape,
                    comparison.dtype,
                    false,
                ));
                let outputs: Vec<CoreIrValue> = vec![
                    Arc::new(s_aval) as CoreIrValue,
                    Arc::new(u_aval) as CoreIrValue,
                    Arc::new(vt_aval) as CoreIrValue,
                ];
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        ad::register_jvp(&primitive, svd_jvp_rule());
        PrimitiveRef::new(primitive)
    });
    &SVD_P
}

fn scalar_i32(value: i32) -> CoreIrValue {
    std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            Vec::new(),
            crate::_src::ndarray_host::NdArrayStorage::I32(vec![value]),
        )
        .expect("scalar i32 shape"),
    ) as CoreIrValue
}

/// Solve `a @ x = b` (or `a^T @ x = b` when `transpose_a`) for matrix RHS.
/// `a` has shape `batch + [n, n]`, `b` has shape `batch + [n, k]`; uses the
/// `lu` primitive, row permutation gather, and `triangular_solve` primitives.
pub fn solve_matrix(
    a: &CoreIrValue,
    b: &CoreIrValue,
    transpose_a: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    let b_shape = crate::_src::numpy::lax_numpy::host_shape(b)?;
    let rank = a_shape.len();
    if rank < 2 || a_shape[rank - 2] != a_shape[rank - 1] {
        return Err(CoreIrError::Source(source_value_error("Input must be square")));
    }
    let n = a_shape[rank - 1];
    let batch_shape = &a_shape[..rank - 2];
    let batch: usize = batch_shape.iter().product();
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(b)?;
    if batch == 0 || n == 0 {
        return crate::_src::numpy::array_creation::zeros(&b_shape, dtype);
    }
    let k = b_shape[b_shape.len() - 1];
    let a_input = if transpose_a {
        crate::_src::numpy::lax_numpy::matrix_transpose(a)?
    } else {
        a.clone()
    };
    let (lu_factor, _pivots, permutation) = lu(&a_input)?;

    // Apply the row permutation `b_perm[..., i, :] = b[..., perm[..., i], :]`
    // by flattening the batch into the gather index space.
    let b_flat = crate::_src::numpy::lax_numpy::reshape(
        b,
        &[(batch * n) as isize, k as isize],
    )?;
    let perm_flat = crate::_src::numpy::lax_numpy::reshape(
        &permutation,
        &[batch as isize, n as isize],
    )?;
    let batch_idx = crate::_src::lax::lax::iota(DType::Int32, &[batch, n], 0)?;
    let scaled = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::mul_p(),
        &batch_idx,
        &scalar_i32(n as i32),
    )?;
    let flat_idx = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::add_p(),
        &scaled,
        &perm_flat,
    )?;
    let start_indices = crate::_src::numpy::lax_numpy::reshape(
        &flat_idx,
        &[(batch * n) as isize, 1],
    )?;
    let dimension_numbers = crate::_src::lax::lax::GatherDimensionNumbers {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        operand_batching_dims: Vec::new(),
        start_indices_batching_dims: Vec::new(),
    };
    let gathered = crate::_src::lax::lax::gather(
        &b_flat,
        &start_indices,
        dimension_numbers,
        &[1, k],
        crate::_src::lax::lax::GatherScatterMode::Clip,
    )?;
    let b_shape_isize: Vec<isize> = b_shape.iter().map(|&d| d as isize).collect();
    let b_perm = crate::_src::numpy::lax_numpy::reshape(&gathered, &b_shape_isize)?;
    let y = triangular_solve_full(&lu_factor, &b_perm, true, true, false, false, true)?;
    triangular_solve_full(&lu_factor, &y, true, false, false, false, false)
}

/// Source `schur_p`: Schur decomposition returning `(T, Z)` (or `(T,)`).
pub fn schur_p() -> &'static PrimitiveRef {
    static SCHUR_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("schur");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("schur expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("schur requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "schur does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
                    return Err(CoreIrError::Source(source_value_error(format!(
                        "The input to schur must be a square matrix. Got shape {shape:?}."
                    ))));
                }
                let compute_vectors = params
                    .read()
                    .ok()
                    .and_then(|g| {
                        g.get("compute_schur_vectors").and_then(|v| {
                            (&**v as &dyn std::any::Any).downcast_ref::<bool>().copied()
                        })
                    })
                    .unwrap_or(true);
                if compute_vectors {
                    let outputs: Vec<CoreIrValue> = vec![
                        Arc::new(aval.clone()) as CoreIrValue,
                        Arc::new(aval) as CoreIrValue,
                    ];
                    Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
                } else {
                    let outputs: Vec<CoreIrValue> = vec![Arc::new(aval) as CoreIrValue];
                    Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
                }
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &SCHUR_P
}

/// `lax.linalg.schur(x, compute_schur_vectors=True)` returning `(T, Option<Z>)`.
pub fn schur(
    x: &CoreIrValue,
    compute_schur_vectors: bool,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let mut params = indexmap::IndexMap::new();
    params.insert(
        "compute_schur_vectors".to_owned(),
        Arc::new(compute_schur_vectors) as CoreIrValue,
    );
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(params));
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        schur_p(),
        std::slice::from_ref(x),
        params,
    )?;
    if compute_schur_vectors {
        if outputs.len() != 2 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "schur returned {} results but two were expected",
                outputs.len()
            ))));
        }
        Ok((outputs[0].clone(), Some(outputs[1].clone())))
    } else {
        if outputs.len() != 1 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "schur returned {} results but one was expected",
                outputs.len()
            ))));
        }
        Ok((outputs[0].clone(), None))
    }
}

/// `lax.linalg.svd(x, full_matrices, compute_uv)`: returns `(u, s, vt)` with
/// `None` for the vector outputs when `compute_uv` is false.
pub fn svd(
    x: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    svd_with_options(x, full_matrices, compute_uv, None)
}

/// `lax.linalg.svd` with Python's `subset_by_index` option.
pub fn svd_with_options(
    x: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
    subset_by_index: Option<(i64, i64)>,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let mut params = indexmap::IndexMap::new();
    params.insert("full_matrices".to_owned(), Arc::new(full_matrices) as CoreIrValue);
    params.insert("compute_uv".to_owned(), Arc::new(compute_uv) as CoreIrValue);
    if let Some((start, stop)) = subset_by_index {
        params.insert(
            "subset_by_index".to_owned(),
            Arc::new(vec![start, stop]) as CoreIrValue,
        );
    }
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(params));
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        svd_p(),
        std::slice::from_ref(x),
        params,
    )?;
    if compute_uv {
        if outputs.len() != 3 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "svd returned {} results but three were expected",
                outputs.len()
            ))));
        }
        Ok((
            Some(outputs[1].clone()),
            outputs[0].clone(),
            Some(outputs[2].clone()),
        ))
    } else {
        if outputs.len() != 1 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "svd returned {} results but one was expected",
                outputs.len()
            ))));
        }
        Ok((None, outputs[0].clone(), None))
    }
}

/// Source `eigh_p`: Hermitian eigendecomposition returning `(v, w)`.
pub fn eigh_p() -> &'static PrimitiveRef {
    static EIGH_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("eigh");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("eigh expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("eigh requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "eigh does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
                    return Err(CoreIrError::Source(source_value_error(format!(
                        "Argument to symmetric eigendecomposition must have shape [..., n, n], got shape {shape:?}"
                    ))));
                }
                let n = shape[shape.len() - 1].clone();
                let subset = params
                    .read()
                    .ok()
                    .and_then(|guard| guard.get("subset_by_index").cloned())
                    .and_then(|value| {
                        (&*value as &dyn std::any::Any)
                            .downcast_ref::<Vec<i64>>()
                            .cloned()
                    });
                let d = subset
                    .as_ref()
                    .filter(|range| range.len() == 2)
                    .map(|range| BigInt::from(range[1] - range[0]))
                    .unwrap_or(n);
                let mut w_shape: Vec<BigInt> = shape[..shape.len() - 2].to_vec();
                w_shape.push(d);
                let w_aval = AbstractValueRef::new(ShapedArray::new(
                    w_shape,
                    real_basetype(comparison.dtype),
                    false,
                ));
                let outputs: Vec<CoreIrValue> = vec![
                    Arc::new(aval.clone()) as CoreIrValue,
                    Arc::new(w_aval) as CoreIrValue,
                ];
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        ad::register_jvp(&primitive, eigh_jvp_rule());
        PrimitiveRef::new(primitive)
    });
    &EIGH_P
}

/// `lax.linalg.eigh(x, lower=True, symmetrize_input=True)`: returns `(v, w)`.
pub fn eigh(
    x: &CoreIrValue,
    lower: bool,
    symmetrize_input: bool,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    eigh_with_options(x, lower, symmetrize_input, true, None)
}

/// `lax.linalg.eigh` with Python's keyword-only option set.
pub fn eigh_with_options(
    x: &CoreIrValue,
    lower: bool,
    symmetrize_input: bool,
    sort_eigenvalues: bool,
    subset_by_index: Option<(i64, i64)>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let input = if symmetrize_input {
        symmetrize(x)?
    } else {
        x.clone()
    };
    let mut params = indexmap::IndexMap::new();
    params.insert("lower".to_owned(), Arc::new(lower) as CoreIrValue);
    params.insert(
        "sort_eigenvalues".to_owned(),
        Arc::new(sort_eigenvalues) as CoreIrValue,
    );
    if let Some((start, stop)) = subset_by_index {
        params.insert(
            "subset_by_index".to_owned(),
            Arc::new(vec![start, stop]) as CoreIrValue,
        );
    }
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(params));
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        eigh_p(),
        std::slice::from_ref(&input),
        params,
    )?;
    if outputs.len() != 2 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "eigh returned {} results but two were expected",
            outputs.len()
        ))));
    }
    Ok((outputs[0].clone(), outputs[1].clone()))
}

/// Source `eig_p`: general eigendecomposition returning eigenvalues and
/// optional left/right eigenvectors.
pub fn eig_p() -> &'static PrimitiveRef {
    static EIG_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("eig");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("eig expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("eig requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "eig does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
                    return Err(CoreIrError::Source(source_value_error(format!(
                        "The input to eig must be a square matrix. Got shape {shape:?}."
                    ))));
                }
                let compute_left =
                    crate::_src::lax::lax::param_bool(params, "compute_left_eigenvectors").map_err(CoreIrError::Source)?.unwrap_or(true);
                let compute_right =
                    crate::_src::lax::lax::param_bool(params, "compute_right_eigenvectors").map_err(CoreIrError::Source)?.unwrap_or(true);
                let complex_dtype = crate::_src::dtypes::to_complex_dtype(comparison.dtype);
                let w_aval = AbstractValueRef::new(ShapedArray::new(
                    shape[..shape.len() - 1].to_vec(),
                    complex_dtype,
                    false,
                ));
                let vec_aval = AbstractValueRef::new(ShapedArray::new(
                    shape.clone(),
                    complex_dtype,
                    false,
                ));
                let mut outputs: Vec<CoreIrValue> = vec![Arc::new(w_aval) as CoreIrValue];
                if compute_left {
                    outputs.push(Arc::new(vec_aval.clone()) as CoreIrValue);
                }
                if compute_right {
                    outputs.push(Arc::new(vec_aval) as CoreIrValue);
                }
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &EIG_P
}

/// `lax.linalg.eig(x, compute_left_eigenvectors, compute_right_eigenvectors)`.
pub fn eig(
    x: &CoreIrValue,
    compute_left_eigenvectors: bool,
    compute_right_eigenvectors: bool,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let mut params = indexmap::IndexMap::new();
    params.insert(
        "compute_left_eigenvectors".to_owned(),
        Arc::new(compute_left_eigenvectors) as CoreIrValue,
    );
    params.insert(
        "compute_right_eigenvectors".to_owned(),
        Arc::new(compute_right_eigenvectors) as CoreIrValue,
    );
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(params));
    crate::_src::numpy::lax_numpy::apply_multi(eig_p(), std::slice::from_ref(x), params)
}

/// Source `geqrf_p`: Householder QR factorization returning `(packed_reflectors, taus)`.
pub fn geqrf_p() -> &'static PrimitiveRef {
    static GEQRF_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("geqrf");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], _params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("geqrf expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("geqrf requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "geqrf does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "Input 0 to geqrf must have rank at least 2, but got shape={shape:?}"
                    ))));
                }
                let m = shape[shape.len() - 2].clone();
                let n = shape[shape.len() - 1].clone();
                let k = m.min(n);
                let mut tau_shape: Vec<BigInt> = shape[..shape.len() - 2].to_vec();
                tau_shape.push(k);
                let tau_aval = AbstractValueRef::new(ShapedArray::new(
                    tau_shape,
                    comparison.dtype,
                    false,
                ));
                let outputs: Vec<CoreIrValue> = vec![
                    Arc::new(aval.clone()) as CoreIrValue,
                    Arc::new(tau_aval) as CoreIrValue,
                ];
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &GEQRF_P
}

/// `lax.linalg.geqrf(a)`: returns `(packed_reflectors, taus)`.
pub fn geqrf(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        geqrf_p(),
        std::slice::from_ref(a),
        JaxprParams::default(),
    )?;
    if outputs.len() != 2 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "geqrf returned {} results but two were expected",
            outputs.len()
        ))));
    }
    Ok((outputs[0].clone(), outputs[1].clone()))
}

/// Source `householder_product_p`: builds Q from packed Householder reflectors.
pub fn householder_product_p() -> &'static PrimitiveRef {
    static HH_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("householder_product");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            if avals.len() != 2 {
                return Err(source_type_error("householder_product expects 2 operands"));
            }
            let a_cmp = avals[0]
                .comparison()
                .ok_or_else(|| source_type_error("householder_product requires shaped operands"))?;
            let taus_cmp = avals[1]
                .comparison()
                .ok_or_else(|| source_type_error("householder_product requires shaped operands"))?;
            let a_shape = &a_cmp.shape;
            if a_shape.len() < 2 {
                return Err(source_type_error(format!(
                    "Input 0 to householder_product must have rank at least 2, but got shape={a_shape:?}"
                )));
            }
            let m = a_shape[a_shape.len() - 2].clone();
            let n = a_shape[a_shape.len() - 1].clone();
            if m < n {
                return Err(source_value_error(format!(
                    "The first argument to householder_product must have at least as many rows as columns, got shape {a_shape:?}"
                )));
            }
            let k = taus_cmp
                .shape
                .last()
                .cloned()
                .unwrap_or_else(|| BigInt::from(0));
            if k > m.clone().min(n) {
                return Err(source_value_error(
                    "The second argument to householder_product must not have more rows than the minimum of the first argument's rows and columns.",
                ));
            }
            Ok(avals[0].clone())
        });
        PrimitiveRef::new(primitive)
    });
    &HH_P
}

/// `lax.linalg.householder_product(a, taus)`.
pub fn householder_product(
    a: &CoreIrValue,
    taus: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::numpy::lax_numpy::apply(
        householder_product_p(),
        &[a.clone(), taus.clone()],
        JaxprParams::default(),
    )
}

/// Source `lu_p`: LU decomposition returning `(lu, pivots, permutation)`.
pub fn lu_p() -> &'static PrimitiveRef {
    static LU_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("lu");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], _params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("lu expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("lu requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "lu does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "Input 0 to lu must have rank at least 2, but got shape={shape:?}"
                    ))));
                }
                let m = shape[shape.len() - 2].clone();
                let n = shape[shape.len() - 1].clone();
                let k = m.clone().min(n);
                let mut pivot_shape: Vec<BigInt> = shape[..shape.len() - 2].to_vec();
                pivot_shape.push(k);
                let mut perm_shape: Vec<BigInt> = shape[..shape.len() - 2].to_vec();
                perm_shape.push(m);
                let outputs: Vec<CoreIrValue> = vec![
                    Arc::new(aval.clone()) as CoreIrValue,
                    Arc::new(AbstractValueRef::new(ShapedArray::new(
                        pivot_shape,
                        DType::Int32,
                        false,
                    ))) as CoreIrValue,
                    Arc::new(AbstractValueRef::new(ShapedArray::new(
                        perm_shape,
                        DType::Int32,
                        false,
                    ))) as CoreIrValue,
                ];
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        ad::register_jvp(&primitive, lu_jvp_rule());
        PrimitiveRef::new(primitive)
    });
    &LU_P
}

/// Source `triangular_solve_p`: primitive for triangular linear solve.
pub fn triangular_solve_p() -> &'static PrimitiveRef {
    static TRI_SOLVE_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("triangular_solve");
        crate::_src::lax::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            if avals.len() != 2 {
                return Err(source_type_error("triangular_solve expects 2 operands"));
            }
            let cmp = avals[1]
                .comparison()
                .ok_or_else(|| source_type_error("triangular_solve requires a shaped rhs"))?;
            Ok(AbstractValueRef::new(ShapedArray::new(
                cmp.shape.clone(),
                cmp.dtype,
                false,
            )))
        });
        PrimitiveRef::new(primitive)
    });
    &TRI_SOLVE_P
}

/// Bind `cholesky_p` preserving the `lower` flag.
pub fn cholesky_prim(
    a: &crate::_src::core::CoreIrValue,
    lower: bool,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let params = Arc::new(std::sync::RwLock::new(indexmap::IndexMap::new()));
    params.write().expect("cholesky params lock poisoned").insert(
        "lower".to_owned(),
        Arc::new(lower) as crate::_src::core::CoreIrValue,
    );
    // `apply` binds into an active trace, compiles through StableHLO on a device, and
    // otherwise runs the host kernel — one entry point for every operand kind.
    crate::_src::numpy::lax_numpy::apply(cholesky_p(), std::slice::from_ref(a), params)
}

/// Source `geqp3_p`: column-pivoted Householder QR returning `(a, jpvt, taus)`.
pub fn geqp3_p() -> &'static PrimitiveRef {
    static GEQP3_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("geqp3");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], _params: &JaxprParams| {
                if args.len() != 2 {
                    return Err(CoreIrError::Source(source_type_error("geqp3 expects exactly 2 operands")));
                }
                let a_aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let j_aval = crate::_src::lax::lax::value_as_aval(&args[1])?;
                let a_cmp = a_aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("geqp3 requires shaped operands"))
                })?;
                let j_cmp = j_aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("geqp3 requires shaped operands"))
                })?;
                if !matches!(
                    a_cmp.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "geqp3 does not accept dtype {:?}",
                        a_cmp.dtype
                    ))));
                }
                if j_cmp.dtype != DType::Int32 {
                    return Err(CoreIrError::Source(source_type_error(
                        "geqp3 expects int32 jpvt",
                    )));
                }
                let rank = a_cmp.shape.len();
                if rank < 2 {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "Input 0 to geqp3 must have rank at least 2, but got shape={:?}",
                        a_cmp.shape
                    ))));
                }
                let batch = &a_cmp.shape[..rank - 2];
                let m = a_cmp.shape[rank - 2].clone();
                let n = a_cmp.shape[rank - 1].clone();
                let mut expected_j = batch.to_vec();
                expected_j.push(n.clone());
                if j_cmp.shape != expected_j {
                    return Err(CoreIrError::Source(source_value_error(format!(
                        "geqp3 jpvt shape {:?} does not match expected {:?}",
                        j_cmp.shape, expected_j
                    ))));
                }
                let mut tau_shape = batch.to_vec();
                tau_shape.push(m.min(n));
                let tau_aval = AbstractValueRef::new(ShapedArray::new(
                    tau_shape,
                    a_cmp.dtype,
                    false,
                ));
                let outputs: Vec<CoreIrValue> = vec![
                    Arc::new(a_aval) as CoreIrValue,
                    Arc::new(j_aval) as CoreIrValue,
                    Arc::new(tau_aval) as CoreIrValue,
                ];
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        PrimitiveRef::new(primitive)
    });
    &GEQP3_P
}

/// `lax.linalg.geqp3(a, jpvt)`: returns `(a_out, jpvt_out, taus)`.
pub fn geqp3(
    a: &CoreIrValue,
    jpvt: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        geqp3_p(),
        &[a.clone(), jpvt.clone()],
        JaxprParams::default(),
    )?;
    if outputs.len() != 3 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "geqp3 returned {} results but three were expected",
            outputs.len()
        ))));
    }
    Ok((outputs[0].clone(), outputs[1].clone(), outputs[2].clone()))
}

/// `lax.linalg.qr(x, pivoting=True, full_matrices)` (`jax/_src/lax/linalg.py::_qr_lowering`).
pub fn qr_pivoted(
    x: &CoreIrValue,
    full_matrices: bool,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "Input 0 to qr must have rank at least 2, but got shape={shape:?}"
        ))));
    }
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    if !matches!(
        dtype,
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(CoreIrError::Source(source_type_error(format!(
            "qr does not accept dtype {dtype:?}"
        ))));
    }
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let batch_shape = &shape[..rank - 2];
    let k = if full_matrices { m } else { m.min(n) };
    if m == 0 || n == 0 {
        let rows = crate::_src::lax::lax::iota(DType::Int32, &[m, k], 0)?;
        let cols = crate::_src::lax::lax::iota(DType::Int32, &[m, k], 1)?;
        let eye_mask = crate::_src::lax::lax::eq(&rows, &cols)?;
        let eye = crate::_src::numpy::lax_numpy::astype(&eye_mask, dtype)?;
        let mut q_shape = batch_shape.to_vec();
        q_shape.push(m);
        q_shape.push(k);
        let q = if batch_shape.is_empty() {
            eye
        } else {
            crate::_src::lax::lax::broadcast_in_dim(&eye, &q_shape, &[rank - 2, rank - 1])?
        };
        let mut r_shape = batch_shape.to_vec();
        r_shape.push(k);
        r_shape.push(n);
        let r = crate::_src::numpy::array_creation::zeros(&r_shape, dtype)?;
        let mut p_shape = batch_shape.to_vec();
        p_shape.push(n);
        let p = crate::_src::numpy::array_creation::zeros(&p_shape, DType::Int32)?;
        return Ok((q, r, p));
    }
    let mut jpvt_shape = batch_shape.to_vec();
    jpvt_shape.push(n);
    let jpvt = crate::_src::numpy::array_creation::zeros(&jpvt_shape, DType::Int32)?;
    let (r_raw, jpvt_out, taus) = geqp3(x, &jpvt)?;
    let p = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::add_p(),
        &jpvt_out,
        &scalar_i32(-1),
    )?;
    let slice_last2 = |rows_end: usize, cols_end: usize| -> Result<CoreIrValue, CoreIrError> {
        let mut limits = shape.clone();
        limits[rank - 2] = rows_end;
        limits[rank - 1] = cols_end;
        crate::_src::lax::lax::slice(&r_raw, &vec![0usize; rank], &limits, None)
    };
    let q = if m < n {
        let rr = slice_last2(m, m)?;
        householder_product(&rr, &taus)?
    } else if full_matrices {
        let mut config: Vec<(isize, isize, isize)> = vec![(0, 0, 0); rank];
        config[rank - 1] = (0, (m - n) as isize, 0);
        let zero = crate::_src::numpy::array_creation::zeros(&[], dtype)?;
        let padded = crate::_src::lax::lax::pad(&r_raw, &zero, &config)?;
        householder_product(&padded, &taus)?
    } else {
        householder_product(&r_raw, &taus)?
    };
    let r = if m >= n && !full_matrices {
        slice_last2(n, n)?
    } else {
        r_raw.clone()
    };
    let r_upper = crate::_src::numpy::lax_numpy::triu(&r, 0)?;
    Ok((q, r_upper, p))
}

/// `lax.linalg.qr(x, full_matrices=True)` (`jax/_src/lax/linalg.py::_qr_lowering`),
/// composed of `geqrf` and `householder_product` (non-pivoted).
pub fn qr(
    x: &CoreIrValue,
    full_matrices: bool,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "Input 0 to qr must have rank at least 2, but got shape={shape:?}"
        ))));
    }
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    if !matches!(
        dtype,
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(CoreIrError::Source(source_type_error(format!(
            "qr does not accept dtype {dtype:?}"
        ))));
    }
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let batch_shape = &shape[..rank - 2];
    if m == 0 || n == 0 {
        let k = if full_matrices { m } else { m.min(n) };
        let rows = crate::_src::lax::lax::iota(DType::Int32, &[m, k], 0)?;
        let cols = crate::_src::lax::lax::iota(DType::Int32, &[m, k], 1)?;
        let eye_mask = crate::_src::lax::lax::eq(&rows, &cols)?;
        let eye = crate::_src::numpy::lax_numpy::astype(&eye_mask, dtype)?;
        let mut q_shape = batch_shape.to_vec();
        q_shape.push(m);
        q_shape.push(k);
        let q = if batch_shape.is_empty() {
            eye
        } else {
            crate::_src::lax::lax::broadcast_in_dim(
                &eye,
                &q_shape,
                &[rank - 2, rank - 1],
            )?
        };
        let mut r_shape = batch_shape.to_vec();
        r_shape.push(k);
        r_shape.push(n);
        let r = crate::_src::numpy::array_creation::zeros(&r_shape, dtype)?;
        return Ok((q, r));
    }
    let outputs = qr_prim(x, false, full_matrices, false)?;
    if outputs.len() != 2 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "qr returned {} results but two were expected",
            outputs.len()
        ))));
    }
    Ok((outputs[0].clone(), outputs[1].clone()))
}

/// Source `qr_p`: QR decomposition returning `(q, r)` (and the column
/// permutation when `pivoting`). The public [`qr`]/[`qr_pivoted`] helpers
/// compose `geqrf`/`geqp3` with `householder_product` directly; this primitive
/// exists for the source's differentiation rule (`qr_jvp_rule`).
pub fn qr_p() -> &'static PrimitiveRef {
    static QR_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("qr");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(source_type_error("qr expects exactly 1 operand")));
                }
                let aval = crate::_src::lax::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(source_type_error("qr requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "qr does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(source_type_error(format!(
                        "Input 0 to qr must have rank at least 2, but got shape={shape:?}"
                    ))));
                }
                let pivoting = crate::_src::lax::lax::param_bool(params, "pivoting")
                    .map_err(CoreIrError::Source)?
                    .unwrap_or(false);
                let full_matrices = crate::_src::lax::lax::param_bool(params, "full_matrices")
                    .map_err(CoreIrError::Source)?
                    .unwrap_or(true);
                let batch = &shape[..shape.len() - 2];
                let m = shape[shape.len() - 2].clone();
                let n = shape[shape.len() - 1].clone();
                let k = if full_matrices {
                    m.clone()
                } else {
                    m.clone().min(n.clone())
                };
                let mut q_shape = batch.to_vec();
                q_shape.push(m);
                q_shape.push(k.clone());
                let mut r_shape = batch.to_vec();
                r_shape.push(k);
                r_shape.push(n.clone());
                let mut outputs: Vec<CoreIrValue> = vec![
                    Arc::new(AbstractValueRef::new(ShapedArray::new(
                        q_shape,
                        comparison.dtype,
                        false,
                    ))) as CoreIrValue,
                    Arc::new(AbstractValueRef::new(ShapedArray::new(
                        r_shape,
                        comparison.dtype,
                        false,
                    ))) as CoreIrValue,
                ];
                if pivoting {
                    let mut p_shape = batch.to_vec();
                    p_shape.push(n);
                    outputs.push(Arc::new(AbstractValueRef::new(ShapedArray::new(
                        p_shape,
                        DType::Int32,
                        false,
                    ))) as CoreIrValue);
                }
                Ok(Arc::new(JaxprTuple::new(outputs)) as CoreIrValue)
            },
        ));
        ad::register_jvp(&primitive, qr_jvp_rule());
        PrimitiveRef::new(primitive)
    });
    &QR_P
}

/// `lax.linalg.lu(x)` (`jax/_src/lax/linalg.py`): binds `lu_p`, returning
/// `(packed LU, 0-based pivots, permutation)`.
pub fn lu(
    x: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        lu_p(),
        std::slice::from_ref(x),
        JaxprParams::default(),
    )?;
    if outputs.len() != 3 {
        return Err(CoreIrError::Source(source_value_error(format!(
            "lu returned {} results but three were expected",
            outputs.len()
        ))));
    }
    Ok((outputs[0].clone(), outputs[1].clone(), outputs[2].clone()))
}

/// `lax.linalg.cholesky(x, symmetrize_input=True)`: symmetrize (when requested), bind
/// `cholesky_p` with `lower=True`, then mask to the lower triangle (`jax/_src/lax/linalg.py`).
pub fn cholesky(
    x: &crate::_src::core::CoreIrValue,
    symmetrize_input: bool,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let input = if symmetrize_input {
        symmetrize(x)?
    } else {
        x.clone()
    };
    let factor = cholesky_prim(&input, true)?;
    crate::_src::numpy::lax_numpy::tril(&factor, 0)
}

/// `(x + x^H) / 2` over the last two axes.
/// Symmetrize a matrix over its last two axes (`(x + x^H) / 2`) preserving exact dtype.
pub fn symmetrize(
    x: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let hermitian = conj_last_two(x)?;
    let sum = crate::_src::lax::lax::add(x, &hermitian)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let real = match dtype {
        crate::_src::dtypes::DType::Float64 | crate::_src::dtypes::DType::Complex128 => {
            crate::_src::dtypes::DType::Float64
        }
        _ => crate::_src::dtypes::DType::Float32,
    };
    let real_two = linalg_scalar(2.0, real)?;
    let two = if matches!(
        dtype,
        crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128
    ) {
        crate::_src::lax::lax::complex(&real_two, &linalg_scalar(0.0, real)?)?
    } else {
        real_two
    };
    let shape = crate::_src::numpy::lax_numpy::host_shape(&sum)?;
    let two_b = if shape.is_empty() {
        two
    } else {
        crate::_src::lax::lax::broadcast_in_dim(&two, &shape, &[])?
    };
    crate::_src::lax::lax::div(&sum, &two_b)
}

/// Conjugate transpose of the last two axes (`_H` in `jax/_src/lax/linalg.py`).
pub fn conj_last_two(
    x: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let transposed = crate::_src::numpy::lax_numpy::matrix_transpose(x)?;
    crate::_src::numpy::ufuncs::conj(&transposed)
}

/// Rank-0 constant of a real `dtype`.
fn linalg_scalar(
    value: f64,
    dtype: crate::_src::dtypes::DType,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
    let storage = if matches!(dtype, crate::_src::dtypes::DType::Float64) {
        NdArrayStorage::F64(vec![value])
    } else {
        NdArrayStorage::F32(vec![value as f32])
    };
    let array = NdArrayValue::from_storage(Vec::new(), storage).map_err(|error| {
        crate::_src::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            error.to_string(),
        ))
    })?;
    Ok(Arc::new(array) as crate::_src::core::CoreIrValue)
}

/// Bind `triangular_solve_p` preserving all solver options.
pub fn triangular_solve_prim(
    a: &crate::_src::core::CoreIrValue,
    b: &crate::_src::core::CoreIrValue,
    lower: bool,
    unit_diagonal: bool,
    transpose_a: bool,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    triangular_solve_full(a, b, true, lower, transpose_a, false, unit_diagonal)
}

/// Full `triangular_solve` binder including `left_side` and `conjugate_a`.
#[allow(clippy::too_many_arguments)]
pub fn triangular_solve_full(
    a: &crate::_src::core::CoreIrValue,
    b: &crate::_src::core::CoreIrValue,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    let params = Arc::new(std::sync::RwLock::new(indexmap::IndexMap::new()));
    {
        let mut g = params.write().expect("triangular_solve params lock poisoned");
        g.insert(
            "left_side".to_owned(),
            Arc::new(left_side) as crate::_src::core::CoreIrValue,
        );
        g.insert(
            "lower".to_owned(),
            Arc::new(lower) as crate::_src::core::CoreIrValue,
        );
        g.insert(
            "unit_diagonal".to_owned(),
            Arc::new(unit_diagonal) as crate::_src::core::CoreIrValue,
        );
        g.insert(
            "transpose_a".to_owned(),
            Arc::new(transpose_a) as crate::_src::core::CoreIrValue,
        );
        g.insert(
            "conjugate_a".to_owned(),
            Arc::new(conjugate_a) as crate::_src::core::CoreIrValue,
        );
    }
    crate::_src::numpy::lax_numpy::apply(
        triangular_solve_p(),
        &[Arc::clone(a), Arc::clone(b)],
        params,
    )
}



/// Source `linalg_shape_rule`'s portable rank and batch validation.
///
/// Returns the common batch shape and each operand's non-batch dimensions.
pub fn validate_linalg_shapes(
    name: &str,
    shapes: &[Vec<BigInt>],
    ranks: &[usize],
    supports_batching: bool,
) -> Result<(Vec<BigInt>, Vec<Vec<BigInt>>), SourceError> {
    if shapes.len() != ranks.len() {
        return Err(source_type_error(format!(
            "{name} expected {} inputs, got {}",
            ranks.len(),
            shapes.len()
        )));
    }
    let mut batch_ranks = Vec::with_capacity(shapes.len());
    let mut dims = Vec::with_capacity(shapes.len());
    for (index, (shape, rank)) in shapes.iter().zip(ranks).enumerate() {
        if shape.len() < *rank {
            return Err(source_type_error(format!(
                "Input {index} to {name} must have rank at least {rank}, but got shape={shape:?}"
            )));
        }
        if !supports_batching && shape.len() != *rank {
            return Err(source_type_error(format!(
                "Input {index} to {name} must have a rank of exactly {rank}, but got shape={shape:?}"
            )));
        }
        batch_ranks.push(shape.len() - rank);
        dims.push(shape[shape.len() - rank..].to_vec());
    }
    if let Some(first) = batch_ranks.first()
        && batch_ranks.iter().any(|rank| rank != first)
    {
        return Err(source_type_error(format!(
            "All inputs to {name} must have the same number of batch dimensions, but got {batch_ranks:?} batch dimensions for the inputs."
        )));
    }
    let batch_rank = batch_ranks.first().copied().unwrap_or(0);
    Ok((
        shapes
            .first()
            .map(|shape| shape[..batch_rank].to_vec())
            .unwrap_or_default(),
        dims,
    ))
}

/// Source `_cholesky_shape_rule`.
pub fn cholesky_shape_rule(shape: &[BigInt]) -> Result<Vec<BigInt>, SourceError> {
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(source_value_error(format!(
            "The input to cholesky must be a square matrix. Got shape {shape:?}."
        )));
    }
    Ok(shape.to_vec())
}

/// Source `_symmetric_product_shape_rule`.
pub fn symmetric_product_shape_rule(
    a_shape: &[BigInt],
    c_shape: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    if a_shape.len() < 2
        || c_shape.len() < 2
        || a_shape[a_shape.len() - 1] != c_shape[c_shape.len() - 2]
        || c_shape[c_shape.len() - 2] != c_shape[c_shape.len() - 1]
    {
        return Err(source_value_error(format!(
            "symmetric_update expects a rectangular matrix of shape {a_shape:?} and a square matrix of shape {c_shape:?}."
        )));
    }
    Ok(c_shape.to_vec())
}

/// Source `_triangular_solve_shape_rule`.
pub fn triangular_solve_shape_rule(
    a_shape: &[BigInt],
    b_shape: &[BigInt],
    left_side: bool,
) -> Result<Vec<BigInt>, SourceError> {
    if a_shape.len() < 2 || a_shape[a_shape.len() - 2] != a_shape[a_shape.len() - 1] {
        return Err(source_value_error(format!(
            "The first input to triangular_solve must be a square matrix. Got shape {a_shape:?}."
        )));
    }
    let common_index = if left_side {
        b_shape.len().checked_sub(2)
    } else {
        b_shape.len().checked_sub(1)
    }
    .ok_or_else(|| source_value_error("Incompatible shapes for arguments to triangular_solve"))?;
    if a_shape[a_shape.len() - 1] != b_shape[common_index] {
        return Err(source_value_error(format!(
            "Incompatible shapes for arguments to triangular_solve: {a_shape:?} and {b_shape:?}."
        )));
    }
    Ok(b_shape.to_vec())
}

/// Source `_tridiagonal_shape_rule`.
pub fn tridiagonal_shape_rule(
    shape: &[BigInt],
) -> Result<(Vec<BigInt>, Vec<BigInt>, Vec<BigInt>, Vec<BigInt>), SourceError> {
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(source_value_error(format!(
            "The input to tridiagonal must be a square matrix. Got shape {shape:?}."
        )));
    }
    let n = shape[shape.len() - 1].clone();
    if n == BigInt::from(0) {
        return Err(source_value_error(format!(
            "The input to tridiagonal must be a square matrix. Got shape {shape:?}."
        )));
    }
    Ok((
        shape.to_vec(),
        vec![n.clone()],
        vec![n.clone() - 1],
        vec![n - 1],
    ))
}

/// Source `_tridiagonal_solve_shape_rule`.
pub fn tridiagonal_solve_shape_rule(
    dl_shape: &[BigInt],
    d_shape: &[BigInt],
    du_shape: &[BigInt],
    b_shape: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    if dl_shape != d_shape || dl_shape != du_shape {
        return Err(source_type_error(
            "tridiagonal_solve requires that all diagonal arguments have the same shape.",
        ));
    }
    if b_shape.len() < 1 || dl_shape != &b_shape[..b_shape.len() - 1] {
        return Err(source_type_error(
            "tridiagonal_solve requires that the leading ndim-1 dimensions of b equal the dimensions of the diagonal arguments.",
        ));
    }
    Ok(b_shape.to_vec())
}

/// Source `_lu_pivots_to_permutation_shape_rule`.
pub fn lu_pivots_to_permutation_shape(
    pivots_shape: &[BigInt],
    permutation_size: usize,
) -> Result<Vec<BigInt>, SourceError> {
    let pivots_size = pivots_shape.last().cloned().unwrap_or_default();
    if BigInt::from(permutation_size) < pivots_size {
        return Err(source_value_error(format!(
            "Output permutation size {permutation_size} has to exceed the trailing dimension of the pivots. Got pivots size {pivots_size}"
        )));
    }
    let mut result = pivots_shape.to_vec();
    if result.is_empty() {
        result.push(BigInt::from(permutation_size));
    } else {
        *result.last_mut().expect("non-empty shape") = BigInt::from(permutation_size);
    }
    Ok(result)
}

/// Source `_generic_lu_pivots_to_permutation` for one concrete pivot vector.
pub fn lu_pivots_to_permutation(
    pivots: &[usize],
    permutation_size: usize,
) -> Result<Vec<usize>, SourceError> {
    if permutation_size < pivots.len() {
        return Err(source_value_error(format!(
            "Output permutation size {permutation_size} has to exceed the trailing dimension of the pivots. Got pivots size {}",
            pivots.len()
        )));
    }
    let mut permutation: Vec<usize> = (0..permutation_size).collect();
    for (index, &pivot) in pivots.iter().enumerate() {
        if pivot >= permutation_size {
            return Err(source_value_error(format!(
                "pivot {pivot} is outside permutation size {permutation_size}"
            )));
        }
        permutation.swap(index, pivot);
    }
    Ok(permutation)
}


mod jvp;
use jvp::*;
pub use jvp::qr_prim;
