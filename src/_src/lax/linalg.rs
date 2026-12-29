//! Portable contracts from `jax/_src/lax/linalg.py`.
//!
//! Shape/rank validation and pivot bookkeeping stay in this layer. Matrix
//! decompositions remain delegated to the existing `faer`-backed SciPy and
//! NumPy providers below; GPU/TPU lowering is intentionally a provider seam.

use crate::_src::core::{source_value_error, source_type_error};
use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, JaxprTuple, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass,
};
use super::super::dtypes::DType;
use crate::_src::interpreters::ad;

pub use crate::numpy::linalg::{det, inv, matrix_power, norm, solve};
pub use crate::scipy::linalg::solve_triangular;

/// Source `cholesky_p`: primitive for Cholesky factorization.
pub fn cholesky_p() -> &'static PrimitiveRef {
    static CHOLESKY_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("cholesky");
        super::lax::register_param_abstract_eval(&primitive, |avals, _params| {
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
                    super::lax::param_bool(params, "compute_left_eigenvectors").map_err(CoreIrError::Source)?.unwrap_or(true);
                let compute_right =
                    super::lax::param_bool(params, "compute_right_eigenvectors").map_err(CoreIrError::Source)?.unwrap_or(true);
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
        super::lax::register_param_abstract_eval(&primitive, |avals, _params| {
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
        super::lax::register_param_abstract_eval(&primitive, |avals, _params| {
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
    a: &super::super::core::CoreIrValue,
    lower: bool,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let params = Arc::new(std::sync::RwLock::new(indexmap::IndexMap::new()));
    params.write().expect("cholesky params lock poisoned").insert(
        "lower".to_owned(),
        Arc::new(lower) as super::super::core::CoreIrValue,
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
                let a_aval = super::lax::value_as_aval(&args[0])?;
                let j_aval = super::lax::value_as_aval(&args[1])?;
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
                let aval = super::lax::value_as_aval(&args[0])?;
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
                let pivoting = super::lax::param_bool(params, "pivoting")
                    .map_err(CoreIrError::Source)?
                    .unwrap_or(false);
                let full_matrices = super::lax::param_bool(params, "full_matrices")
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
    x: &super::super::core::CoreIrValue,
    symmetrize_input: bool,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let input = if symmetrize_input {
        symmetrize(x)?
    } else {
        x.clone()
    };
    let factor = cholesky_prim(&input, true)?;
    crate::_src::numpy::lax_numpy::tril(&factor, 0)
}

/// `(x + x^H) / 2` over the last two axes.
pub fn symmetrize(
    x: &super::super::core::CoreIrValue,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let hermitian = conj_last_two(x)?;
    let sum = crate::_src::numpy::ufuncs::add(x, &hermitian)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let real = crate::_src::dtypes::to_inexact_dtype(dtype);
    let real_two = linalg_scalar(2.0, real)?;
    let two = if matches!(dtype, crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128)
    {
        super::lax::complex(&real_two, &linalg_scalar(0.0, real)?)?
    } else {
        real_two
    };
    crate::_src::numpy::lax_numpy::binary(crate::_src::lax::lax::div_p(), &sum, &two)
}

/// Conjugate transpose of the last two axes (`_H` in `jax/_src/lax/linalg.py`).
pub fn conj_last_two(
    x: &super::super::core::CoreIrValue,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let transposed = crate::_src::numpy::lax_numpy::matrix_transpose(x)?;
    crate::_src::numpy::ufuncs::conj(&transposed)
}

/// Rank-0 constant of a real `dtype`.
fn linalg_scalar(
    value: f64,
    dtype: crate::_src::dtypes::DType,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
    let storage = if matches!(dtype, crate::_src::dtypes::DType::Float64) {
        NdArrayStorage::F64(vec![value])
    } else {
        NdArrayStorage::F32(vec![value as f32])
    };
    let array = NdArrayValue::from_storage(Vec::new(), storage).map_err(|error| {
        super::super::core::CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            error.to_string(),
        ))
    })?;
    Ok(Arc::new(array) as super::super::core::CoreIrValue)
}

/// Bind `triangular_solve_p` preserving all solver options.
pub fn triangular_solve_prim(
    a: &super::super::core::CoreIrValue,
    b: &super::super::core::CoreIrValue,
    lower: bool,
    unit_diagonal: bool,
    transpose_a: bool,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    triangular_solve_full(a, b, true, lower, transpose_a, false, unit_diagonal)
}

/// Full `triangular_solve` binder including `left_side` and `conjugate_a`.
#[allow(clippy::too_many_arguments)]
pub fn triangular_solve_full(
    a: &super::super::core::CoreIrValue,
    b: &super::super::core::CoreIrValue,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
) -> Result<super::super::core::CoreIrValue, super::super::core::CoreIrError> {
    let params = Arc::new(std::sync::RwLock::new(indexmap::IndexMap::new()));
    {
        let mut g = params.write().expect("triangular_solve params lock poisoned");
        g.insert(
            "left_side".to_owned(),
            Arc::new(left_side) as super::super::core::CoreIrValue,
        );
        g.insert(
            "lower".to_owned(),
            Arc::new(lower) as super::super::core::CoreIrValue,
        );
        g.insert(
            "unit_diagonal".to_owned(),
            Arc::new(unit_diagonal) as super::super::core::CoreIrValue,
        );
        g.insert(
            "transpose_a".to_owned(),
            Arc::new(transpose_a) as super::super::core::CoreIrValue,
        );
        g.insert(
            "conjugate_a".to_owned(),
            Arc::new(conjugate_a) as super::super::core::CoreIrValue,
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
        ("shape", super::lax::usizes(shape)),
        ("dimension", Arc::new(BigInt::from(dimension)) as CoreIrValue),
    ]);
    diff_bind_params(parent, super::lax::iota_p(), &[], params, provider)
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
    let mask = diff_bind(parent, super::lax::eq_p(), &[rows, columns], provider)?;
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
        super::lax::convert_element_type_p(),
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
        super::lax::reshape_p(),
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
    let params = diff_params(vec![("permutation", super::lax::usizes(permutation))]);
    diff_bind_params(
        parent,
        super::lax::transpose_p(),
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
            super::lax::conj_p(),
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
            super::lax::real_p(),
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
        ("shape", super::lax::usizes(shape)),
        ("broadcast_dimensions", super::lax::usizes(dimensions)),
    ]);
    diff_bind_params(
        parent,
        super::lax::broadcast_in_dim_p(),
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
        ("start_indices", super::lax::usizes(start)),
        ("limit_indices", super::lax::usizes(limits)),
    ]);
    diff_bind_params(
        parent,
        super::lax::slice_p(),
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
        super::lax::pad_p(),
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
    diff_bind_params(parent, super::lax::concatenate_p(), values, params, provider)
}

fn diff_gather(
    parent: Option<&CoreIrValue>,
    operand: &CoreIrValue,
    start_indices: &CoreIrValue,
    dimension_numbers: super::lax::GatherDimensionNumbers,
    slice_sizes: &[usize],
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let numbers = Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
        super::lax::usizes(&dimension_numbers.offset_dims),
        super::lax::usizes(&dimension_numbers.collapsed_slice_dims),
        super::lax::usizes(&dimension_numbers.start_index_map),
        super::lax::usizes(&dimension_numbers.operand_batching_dims),
        super::lax::usizes(&dimension_numbers.start_indices_batching_dims),
    ])) as CoreIrValue;
    let params = diff_params(vec![
        ("dimension_numbers", numbers),
        ("slice_sizes", super::lax::usizes(slice_sizes)),
        (
            "mode",
            Arc::new(super::lax::GatherScatterMode::Clip.as_str().to_owned()) as CoreIrValue,
        ),
    ]);
    diff_bind_params(
        parent,
        super::lax::gather_p(),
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
            super::lax::usizes(lhs_dims),
            super::lax::usizes(rhs_dims),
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
        super::lax::dot_general_p(),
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
        super::lax::add_p(),
        &[row_index, scalar_i32(offset)],
        provider,
    )?;
    diff_bind(parent, super::lax::ge_p(), &[shifted, col_index], provider)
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
        super::lax::select_p(),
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
        super::lax::select_p(),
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
        super::lax::GatherDimensionNumbers {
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
        super::lax::mul_p(),
        &[batch_index, scalar_i32(cols as i32)],
        provider,
    )?;
    let indices = diff_bind(parent, super::lax::add_p(), &[batch_offset, permutation], provider)?;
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
        super::lax::GatherDimensionNumbers {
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
        super::lax::GatherDimensionNumbers {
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
        super::lax::select_p(),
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
        super::lax::add_p(),
        &[x.clone(), hermitian],
        provider,
    )?;
    let two = diff_scalar(2.0, diff_dtype(provider, x)?)?;
    diff_bind(parent, super::lax::div_p(), &[sum, two], provider)
}

fn diff_param_bool(
    params: &JaxprParams,
    key: &str,
) -> Result<Option<bool>, CoreIrError> {
    super::lax::param_bool(params, key).map_err(CoreIrError::Source)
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
    let l = diff_bind(parent, super::lax::add_p(), &[lower, eye_m], provider)?;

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
    let u = diff_bind(parent, super::lax::add_p(), &[upper, rest], provider)?;

    let permuted = diff_take_rows(parent, a_dot, permutation, provider)?;
    let la = diff_triangular_solve(
        parent, &l, &permuted, true, true, false, false, true, provider,
    )?;
    let lau = diff_triangular_solve(parent, &u, &la, false, false, false, false, false, provider)?;
    let l_dot = diff_matmul(parent, &l, &diff_tril(parent, &lau, -1, provider)?, provider)?;
    let u_dot = diff_matmul(parent, &diff_triu(parent, &lau, 0, provider)?, &u, provider)?;
    diff_bind(parent, super::lax::add_p(), &[l_dot, u_dot], provider)
}

/// Source `_lu_jvp_rule`.
fn lu_jvp_rule() -> ad::JvpRule {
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
fn eigh_jvp_rule() -> ad::JvpRule {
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
            super::lax::sub_p(),
            &[w_rows, w_columns],
            provider,
        )?;
        // Carefully build the reciprocal delta-eigenvalue matrix, avoiding NaNs.
        let one = diff_scalar(1.0, a_dtype)?;
        let shifted = diff_bind(
            parent,
            super::lax::add_p(),
            &[delta_w, eye_n.clone()],
            provider,
        )?;
        let reciprocal = diff_bind(parent, super::lax::div_p(), &[one, shifted], provider)?;
        let fmat = diff_bind(
            parent,
            super::lax::sub_p(),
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
                super::lax::mul_p(),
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
fn svd_jvp_rule() -> ad::JvpRule {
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
            super::lax::mul_p(),
            &[
                diff_bind(
                    parent,
                    super::lax::add_p(),
                    &[s_dim.clone(), s_columns.clone()],
                    provider,
                )?,
                diff_bind(
                    parent,
                    super::lax::sub_p(),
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
            super::lax::sub_p(),
            &[
                diff_bind(
                    parent,
                    super::lax::div_p(),
                    &[one, diff_bind(parent, super::lax::add_p(), &[s_diffs, eye_k.clone()], provider)?],
                    provider,
                )?,
                eye_k,
            ],
            provider,
        )?;

        let dss = diff_bind(
            parent,
            super::lax::mul_p(),
            &[diff_convert(parent, &s_dim, a_dtype, provider)?, ds_full.clone()],
            provider,
        )?;
        let sds = diff_bind(
            parent,
            super::lax::mul_p(),
            &[diff_convert(parent, &s_columns, a_dtype, provider)?, ds_full.clone()],
            provider,
        )?;

        let zero_s = diff_scalar(0.0, s_dtype)?;
        let s_zeros = diff_convert(
            parent,
            &diff_bind(
                parent,
                super::lax::eq_p(),
                &[s.clone(), zero_s],
                provider,
            )?,
            s_dtype,
            provider,
        )?;
        let s_inv = diff_bind(
            parent,
            super::lax::sub_p(),
            &[
                diff_bind(
                    parent,
                    super::lax::div_p(),
                    &[
                        diff_scalar(1.0, s_dtype)?,
                        diff_bind(
                            parent,
                            super::lax::add_p(),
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
            super::lax::mul_p(),
            &[
                diff_bind(
                    parent,
                    super::lax::mul_p(),
                    &[
                        half,
                        diff_bind(
                            parent,
                            super::lax::sub_p(),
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
                super::lax::add_p(),
                &[
                    diff_bind(
                        parent,
                        super::lax::mul_p(),
                        &[
                            f_cast.clone(),
                            diff_bind(
                                parent,
                                super::lax::add_p(),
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
                super::lax::mul_p(),
                &[
                    f_cast,
                    diff_bind(
                        parent,
                        super::lax::add_p(),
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
                super::lax::add_p(),
                &[
                    du,
                    diff_bind(
                        parent,
                        super::lax::div_p(),
                        &[diff_bind(parent, super::lax::sub_p(), &[dav, projected], provider)?, s_dim_cast.clone()],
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
                super::lax::add_p(),
                &[
                    dv,
                    diff_bind(
                        parent,
                        super::lax::div_p(),
                        &[diff_bind(parent, super::lax::sub_p(), &[dahu, projected], provider)?, s_dim_cast],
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
        super::lax::sub_p(),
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
        super::lax::mul_p(),
        &[
            eye,
            diff_bind(
                parent,
                super::lax::sub_p(),
                &[qt_dx_rinv.clone(), real_part],
                provider,
            )?,
        ],
        provider,
    )?;
    do_ = diff_bind(parent, super::lax::add_p(), &[do_, correction], provider)?;

    let dq = diff_bind(
        parent,
        super::lax::add_p(),
        &[
            diff_matmul(
                parent,
                q,
                &diff_bind(
                    parent,
                    super::lax::sub_p(),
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
            super::lax::sub_p(),
            &[qt_dx_rinv, do_],
            provider,
        )?,
        r,
        provider,
    )?;
    Ok((dq, dr))
}

/// Source `qr_jvp_rule`.
fn qr_jvp_rule() -> ad::JvpRule {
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
                super::lax::add_p(),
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
                super::lax::sub_p(),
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
                super::lax::sub_p(),
                &[
                    diff_matmul(parent, &dq_mn, &z_pn_h, provider)?,
                    diff_matmul(
                        parent,
                        &diff_bind(
                            parent,
                            super::lax::add_p(),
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
                                super::lax::sub_p(),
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