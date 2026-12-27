//! Portable contracts from `jax/_src/lax/linalg.py`.
//!
//! Shape/rank validation and pivot bookkeeping stay in this layer. Matrix
//! decompositions remain delegated to the existing `faer`-backed SciPy and
//! NumPy providers below; GPU/TPU lowering is intentionally a provider seam.

use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, JaxprTuple, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass,
};
use super::super::dtypes::DType;

pub use crate::numpy::linalg::{det, inv, matrix_power, norm, solve};
pub use crate::scipy::linalg::solve_triangular;

/// Source `cholesky_p`: primitive for Cholesky factorization.
pub fn cholesky_p() -> &'static PrimitiveRef {
    static CHOLESKY_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("cholesky");
        super::lax::register_param_abstract_eval(&primitive, |avals, _params| {
            if avals.len() != 1 {
                return Err(type_error("cholesky expects exactly 1 operand"));
            }
            let cmp = avals[0]
                .comparison()
                .ok_or_else(|| type_error("cholesky requires a shaped array"))?;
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
                    return Err(CoreIrError::Source(type_error("svd expects exactly 1 operand")));
                }
                let aval = super::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(type_error("svd requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(type_error(format!(
                        "svd does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(type_error(format!(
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
                let mut s_shape: Vec<BigInt> = batch.to_vec();
                s_shape.push(k.clone());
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
                let u_cols = if full_matrices { m.clone() } else { k.clone() };
                let vt_rows = if full_matrices { n.clone() } else { k };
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
        PrimitiveRef::new(primitive)
    });
    &SVD_P
}

/// `lax.linalg.svd(x, full_matrices, compute_uv)`: returns `(u, s, vt)` with
/// `None` for the vector outputs when `compute_uv` is false.
pub fn svd(
    x: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let mut params = indexmap::IndexMap::new();
    params.insert("full_matrices".to_owned(), Arc::new(full_matrices) as CoreIrValue);
    params.insert("compute_uv".to_owned(), Arc::new(compute_uv) as CoreIrValue);
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(params));
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        svd_p(),
        std::slice::from_ref(x),
        params,
    )?;
    if compute_uv {
        if outputs.len() != 3 {
            return Err(CoreIrError::Source(shape_error(format!(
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
            return Err(CoreIrError::Source(shape_error(format!(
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
            |args: &[CoreIrValue], _params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(type_error("eigh expects exactly 1 operand")));
                }
                let aval = super::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(type_error("eigh requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(type_error(format!(
                        "eigh does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
                    return Err(CoreIrError::Source(shape_error(format!(
                        "Argument to symmetric eigendecomposition must have shape [..., n, n], got shape {shape:?}"
                    ))));
                }
                let n = shape[shape.len() - 1].clone();
                let mut w_shape: Vec<BigInt> = shape[..shape.len() - 2].to_vec();
                w_shape.push(n);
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
    let input = if symmetrize_input {
        symmetrize(x)?
    } else {
        x.clone()
    };
    let mut params = indexmap::IndexMap::new();
    params.insert(
        "lower".to_owned(),
        Arc::new(lower) as CoreIrValue,
    );
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(params));
    let outputs = crate::_src::numpy::lax_numpy::apply_multi(
        eigh_p(),
        std::slice::from_ref(&input),
        params,
    )?;
    if outputs.len() != 2 {
        return Err(CoreIrError::Source(shape_error(format!(
            "eigh returned {} results but two were expected",
            outputs.len()
        ))));
    }
    Ok((outputs[0].clone(), outputs[1].clone()))
}

/// Source `geqrf_p`: Householder QR factorization returning `(packed_reflectors, taus)`.
pub fn geqrf_p() -> &'static PrimitiveRef {
    static GEQRF_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("geqrf");
        primitive.set_multiple_results(true);
        primitive.def_abstract_eval(Arc::new(
            |args: &[CoreIrValue], _params: &JaxprParams| {
                if args.len() != 1 {
                    return Err(CoreIrError::Source(type_error("geqrf expects exactly 1 operand")));
                }
                let aval = super::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(type_error("geqrf requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(type_error(format!(
                        "geqrf does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(type_error(format!(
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
        return Err(CoreIrError::Source(shape_error(format!(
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
                return Err(type_error("householder_product expects 2 operands"));
            }
            let a_cmp = avals[0]
                .comparison()
                .ok_or_else(|| type_error("householder_product requires shaped operands"))?;
            let taus_cmp = avals[1]
                .comparison()
                .ok_or_else(|| type_error("householder_product requires shaped operands"))?;
            let a_shape = &a_cmp.shape;
            if a_shape.len() < 2 {
                return Err(type_error(format!(
                    "Input 0 to householder_product must have rank at least 2, but got shape={a_shape:?}"
                )));
            }
            let m = a_shape[a_shape.len() - 2].clone();
            let n = a_shape[a_shape.len() - 1].clone();
            if m < n {
                return Err(shape_error(format!(
                    "The first argument to householder_product must have at least as many rows as columns, got shape {a_shape:?}"
                )));
            }
            let k = taus_cmp
                .shape
                .last()
                .cloned()
                .unwrap_or_else(|| BigInt::from(0));
            if k > m.clone().min(n) {
                return Err(shape_error(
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
                    return Err(CoreIrError::Source(type_error("lu expects exactly 1 operand")));
                }
                let aval = super::lax::value_as_aval(&args[0])?;
                let comparison = aval.comparison().ok_or_else(|| {
                    CoreIrError::Source(type_error("lu requires a shaped array"))
                })?;
                if !matches!(
                    comparison.dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                ) {
                    return Err(CoreIrError::Source(type_error(format!(
                        "lu does not accept dtype {:?}",
                        comparison.dtype
                    ))));
                }
                let shape = &comparison.shape;
                if shape.len() < 2 {
                    return Err(CoreIrError::Source(type_error(format!(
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
                return Err(type_error("triangular_solve expects 2 operands"));
            }
            let cmp = avals[1]
                .comparison()
                .ok_or_else(|| type_error("triangular_solve requires a shaped rhs"))?;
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

/// `lax.linalg.qr(x, full_matrices=True)` (`jax/_src/lax/linalg.py::_qr_lowering`),
/// composed of `geqrf` and `householder_product` (non-pivoted).
pub fn qr(
    x: &CoreIrValue,
    full_matrices: bool,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(shape_error(format!(
            "Input 0 to qr must have rank at least 2, but got shape={shape:?}"
        ))));
    }
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    if !matches!(
        dtype,
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(CoreIrError::Source(type_error(format!(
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
    let (r_raw, taus) = geqrf(x)?;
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
    Ok((q, r_upper))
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
        return Err(CoreIrError::Source(shape_error(format!(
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
    use crate::_src::host_array::{HostArray, HostStorage};
    let storage = if matches!(dtype, crate::_src::dtypes::DType::Float64) {
        HostStorage::F64(vec![value])
    } else {
        HostStorage::F32(vec![value as f32])
    };
    let array = HostArray::from_storage(Vec::new(), storage).map_err(|error| {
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

fn shape_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn type_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::TypeError, message)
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
        return Err(type_error(format!(
            "{name} expected {} inputs, got {}",
            ranks.len(),
            shapes.len()
        )));
    }
    let mut batch_ranks = Vec::with_capacity(shapes.len());
    let mut dims = Vec::with_capacity(shapes.len());
    for (index, (shape, rank)) in shapes.iter().zip(ranks).enumerate() {
        if shape.len() < *rank {
            return Err(type_error(format!(
                "Input {index} to {name} must have rank at least {rank}, but got shape={shape:?}"
            )));
        }
        if !supports_batching && shape.len() != *rank {
            return Err(type_error(format!(
                "Input {index} to {name} must have a rank of exactly {rank}, but got shape={shape:?}"
            )));
        }
        batch_ranks.push(shape.len() - rank);
        dims.push(shape[shape.len() - rank..].to_vec());
    }
    if let Some(first) = batch_ranks.first()
        && batch_ranks.iter().any(|rank| rank != first)
    {
        return Err(type_error(format!(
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
        return Err(shape_error(format!(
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
        return Err(shape_error(format!(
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
        return Err(shape_error(format!(
            "The first input to triangular_solve must be a square matrix. Got shape {a_shape:?}."
        )));
    }
    let common_index = if left_side {
        b_shape.len().checked_sub(2)
    } else {
        b_shape.len().checked_sub(1)
    }
    .ok_or_else(|| shape_error("Incompatible shapes for arguments to triangular_solve"))?;
    if a_shape[a_shape.len() - 1] != b_shape[common_index] {
        return Err(shape_error(format!(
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
        return Err(shape_error(format!(
            "The input to tridiagonal must be a square matrix. Got shape {shape:?}."
        )));
    }
    let n = shape[shape.len() - 1].clone();
    if n == BigInt::from(0) {
        return Err(shape_error(format!(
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
        return Err(type_error(
            "tridiagonal_solve requires that all diagonal arguments have the same shape.",
        ));
    }
    if b_shape.len() < 1 || dl_shape != &b_shape[..b_shape.len() - 1] {
        return Err(type_error(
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
        return Err(shape_error(format!(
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
        return Err(shape_error(format!(
            "Output permutation size {permutation_size} has to exceed the trailing dimension of the pivots. Got pivots size {}",
            pivots.len()
        )));
    }
    let mut permutation: Vec<usize> = (0..permutation_size).collect();
    for (index, &pivot) in pivots.iter().enumerate() {
        if pivot >= permutation_size {
            return Err(shape_error(format!(
                "pivot {pivot} is outside permutation size {permutation_size}"
            )));
        }
        permutation.swap(index, pivot);
    }
    Ok(permutation)
}
