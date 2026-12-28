//! Port of the host-computable parts of `jax/_src/numpy/linalg.py`.
//!
//! Matrix decompositions that need LAPACK-class kernels (`eig`, `svd`, `pinv`)
//! are not part of this module; the provided norms and solvers reuse the
//! translated `jax.scipy.linalg` host routines.

use std::sync::Arc;

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::scipy::linalg as scipy_linalg;


fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn py_shape(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", shape[0]),
        _ => {
            let joined: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", joined.join(", "))
        }
    }
}

fn is_complex_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Complex64 | DType::Complex128)
}

pub(crate) fn promote_inexact(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    // Dtype-driven so it works for host values, native buffers and tracers; promotion follows
    // Python's `to_inexact_dtype` + `canonicalize_dtype`.
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(a)?;
    let target = if crate::_src::dtypes::is_inexact(dtype) {
        dtype
    } else {
        crate::_src::dtypes::canonicalize_dtype(
            &crate::_src::abstract_arrays::dtype_config(),
            crate::_src::dtypes::to_inexact_dtype(dtype),
        )
    };
    if dtype == target {
        return Ok(Arc::clone(a));
    }
    crate::_src::numpy::lax_numpy::astype(a, target)
}

fn scalar_const(value: f64, dtype: DType) -> CoreIrValue {
    use crate::_src::numpy::lax_numpy::{astype, scalar_f32, scalar_f64, scalar_i32_val};
    match dtype {
        DType::Float32 => scalar_f32(value as f32),
        DType::Float64 => scalar_f64(value),
        DType::Int32 => scalar_i32_val(value as i32),
        DType::Complex64 | DType::Complex128 => {
            let real = scalar_f64(value);
            astype(&real, dtype).expect("complex scalar conversion")
        }
        other => panic!("scalar_const unsupported dtype {other:?}"),
    }
}

fn filled_const(value: f64, shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(
        dtype,
        DType::Int32 | DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(value_error(format!(
            "filled_const unsupported dtype {dtype:?}"
        )));
    }
    let scalar = scalar_const(value, dtype);
    if shape.is_empty() {
        return Ok(scalar);
    }
    crate::_src::lax::lax::broadcast_in_dim(&scalar, shape, &[])
}

fn real_norm_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    }
}

/// Canonicalize the axis tuple accepted by `jnp.linalg.norm`.
pub fn canonicalize_linalg_axes(
    axis: Option<&[isize]>,
    rank: usize,
) -> Result<Vec<usize>, CoreIrError> {
    let axes = axis
        .map(|axes| axes.to_vec())
        .unwrap_or_else(|| (0..rank).map(|axis| axis as isize).collect());
    let mut canonical = Vec::with_capacity(axes.len());
    for axis in axes {
        let normalized = if axis < 0 {
            rank as isize + axis
        } else {
            axis
        };
        if normalized < 0 || normalized >= rank as isize {
            return Err(value_error(format!(
                "axis {axis} is out of bounds for an array of dimension {rank}"
            )));
        }
        let normalized = normalized as usize;
        if canonical.contains(&normalized) {
            return Err(value_error(format!("duplicate axis {axis} in norm axes")));
        }
        canonical.push(normalized);
    }
    Ok(canonical)
}

/// Validate the matrix shape contract shared by NumPy linear algebra entry points.
pub fn validate_square_matrix_shape(shape: &[usize], operation: &str) -> Result<(), CoreIrError> {
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "{operation} requires square matrices"
        )));
    }
    Ok(())
}

/// Reduce values grouped by the given axes.
/// `jnp.linalg.norm` composed of primitives (`jax/_src/numpy/linalg.py`).
pub fn norm(
    x: &CoreIrValue,
    ord: Option<&str>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_inexact(x)?;
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
    let rank = shape.len();
    let out_dtype = real_norm_dtype(crate::_src::numpy::lax_numpy::value_dtype(&promoted)?);
    let axis_was_omitted = axis.is_none();
    let axes = canonicalize_linalg_axes(axis, rank)?;
    let sqrt_val = |val: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::sqrt_p(), val)
    };
    let conj_square = |value: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        let conj = crate::_src::numpy::ufuncs::conj(value)?;
        let product = crate::_src::numpy::ufuncs::multiply(value, &conj)?;
        crate::_src::numpy::ufuncs::real(&product)
    };
    if axis_was_omitted && ord.is_none() {
        let sq = conj_square(&promoted)?;
        let summed = crate::_src::numpy::reductions::sum(&sq, None, keepdims)?;
        return sqrt_val(&summed);
    }
    let axes_isize: Vec<isize> = axes.iter().map(|&a| a as isize).collect();
    if axes.len() == 2 {
        let row_axis = axes[0];
        let col_axis = axes[1];
        let mode = ord.unwrap_or("fro");
        match mode {
            "fro" | "f" => {
                let sq = conj_square(&promoted)?;
                let summed = crate::_src::numpy::reductions::sum(
                    &sq,
                    Some(&axes_isize),
                    keepdims,
                )?;
                return sqrt_val(&summed);
            }
            "1" | "-1" => {
                let abs = crate::_src::numpy::ufuncs::absolute(&promoted)?;
                let summed = crate::_src::numpy::reductions::sum(
                    &abs,
                    Some(&[row_axis as isize]),
                    keepdims,
                )?;
                let col = if !keepdims && col_axis > row_axis {
                    col_axis - 1
                } else {
                    col_axis
                };
                return if mode == "1" {
                    crate::_src::numpy::reductions::max(&summed, Some(&[col as isize]), keepdims)
                } else {
                    crate::_src::numpy::reductions::min(&summed, Some(&[col as isize]), keepdims)
                };
            }
            "inf" | "-inf" => {
                let abs = crate::_src::numpy::ufuncs::absolute(&promoted)?;
                let summed = crate::_src::numpy::reductions::sum(
                    &abs,
                    Some(&[col_axis as isize]),
                    keepdims,
                )?;
                let row = if !keepdims && row_axis > col_axis {
                    row_axis - 1
                } else {
                    row_axis
                };
                return if mode == "inf" {
                    crate::_src::numpy::reductions::max(&summed, Some(&[row as isize]), keepdims)
                } else {
                    crate::_src::numpy::reductions::min(&summed, Some(&[row as isize]), keepdims)
                };
            }
            "2" | "-2" | "nuc" => {
                let mut perm: Vec<usize> = (0..rank)
                    .filter(|&dim| dim != row_axis && dim != col_axis)
                    .collect();
                perm.push(row_axis);
                perm.push(col_axis);
                let perm_isize: Vec<isize> = perm.iter().map(|&d| d as isize).collect();
                let moved =
                    crate::_src::numpy::lax_numpy::transpose(&promoted, Some(&perm_isize))?;
                let (_, singular, _) =
                    crate::_src::lax::linalg::svd(&moved, false, false)?;
                let y = match mode {
                    "2" => crate::_src::numpy::reductions::max(&singular, Some(&[-1]), false)?,
                    "-2" => crate::_src::numpy::reductions::min(&singular, Some(&[-1]), false)?,
                    _ => crate::_src::numpy::reductions::sum(&singular, Some(&[-1]), false)?,
                };
                if keepdims {
                    let mut full = vec![1usize; rank];
                    for dim in 0..rank {
                        if dim != row_axis && dim != col_axis {
                            full[dim] = shape[dim];
                        }
                    }
                    let target: Vec<isize> = full.iter().map(|&d| d as isize).collect();
                    return crate::_src::numpy::lax_numpy::reshape(&y, &target);
                }
                return Ok(y);
            }
            other => {
                return Err(value_error(format!(
                    "Invalid order '{other}' for matrix norm."
                )));
            }
        }
    }
    if axes.len() != 1 {
        return Err(value_error(format!(
            "Improper number of axes for norm: axis={axis:?}. Pass one axis to compute a vector-norm, or two axes to compute a matrix-norm."
        )));
    }
    let abs = crate::_src::numpy::ufuncs::absolute(&promoted)?;
    let ord_v = ord.unwrap_or("2");
    match ord_v {
        "2" => {
            let sq = conj_square(&promoted)?;
            let summed = crate::_src::numpy::reductions::sum(
                &sq,
                Some(&axes_isize),
                keepdims,
            )?;
            sqrt_val(&summed)
        }
        "1" => crate::_src::numpy::reductions::sum(&abs, Some(&axes_isize), keepdims),
        "inf" => crate::_src::numpy::reductions::max(&abs, Some(&axes_isize), keepdims),
        "-inf" => crate::_src::numpy::reductions::min(&abs, Some(&axes_isize), keepdims),
        "0" => {
            let zero = scalar_const(0.0, out_dtype);
            let nonzeros = crate::_src::numpy::ufuncs::not_equal(&abs, &zero)?;
            let as_float = crate::_src::numpy::lax_numpy::astype(&nonzeros, out_dtype)?;
            crate::_src::numpy::reductions::sum(&as_float, Some(&axes_isize), keepdims)
        }
        order => {
            let p: f64 = order.parse().map_err(|_| {
                value_error(format!("Invalid order '{order}' for vector norm."))
            })?;
            if p == 0.0 {
                let zero = scalar_const(0.0, out_dtype);
                let nonzeros = crate::_src::numpy::ufuncs::not_equal(&abs, &zero)?;
                let as_float = crate::_src::numpy::lax_numpy::astype(&nonzeros, out_dtype)?;
                return crate::_src::numpy::reductions::sum(&as_float, Some(&axes_isize), keepdims);
            }
            if p.is_infinite() {
                return if p.is_sign_positive() {
                    crate::_src::numpy::reductions::max(&abs, Some(&axes_isize), keepdims)
                } else {
                    crate::_src::numpy::reductions::min(&abs, Some(&axes_isize), keepdims)
                };
            }
            let power_const = scalar_const(p, out_dtype);
            let powered = crate::_src::numpy::lax_numpy::binary(
                crate::_src::lax::lax::pow_p(),
                &abs,
                &power_const,
            )?;
            let summed = crate::_src::numpy::reductions::sum(
                &powered,
                Some(&axes_isize),
                keepdims,
            )?;
            let inv_const = scalar_const(1.0 / p, out_dtype);
            crate::_src::numpy::lax_numpy::binary(
                crate::_src::lax::lax::pow_p(),
                &summed,
                &inv_const,
            )
        }
    }
}

/// `jnp.linalg.det`.
pub fn det(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to _det() must have shape [..., n, n], got {}",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let (sign, logdet) = slogdet(&promoted)?;
    let exp_log =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::exp_p(), &logdet)?;
    crate::_src::numpy::ufuncs::multiply(&sign, &exp_log)
}

/// `jnp.linalg.inv`.
pub fn inv(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to inv must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    if n == 0 || batch_shape.iter().any(|&d| d == 0) {
        return crate::_src::numpy::array_creation::zeros(&shape, dtype);
    }
    let rows = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 0)?;
    let cols = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 1)?;
    let eye_mask = crate::_src::lax::lax::eq(&rows, &cols)?;
    let eye = crate::_src::numpy::lax_numpy::astype(&eye_mask, dtype)?;
    let eye_b = if batch_shape.is_empty() {
        eye
    } else {
        let mut target = batch_shape.to_vec();
        target.push(n);
        target.push(n);
        crate::_src::lax::lax::broadcast_in_dim(
            &eye,
            &target,
            &[batch_shape.len(), batch_shape.len() + 1],
        )?
    };
    crate::_src::lax::linalg::solve_matrix(&promoted, &eye_b, false)
}

/// `jnp.linalg.solve`.
pub fn solve(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    let b_shape = crate::_src::numpy::lax_numpy::host_shape(b)?;
    if a_shape.len() < 2 {
        return Err(value_error(format!(
            "left hand array must be at least two dimensional; got a.shape={}",
            py_shape(&a_shape)
        )));
    }
    if a_shape.len() >= 3
        && b_shape.len() == a_shape.len() - 1
        && b_shape[..b_shape.len() - 1] == a_shape[..a_shape.len() - 2]
        && b_shape[b_shape.len() - 1] == a_shape[a_shape.len() - 1]
    {
        return Err(value_error(format!(
            "Invalid shapes for solve: {}, {}. Prior to JAX v0.5.0, this would have been treated as a batched 1-dimensional solve. To recover this behavior, use solve(a, b[..., None]).squeeze(-1).",
            py_shape(&a_shape),
            py_shape(&b_shape)
        )));
    }
    let n = a_shape[a_shape.len() - 1];
    if a_shape[a_shape.len() - 2] != n {
        return Err(value_error("Input must be square"));
    }
    let batch_shape = &a_shape[..a_shape.len() - 2];
    let (shared_rhs, out_shape) = if b_shape.len() == 1 && b_shape[0] == n {
        let mut s = batch_shape.to_vec();
        s.push(n);
        (true, s)
    } else if b_shape.len() == a_shape.len()
        && b_shape[..b_shape.len() - 2] == *batch_shape
        && b_shape[b_shape.len() - 2] == n
    {
        (false, b_shape.clone())
    } else {
        return Err(value_error(format!(
            "solve shapes are incompatible: {} and {}",
            py_shape(&a_shape),
            py_shape(&b_shape)
        )));
    };
    let pa = promote_inexact(a)?;
    let pb = promote_inexact(b)?;
    let (pa, pb) = crate::_src::numpy::lax_numpy::promote_binary_args(&pa, &pb)?;
    let b_matrix = if shared_rhs {
        let b_row = crate::_src::numpy::lax_numpy::reshape(&pb, &[n as isize, 1])?;
        let mut target = batch_shape.to_vec();
        target.push(n);
        target.push(1);
        if batch_shape.is_empty() {
            b_row
        } else {
            crate::_src::lax::lax::broadcast_in_dim(
                &b_row,
                &target,
                &[batch_shape.len(), batch_shape.len() + 1],
            )?
        }
    } else {
        pb
    };
    let solution = crate::_src::lax::linalg::solve_matrix(&pa, &b_matrix, false)?;
    if shared_rhs {
        let out_isize: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
        crate::_src::numpy::lax_numpy::reshape(&solution, &out_isize)
    } else {
        Ok(solution)
    }
}

/// `jnp.linalg.matrix_power`.
pub fn matrix_power(a: &CoreIrValue, n: i64) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.len() < 2 {
        return Err(type_error(format!(
            "{}-dimensional array given. Array must be at least two-dimensional",
            shape.len()
        )));
    }
    if shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(type_error("Last 2 dimensions of the array must be square"));
    }
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(a)?;
    let dimension = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    if n == 0 {
        if dimension == 0 || batch_shape.iter().any(|&d| d == 0) {
            return crate::_src::numpy::array_creation::zeros(&shape, dtype);
        }
        let rows = crate::_src::lax::lax::iota(DType::Int32, &[dimension, dimension], 0)?;
        let cols = crate::_src::lax::lax::iota(DType::Int32, &[dimension, dimension], 1)?;
        let eye_mask = crate::_src::lax::lax::eq(&rows, &cols)?;
        let eye = crate::_src::numpy::lax_numpy::astype(&eye_mask, dtype)?;
        if batch_shape.is_empty() {
            return Ok(eye);
        }
        let mut target = batch_shape.to_vec();
        target.push(dimension);
        target.push(dimension);
        return crate::_src::lax::lax::broadcast_in_dim(
            &eye,
            &target,
            &[batch_shape.len(), batch_shape.len() + 1],
        );
    }
    let mut exponent = n.unsigned_abs();
    let mut base = if n < 0 {
        inv(a)?
    } else {
        Arc::clone(a)
    };
    if exponent == 1 {
        return Ok(base);
    }
    if exponent == 2 {
        return crate::_src::numpy::tensor_contractions::matmul(&base, &base);
    }
    if exponent == 3 {
        let squared = crate::_src::numpy::tensor_contractions::matmul(&base, &base)?;
        return crate::_src::numpy::tensor_contractions::matmul(&squared, &base);
    }
    let mut result: Option<CoreIrValue> = None;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = Some(match result {
                Some(accumulator) => {
                    crate::_src::numpy::tensor_contractions::matmul(&accumulator, &base)?
                }
                None => Arc::clone(&base) as CoreIrValue,
            });
        }
        exponent >>= 1;
        if exponent > 0 {
            base = crate::_src::numpy::tensor_contractions::matmul(&base, &base)?;
        }
    }
    Ok(result.expect("positive exponent produces a result"))
}

/// `jnp.linalg.cholesky`: Cholesky decomposition with inexact promotion and
/// Hermitian/symmetric averaging (`symmetrize_if_hermitian=True` default).
pub fn cholesky(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    // Python: `jnp.linalg.cholesky` is `lax.linalg.cholesky` (lower triangle). The primitive
    // handles tracing, device compilation and the host kernel, so no host-only branch.
    // Python promotes the operand to an inexact dtype before factorising.
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.cholesky must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    crate::_src::lax::linalg::cholesky(&promoted, true)
}


pub fn qr(a: &CoreIrValue, mode: &str) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> {
    let promoted = promote_inexact(a)?;
    match mode {
        "raw" => {
            let (r, taus) = crate::_src::lax::linalg::geqrf(&promoted)?;
            let transposed = crate::_src::numpy::lax_numpy::matrix_transpose(&r)?;
            Ok((Some(transposed), taus))
        }
        "reduced" | "full" | "r" => {
            let (q, r) = crate::_src::lax::linalg::qr(&promoted, false)?;
            if mode == "r" {
                Ok((None, r))
            } else {
                Ok((Some(q), r))
            }
        }
        "complete" => {
            let (q, r) = crate::_src::lax::linalg::qr(&promoted, true)?;
            Ok((Some(q), r))
        }
        other => Err(value_error(format!(
            "Unsupported QR decomposition mode '{other}'"
        ))),
    }
}

/// `jnp.linalg.svd`: Singular Value Decomposition delegating to `jax.scipy.linalg.svd`.
pub fn svd(
    a: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let promoted = promote_inexact(a)?;
    scipy_linalg::svd(&promoted, full_matrices, compute_uv)
}

/// `jnp.linalg.eigh`: Eigenvalues and eigenvectors of a symmetric/Hermitian matrix.
pub fn eigh(a: &CoreIrValue) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let promoted = promote_inexact(a)?;
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.eigh must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let (v, w) = crate::_src::lax::linalg::eigh(&promoted, true, true)?;
    Ok((w, Some(v)))
}

/// `jnp.linalg.eigvalsh`: Eigenvalues of a symmetric/Hermitian matrix.
pub fn eigvalsh(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_inexact(a)?;
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.eigh must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let (_v, w) = crate::_src::lax::linalg::eigh(&promoted, true, true)?;
    Ok(w)
}

/// `jnp.linalg.slogdet`: sign and natural logarithm of the determinant (row-scaled to avoid overflow).
pub fn slogdet(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to slogdet() must have shape [..., n, n], got {}",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    let complex = is_complex_dtype(dtype);
    let real_dtype = real_norm_dtype(dtype);
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    if n == 0 {
        let sign = crate::_src::numpy::array_creation::ones(batch_shape, dtype)?;
        let logdet = crate::_src::numpy::array_creation::zeros(batch_shape, real_dtype)?;
        return Ok((sign, logdet));
    }
    let (lu_factor, pivots, _permutation) = crate::_src::lax::linalg::lu(&promoted)?;
    let diag = diagonal(&lu_factor, 0)?;
    let zero = scalar_const(0.0, dtype);
    let is_zero = {
        let mask = crate::_src::numpy::ufuncs::equal(&diag, &zero)?;
        crate::_src::numpy::reductions::any(&mask, Some(&[-1]), false)?
    };
    let n_iota = crate::_src::lax::lax::iota(DType::Int32, &[n], 0)?;
    let pivots_ne = crate::_src::numpy::ufuncs::not_equal(&pivots, &n_iota)?;
    let pivots_ne_i32 = crate::_src::numpy::lax_numpy::astype(&pivots_ne, DType::Int32)?;
    let mut parity =
        crate::_src::numpy::reductions::sum(&pivots_ne_i32, Some(&[-1]), false)?;
    if !complex {
        let neg = crate::_src::numpy::ufuncs::less(&diag, &zero)?;
        let neg_i32 = crate::_src::numpy::lax_numpy::astype(&neg, DType::Int32)?;
        let neg_count = crate::_src::numpy::reductions::sum(&neg_i32, Some(&[-1]), false)?;
        parity = crate::_src::numpy::ufuncs::add(&parity, &neg_count)?;
    }
    let two_i32 = scalar_const(2.0, DType::Int32);
    let parity_mod = crate::_src::numpy::ufuncs::remainder(&parity, &two_i32)?;
    let parity_mod_f = crate::_src::numpy::lax_numpy::astype(&parity_mod, dtype)?;
    let two = scalar_const(2.0, dtype);
    let one = scalar_const(1.0, dtype);
    let twice = crate::_src::numpy::ufuncs::multiply(&parity_mod_f, &two)?;
    let sign_factor = crate::_src::numpy::ufuncs::subtract(&one, &twice)?;
    let sign_raw = if complex {
        let abs_diag = crate::_src::numpy::ufuncs::absolute(&diag)?;
        let abs_as_dtype = crate::_src::numpy::lax_numpy::astype(&abs_diag, dtype)?;
        let unit = crate::_src::numpy::ufuncs::divide(&diag, &abs_as_dtype)?;
        let sign_prod = crate::_src::numpy::reductions::prod(&unit, Some(&[-1]), false)?;
        crate::_src::numpy::ufuncs::multiply(&sign_prod, &sign_factor)?
    } else {
        sign_factor
    };
    let zeros_batch = filled_const(0.0, batch_shape, dtype)?;
    let sign = crate::_src::numpy::lax_numpy::where_(&is_zero, &zeros_batch, &sign_raw)?;
    let abs_diag = crate::_src::numpy::ufuncs::absolute(&diag)?;
    let log_abs =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::log_p(), &abs_diag)?;
    let log_sum = crate::_src::numpy::reductions::sum(&log_abs, Some(&[-1]), false)?;
    let neg_inf_batch = filled_const(f64::NEG_INFINITY, batch_shape, real_dtype)?;
    let logdet = crate::_src::numpy::lax_numpy::where_(&is_zero, &neg_inf_batch, &log_sum)?;
    Ok((sign, logdet))
}

pub fn trace(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if shape.len() < 2 {
        return Err(value_error(format!(
            "trace requires at least 2 dimensions; got ndim={}",
            shape.len()
        )));
    }
    let diag_vals = diagonal(a, 0)?;
    super::reductions::sum(&diag_vals, Some(&[-1]), false)
}

/// `jnp.linalg.diagonal`: return specified diagonals of the last two axes.
pub fn diagonal(a: &CoreIrValue, offset: isize) -> Result<CoreIrValue, CoreIrError> {
    // Python's `diagonal` is a gather over the last two axes, so the result keeps the input dtype
    // (this used to return a host buffer, which also broke int/bool dtypes through `diag`).
    let shape = crate::_src::lax::eval::host_shape(a)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(value_error(format!(
            "diagonal requires at least 2 dimensions; got ndim={rank}"
        )));
    }
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    let (row_start, column_start, length) = if offset >= 0 {
        let off = offset as usize;
        (0usize, off, rows.min(cols.saturating_sub(off)))
    } else {
        let off = offset.unsigned_abs();
        (off, 0usize, cols.min(rows.saturating_sub(off)))
    };
    let batch_shape = &shape[..rank - 2];
    let batch: usize = batch_shape.iter().product::<usize>().max(1);
    let flat = crate::_src::numpy::lax_numpy::reshape(
        a,
        &[batch as isize, rows as isize, cols as isize],
    )?;
    let int_constant = |value: usize| -> CoreIrValue {
        crate::_src::numpy::lax_numpy::scalar_i32_val(value as i32)
    };
    let steps = crate::_src::lax::lax::iota(DType::Int32, &[length], 0)?;
    let rows_index = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::add_p(),
        &steps,
        &int_constant(row_start),
    )?;
    let columns_index = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::add_p(),
        &steps,
        &int_constant(column_start),
    )?;
    let batch_index = crate::_src::lax::lax::iota(DType::Int32, &[batch, 1], 0)?;
    let index = crate::_src::lax::lax::concatenate(
        &[
            crate::_src::numpy::lax_numpy::expand_dims(
                &crate::_src::numpy::lax_numpy::broadcast_to(&batch_index, &[batch, length])?,
                2,
            )?,
            crate::_src::numpy::lax_numpy::expand_dims(
                &crate::_src::numpy::lax_numpy::broadcast_to(
                    &crate::_src::numpy::lax_numpy::expand_dims(&rows_index, 0)?,
                    &[batch, length],
                )?,
                2,
            )?,
            crate::_src::numpy::lax_numpy::expand_dims(
                &crate::_src::numpy::lax_numpy::broadcast_to(
                    &crate::_src::numpy::lax_numpy::expand_dims(&columns_index, 0)?,
                    &[batch, length],
                )?,
                2,
            )?,
        ],
        2,
    )?;
    let gathered = crate::_src::lax::lax::gather(
        &flat,
        &index,
        crate::_src::lax::lax::GatherDimensionNumbers {
            offset_dims: Vec::new(),
            collapsed_slice_dims: vec![0, 1, 2],
            start_index_map: vec![0, 1, 2],
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
        },
        &[1, 1, 1],
        crate::_src::lax::lax::GatherScatterMode::PromiseInBounds,
    )?;
    let mut out_shape: Vec<isize> = batch_shape.iter().map(|&d| d as isize).collect();
    out_shape.push(length as isize);
    crate::_src::numpy::lax_numpy::reshape(&gathered, &out_shape)
}

/// `jnp.linalg.matrix_transpose`: transpose the last two axes.
pub fn matrix_transpose(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = crate::_src::numpy::lax_numpy::host_shape(a)?.len();
    if rank < 2 {
        return Err(value_error(format!(
            "matrix_transpose requires at least 2 dimensions; got ndim={rank}"
        )));
    }
    super::lax_numpy::matrix_transpose(a)
}

/// `jnp.linalg.cross`: cross product of two 3-D vectors.
pub fn cross(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::cross(a, b)
}

/// `jnp.linalg.outer`: outer product of two 1-D vectors.
pub fn outer(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let r1 = crate::_src::numpy::lax_numpy::host_shape(a)?.len();
    let r2 = crate::_src::numpy::lax_numpy::host_shape(b)?.len();
    if r1 != 1 || r2 != 1 {
        return Err(value_error(format!(
            "Input arrays must be one-dimensional, but they are x1.ndim={r1} x2.ndim={r2}"
        )));
    }
    super::tensor_contractions::outer(a, b)
}

/// `jnp.linalg.vecdot`: vector dot product along the last axis (conjugates first arg).
pub fn vecdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::tensor_contractions::vecdot(a, b)
}

/// `jnp.linalg.matmul_`: matrix product of two 2-D arrays.
pub fn matmul_(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::tensor_contractions::matmul(a, b)
}

fn dtype_eps(dtype: DType) -> f64 {
    match dtype {
        DType::Float64 | DType::Complex128 => f64::EPSILON,
        _ => f32::EPSILON as f64,
    }
}

/// `jnp.linalg.eig` over the native LAPACK `geev` primitive.
pub fn eig(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let promoted = promote_inexact(a)?;
    let outputs = crate::_src::lax::linalg::eig(&promoted, false, true)?;
    if outputs.len() != 2 {
        return Err(value_error("eig returned an unexpected number of results"));
    }
    Ok((outputs[0].clone(), outputs[1].clone()))
}

/// `jnp.linalg.eigvals` over the native LAPACK `geev` primitive.
pub fn eigvals(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_inexact(a)?;
    let outputs = crate::_src::lax::linalg::eig(&promoted, false, false)?;
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| value_error("eig returned no eigenvalues"))
}

/// `jnp.linalg.pinv`: Moore-Penrose pseudoinverse via `faer` thin SVD.
pub fn pinv(a: &CoreIrValue, rcond: Option<f64>) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_inexact(a)?;
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Argument to pinv must be at least 2-dimensional, got {}.",
            py_shape(&shape)
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch_shape = &shape[..shape.len() - 2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    let mut out_shape = batch_shape.to_vec();
    out_shape.push(n);
    out_shape.push(m);
    if m == 0 || n == 0 || batch_shape.iter().any(|&d| d == 0) {
        return crate::_src::numpy::array_creation::zeros(&out_shape, dtype);
    }
    let arr = crate::_src::numpy::ufuncs::conj(&promoted)?;
    let rcond_val = rcond.unwrap_or(10.0 * m.max(n) as f64 * dtype_eps(dtype));
    let real_dt = real_norm_dtype(dtype);
    let (u_opt, s, vt_opt) = crate::_src::lax::linalg::svd(&arr, false, true)?;
    let u = u_opt.ok_or_else(|| value_error("pinv svd did not return u"))?;
    let vt = vt_opt.ok_or_else(|| value_error("pinv svd did not return vh"))?;
    let s_shape = crate::_src::numpy::lax_numpy::host_shape(&s)?;
    let mut starts = vec![0usize; s_shape.len()];
    let mut limits = s_shape.clone();
    limits[s_shape.len() - 1] = 1;
    let _ = k;
    let s_first = crate::_src::lax::lax::slice(&s, &starts, &limits, None)?;
    starts.clear();
    let rtol_scalar = scalar_const(rcond_val, real_dt);
    let cutoff = crate::_src::numpy::ufuncs::multiply(&s_first, &rtol_scalar)?;
    let s_as_u = crate::_src::numpy::lax_numpy::astype(&s, dtype)?;
    let inf_matrix = filled_const(f64::INFINITY, &s_shape, dtype)?;
    let keep = crate::_src::numpy::ufuncs::greater(&s, &cutoff)?;
    let s_safe = crate::_src::numpy::lax_numpy::where_(&keep, &s_as_u, &inf_matrix)?;
    let u_mt = crate::_src::numpy::lax_numpy::matrix_transpose(&u)?;
    let u_mt_shape = crate::_src::numpy::lax_numpy::host_shape(&u_mt)?;
    let s_dims: Vec<usize> = (0..s_shape.len()).collect();
    let s_b = crate::_src::lax::lax::broadcast_in_dim(&s_safe, &u_mt_shape, &s_dims)?;
    let scaled = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::div_p(),
        &u_mt,
        &s_b,
    )?;
    let vt_mt = crate::_src::numpy::lax_numpy::matrix_transpose(&vt)?;
    let result = crate::_src::numpy::tensor_contractions::matmul(&vt_mt, &scaled)?;
    crate::_src::numpy::lax_numpy::astype(&result, dtype)
}

/// `jnp.linalg.lstsq`: linear least-squares solution via `faer` thin SVD.
/// Returns `(solution, residuals, rank, singular_values)`.
/// `jnp.linalg.lstsq` over `jax/_src/numpy/linalg.py::_lstsq` primitives.
/// Returns `(solution, residuals, rank, singular_values)`.
pub fn lstsq(
    a: &CoreIrValue,
    b: &CoreIrValue,
    rcond: Option<f64>,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::lax::lax;
    let pa = promote_inexact(a)?;
    let pb = promote_inexact(b)?;
    let (pa, pb) = crate::_src::numpy::lax_numpy::promote_binary_args(&pa, &pb)?;
    let a_shape = crate::_src::numpy::lax_numpy::host_shape(&pa)?;
    let b_shape_in = crate::_src::numpy::lax_numpy::host_shape(&pb)?;
    if a_shape.is_empty() || b_shape_in.is_empty() {
        return Err(value_error("Leading dimensions of input arrays must match"));
    }
    if a_shape[0] != b_shape_in[0] {
        return Err(value_error("Leading dimensions of input arrays must match"));
    }
    let b_orig_ndim = b_shape_in.len();
    let b = if b_orig_ndim == 1 {
        crate::_src::numpy::lax_numpy::reshape(&pb, &[b_shape_in[0] as isize, 1])?
    } else {
        pb
    };
    if a_shape.len() != 2 {
        return Err(type_error(format!(
            "{}-dimensional array given. Array must be two-dimensional",
            a_shape.len()
        )));
    }
    let b_shape = crate::_src::numpy::lax_numpy::host_shape(&b)?;
    if b_shape.len() != 2 {
        return Err(type_error(format!(
            "{}-dimensional array given. Array must be one or two-dimensional",
            b_shape.len()
        )));
    }
    let m = a_shape[0];
    let n = a_shape[1];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&pa)?;
    let rank_dtype = if dtype_config().enable_x64 {
        DType::Int64
    } else {
        DType::Int32
    };
    let (x, rank, s) = if m == 0 || n == 0 || b_shape[1] == 0 {
        let s = crate::_src::numpy::array_creation::zeros(&[0], dtype)?;
        let rank = if rank_dtype == DType::Int64 {
            crate::_src::numpy::lax_numpy::scalar_i64(0)
        } else {
            crate::_src::numpy::lax_numpy::scalar_i32_val(0)
        };
        let mut x_shape = vec![n, b_shape[1]];
        if b_shape.is_empty() {
            x_shape = vec![n];
        }
        let x = crate::_src::numpy::array_creation::zeros(&x_shape, dtype)?;
        (x, rank, s)
    } else {
        let rcond_val = match rcond {
            None => dtype_eps(dtype) * n.max(m) as f64,
            Some(r) if r < 0.0 => dtype_eps(dtype),
            Some(r) => r,
        };
        let (u_opt, s, vt_opt) = svd(&pa, false, true)?;
        let u = u_opt.ok_or_else(|| value_error("lstsq svd did not return u"))?;
        let vt = vt_opt.ok_or_else(|| value_error("lstsq svd did not return vh"))?;
        let s_shape = crate::_src::numpy::lax_numpy::host_shape(&s)?;
        let s_dtype = crate::_src::numpy::lax_numpy::value_dtype(&s)?;
        let s_rank = s_shape.len();
        let mut first_limits = s_shape.clone();
        first_limits[s_rank - 1] = 1;
        let first_starts = vec![0usize; s_rank];
        let s0_slice = lax::slice(&s, &first_starts, &first_limits, None)?;
        let s0 = crate::_src::numpy::lax_numpy::reshape(&s0_slice, &[])?;
        let rcond_s = scalar_const(rcond_val, s_dtype);
        let cutoff = crate::_src::numpy::ufuncs::multiply(&rcond_s, &s0)?;
        let s_positive = crate::_src::numpy::ufuncs::greater(&s, &scalar_const(0.0, s_dtype))?;
        let s_above =
            crate::_src::numpy::ufuncs::greater_equal(&s, &cutoff)?;
        let mask = crate::_src::numpy::ufuncs::logical_and(&s_positive, &s_above)?;
        let rank = crate::_src::numpy::reductions::sum(&mask, None, false)?;
        let one_s = scalar_const(1.0, s_dtype);
        let safe_s = crate::_src::numpy::lax_numpy::where_(&mask, &s, &one_s)?;
        let safe_s = crate::_src::numpy::lax_numpy::astype(&safe_s, dtype)?;
        let one_d = scalar_const(1.0, dtype);
        let zero_d = scalar_const(0.0, dtype);
        let inv_s = crate::_src::numpy::lax_numpy::binary(lax::div_p(), &one_d, &safe_s)?;
        let s_inv_1d = crate::_src::numpy::lax_numpy::where_(&mask, &inv_s, &zero_d)?;
        let s_inv = crate::_src::numpy::lax_numpy::expand_dims(&s_inv_1d, 1)?;
        let u_conj = crate::_src::numpy::ufuncs::conj(&u)?;
        let u_h = crate::_src::numpy::lax_numpy::matrix_transpose(&u_conj)?;
        let u_tb = crate::_src::numpy::tensor_contractions::matmul(&u_h, &b)?;
        let scaled = crate::_src::numpy::lax_numpy::binary(lax::mul_p(), &s_inv, &u_tb)?;
        let vt_conj = crate::_src::numpy::ufuncs::conj(&vt)?;
        let vt_h = crate::_src::numpy::lax_numpy::matrix_transpose(&vt_conj)?;
        let x = crate::_src::numpy::tensor_contractions::matmul(&vt_h, &scaled)?;
        (x, rank, s)
    };
    let b_estimate = crate::_src::numpy::tensor_contractions::matmul(&pa, &x)?;
    let diff = crate::_src::numpy::ufuncs::subtract(&b, &b_estimate)?;
    let n0 = norm(&diff, None, Some(&[0]), false)?;
    let residual = crate::_src::numpy::ufuncs::multiply(&n0, &n0)?;
    let x = if b_orig_ndim == 1 {
        crate::_src::numpy::lax_numpy::reshape(&x, &[-1])?
    } else {
        x
    };
    Ok((x, residual, rank, s))
}

/// `jnp.linalg.matrix_norm`: matrix norm over the last two axes.
pub fn matrix_norm(
    x: &CoreIrValue,
    ord: Option<&str>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let rank = crate::_src::numpy::lax_numpy::host_shape(x)?.len();
    if rank < 2 {
        return Err(value_error(format!(
            "matrix_norm requires at least 2 dimensions; got ndim={rank}"
        )));
    }
    norm(x, Some(ord.unwrap_or("fro")), Some(&[-2, -1]), keepdims)
}

/// `jnp.linalg.vector_norm`: vector norm over the specified axes (never matrix norm).
pub fn vector_norm(
    x: &CoreIrValue,
    ord: Option<&str>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_inexact(x)?;
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
    let out_dtype = real_norm_dtype(crate::_src::numpy::lax_numpy::value_dtype(&promoted)?);
    let axes = canonicalize_linalg_axes(axis, shape.len())?;
    let axes_isize: Vec<isize> = axes.iter().map(|&a| a as isize).collect();
    let axes_opt = if axes_isize.is_empty() {
        None
    } else {
        Some(axes_isize.as_slice())
    };
    let abs = crate::_src::numpy::ufuncs::absolute(&promoted)?;
    match ord.unwrap_or("2") {
        "2" => {
            let conj = crate::_src::numpy::ufuncs::conj(&promoted)?;
            let product = crate::_src::numpy::ufuncs::multiply(&promoted, &conj)?;
            let real_part = crate::_src::numpy::ufuncs::real(&product)?;
            let summed = crate::_src::numpy::reductions::sum(&real_part, axes_opt, keepdims)?;
            crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::sqrt_p(), &summed)
        }
        "1" => crate::_src::numpy::reductions::sum(&abs, axes_opt, keepdims),
        "inf" => crate::_src::numpy::reductions::max(&abs, axes_opt, keepdims),
        "-inf" => crate::_src::numpy::reductions::min(&abs, axes_opt, keepdims),
        "0" => {
            let zero = scalar_const(0.0, out_dtype);
            let nonzeros = crate::_src::numpy::ufuncs::not_equal(&abs, &zero)?;
            let as_float = crate::_src::numpy::lax_numpy::astype(&nonzeros, out_dtype)?;
            crate::_src::numpy::reductions::sum(&as_float, axes_opt, keepdims)
        }
        order => {
            let p: f64 = order.parse().map_err(|_| {
                value_error(format!("Invalid order '{order}' for vector norm."))
            })?;
            if p == 0.0 {
                let zero = scalar_const(0.0, out_dtype);
                let nonzeros = crate::_src::numpy::ufuncs::not_equal(&abs, &zero)?;
                let as_float = crate::_src::numpy::lax_numpy::astype(&nonzeros, out_dtype)?;
                return crate::_src::numpy::reductions::sum(&as_float, axes_opt, keepdims);
            }
            if p.is_infinite() {
                return if p.is_sign_positive() {
                    crate::_src::numpy::reductions::max(&abs, axes_opt, keepdims)
                } else {
                    crate::_src::numpy::reductions::min(&abs, axes_opt, keepdims)
                };
            }
            let power_const = scalar_const(p, out_dtype);
            let powered = crate::_src::numpy::lax_numpy::binary(
                crate::_src::lax::lax::pow_p(),
                &abs,
                &power_const,
            )?;
            let summed = crate::_src::numpy::reductions::sum(&powered, axes_opt, keepdims)?;
            let inv_const = scalar_const(1.0 / p, out_dtype);
            crate::_src::numpy::lax_numpy::binary(
                crate::_src::lax::lax::pow_p(),
                &summed,
                &inv_const,
            )
        }
    }
}

/// `jnp.linalg.matrix_rank`: matrix rank estimated via SVD singular values > tol.
pub fn matrix_rank(m: &CoreIrValue, rtol: Option<f64>) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_inexact(m)?;
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    let real_dt = real_norm_dtype(dtype);
    if shape.len() < 2 {
        let abs = crate::_src::numpy::ufuncs::absolute(&promoted)?;
        let zero = scalar_const(0.0, real_dt);
        let nz = crate::_src::numpy::ufuncs::not_equal(&abs, &zero)?;
        let any = crate::_src::numpy::reductions::any(&nz, None, false)?;
        return crate::_src::numpy::lax_numpy::astype(&any, DType::Int32);
    }
    let rows = shape[shape.len() - 2];
    let cols = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let real_dt = real_norm_dtype(dtype);
    let eps = dtype_eps(real_dt);
    let (_, singular, _) = crate::_src::lax::linalg::svd(&promoted, false, false)?;
    let s_shape = crate::_src::numpy::lax_numpy::host_shape(&singular)?;
    let cutoff = match rtol {
        Some(value) => {
            let scalar = scalar_const(value, real_dt);
            crate::_src::lax::lax::broadcast_in_dim(&scalar, &s_shape, &[])?
        }
        None => {
            let s_max = crate::_src::numpy::reductions::max(&singular, Some(&[-1]), false)?;
            let scale = scalar_const(rows.max(cols) as f64 * eps, real_dt);
            let per_batch = crate::_src::numpy::ufuncs::multiply(&s_max, &scale)?;
            let dims: Vec<usize> = (0..batch_shape.len()).collect();
            crate::_src::lax::lax::broadcast_in_dim(&per_batch, &s_shape, &dims)?
        }
    };
    let above = crate::_src::numpy::ufuncs::greater(&singular, &cutoff)?;
    let out_dt = if dtype_config().enable_x64 {
        DType::Int64
    } else {
        DType::Int32
    };
    let as_int = crate::_src::numpy::lax_numpy::astype(&above, out_dt)?;
    crate::_src::numpy::reductions::sum(&as_int, Some(&[-1]), false)
}

/// `jnp.linalg.cond` composed of primitives (`jax/_src/numpy/linalg.py:cond`).
pub fn cond(x: &CoreIrValue, p: Option<&str>) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(x)?;
    if shape.len() < 2 {
        return Err(value_error(format!(
            "jnp.linalg.cond: input array must be at least 2D; got arr.shape={}",
            py_shape(&shape)
        )));
    }
    if shape[shape.len() - 1] == 0 || shape[shape.len() - 2] == 0 {
        return Err(value_error(format!(
            "jnp.linalg.cond: input array must not be empty; got arr.shape={}",
            py_shape(&shape)
        )));
    }
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let batch_shape = &shape[..shape.len() - 2];
    let r = match p {
        None | Some("2") | Some("-2") => {
            let (_, singular, _) = svd(x, false, false)?;
            let s_shape = crate::_src::numpy::lax_numpy::host_shape(&singular)?;
            let rlen = s_shape.len();
            let mut first_limits = s_shape.clone();
            first_limits[rlen - 1] = 1;
            let first_slice =
                crate::_src::lax::lax::slice(&singular, &vec![0usize; rlen], &first_limits, None)?;
            let batch_isize: Vec<isize> = batch_shape.iter().map(|&d| d as isize).collect();
            let s_first = crate::_src::numpy::lax_numpy::reshape(&first_slice, &batch_isize)?;
            let mut last_starts = vec![0usize; rlen];
            last_starts[rlen - 1] = s_shape[rlen - 1] - 1;
            let last_slice = crate::_src::lax::lax::slice(
                &singular,
                &last_starts,
                &s_shape,
                None,
            )?;
            let s_last = crate::_src::numpy::lax_numpy::reshape(&last_slice, &batch_isize)?;
            if p == Some("-2") {
                crate::_src::numpy::lax_numpy::binary(
                    crate::_src::lax::lax::div_p(),
                    &s_last,
                    &s_first,
                )?
            } else {
                crate::_src::numpy::lax_numpy::binary(
                    crate::_src::lax::lax::div_p(),
                    &s_first,
                    &s_last,
                )?
            }
        }
        order => {
            let ord = order.unwrap_or("fro");
            if shape[shape.len() - 2] != shape[shape.len() - 1] {
                return Err(value_error(format!(
                    "jnp.linalg.cond: for p={ord}, array must be square; got arr.shape={}",
                    py_shape(&shape)
                )));
            }
            let n_x = norm(x, Some(ord), Some(&[-2, -1]), false)?;
            let x_inv = inv(x)?;
            let n_inv = norm(&x_inv, Some(ord), Some(&[-2, -1]), false)?;
            crate::_src::numpy::ufuncs::multiply(&n_x, &n_inv)?
        }
    };
    // Convert NaNs to infs where the original array has no NaNs.
    let r_is_nan = crate::_src::numpy::ufuncs::isnan(&r)?;
    let x_nan = if is_complex_dtype(dtype) {
        let re = crate::_src::numpy::ufuncs::real(x)?;
        let im = crate::_src::numpy::ufuncs::imag(x)?;
        crate::_src::numpy::ufuncs::logical_or(
            &crate::_src::numpy::ufuncs::isnan(&re)?,
            &crate::_src::numpy::ufuncs::isnan(&im)?,
        )?
    } else {
        crate::_src::numpy::ufuncs::isnan(x)?
    };
    let x_has_nan = crate::_src::numpy::reductions::any(&x_nan, Some(&[-2, -1]), false)?;
    let convert = crate::_src::numpy::ufuncs::logical_and(
        &r_is_nan,
        &crate::_src::numpy::ufuncs::logical_not(&x_has_nan)?,
    )?;
    let r_shape = crate::_src::numpy::lax_numpy::host_shape(&r)?;
    let r_dtype = crate::_src::numpy::lax_numpy::value_dtype(&r)?;
    let inf_scalar = scalar_const(f64::INFINITY, r_dtype);
    let inf_value = crate::_src::lax::lax::broadcast_in_dim(&inf_scalar, &r_shape, &[])?;
    crate::_src::numpy::lax_numpy::where_(&convert, &inf_value, &r)
}

/// `jnp.linalg.multi_dot`: chained matrix product using optimal parenthesization DP.
pub fn multi_dot(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if arrays.len() < 2 {
        return Err(value_error("multi_dot expects at least two arrays"));
    }
    let first_ndim = crate::_src::numpy::lax_numpy::host_shape(&arrays[0])?.len();
    let last_ndim = crate::_src::numpy::lax_numpy::host_shape(&arrays[arrays.len() - 1])?.len();
    if first_ndim == 0 || first_ndim > 2 || last_ndim == 0 || last_ndim > 2 {
        return Err(value_error(
            "multi_dot first and last arrays must be 1D or 2D",
        ));
    }
    for (idx, arr) in arrays.iter().enumerate().skip(1).take(arrays.len() - 2) {
        if crate::_src::numpy::lax_numpy::host_shape(arr)?.len() != 2 {
            return Err(value_error(format!(
                "multi_dot intermediate array at index {idx} must be 2D"
            )));
        }
    }
    let mut mats: Vec<CoreIrValue> = Vec::with_capacity(arrays.len());
    for (idx, arr) in arrays.iter().enumerate() {
        let shape = crate::_src::numpy::lax_numpy::host_shape(arr)?;
        if idx == 0 && first_ndim == 1 {
            let n = shape[0];
            let reshaped = crate::_src::numpy::lax_numpy::reshape(arr, &[1, n as isize])?;
            mats.push(reshaped);
        } else if idx + 1 == arrays.len() && last_ndim == 1 {
            let n = shape[0];
            let reshaped = crate::_src::numpy::lax_numpy::reshape(arr, &[n as isize, 1])?;
            mats.push(reshaped);
        } else {
            mats.push(Arc::clone(arr));
        }
    }
    let count = mats.len();
    let mut dims = Vec::with_capacity(count + 1);
    dims.push(crate::_src::numpy::lax_numpy::host_shape(&mats[0])?[0]);
    for (i, m) in mats.iter().enumerate() {
        let s = crate::_src::numpy::lax_numpy::host_shape(m)?;
        if s[0] != dims[i] {
            return Err(value_error(format!(
                "Incompatible shapes in multi_dot at index {i}: expected leading dim {}, got {}",
                dims[i], s[0]
            )));
        }
        dims.push(s[1]);
    }
    let mut cost = vec![vec![0u128; count]; count];
    let mut split = vec![vec![0usize; count]; count];
    for len in 2..=count {
        for i in 0..=count - len {
            let j = i + len - 1;
            let mut best = u128::MAX;
            let mut best_k = i;
            for k in i..j {
                let c = cost[i][k]
                    .saturating_add(cost[k + 1][j])
                    .saturating_add((dims[i] as u128) * (dims[k + 1] as u128) * (dims[j + 1] as u128));
                if c < best {
                    best = c;
                    best_k = k;
                }
            }
            cost[i][j] = best;
            split[i][j] = best_k;
        }
    }
    fn eval_chain(
        mats: &[CoreIrValue],
        split: &[Vec<usize>],
        i: usize,
        j: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        if i == j {
            return Ok(Arc::clone(&mats[i]));
        }
        let k = split[i][j];
        let left = eval_chain(mats, split, i, k)?;
        let right = eval_chain(mats, split, k + 1, j)?;
        matmul_(&left, &right)
    }
    let product = eval_chain(&mats, &split, 0, count - 1)?;
    let prod_shape = crate::_src::numpy::lax_numpy::host_shape(&product)?;
    let final_shape: Option<Vec<isize>> = match (first_ndim == 1, last_ndim == 1) {
        (true, true) => Some(vec![]),
        (true, false) => Some(vec![prod_shape[1] as isize]),
        (false, true) => Some(vec![prod_shape[0] as isize]),
        (false, false) => None,
    };
    if let Some(target) = final_shape {
        crate::_src::numpy::lax_numpy::reshape(&product, &target)
    } else {
        Ok(product)
    }
}

/// `jnp.linalg.tensorinv`: invert an N-dimensional tensor by reshaping to 2D square matrix.
pub fn tensorinv(a: &CoreIrValue, ind: usize) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    if ind == 0 || ind > shape.len() {
        return Err(value_error(format!(
            "Invalid ind argument {ind} for array of dimension {}",
            shape.len()
        )));
    }
    let left = &shape[..ind];
    let right = &shape[ind..];
    let prod: usize = left.iter().product();
    let prod_right: usize = right.iter().product();
    if prod != prod_right {
        return Err(value_error(format!(
            "Inconsistent shapes for tensorinv: product of first {ind} axes ({prod}) != product of remaining axes ({prod_right})"
        )));
    }
    let mat2d = crate::_src::numpy::lax_numpy::reshape(a, &[prod as isize, prod as isize])?;
    let inv2d = inv(&mat2d)?;
    let mut out_shape: Vec<isize> = right.iter().map(|&d| d as isize).collect();
    out_shape.extend(left.iter().map(|&d| d as isize));
    crate::_src::numpy::lax_numpy::reshape(&inv2d, &out_shape)
}

/// `jnp.linalg.tensorsolve`: solve the tensor equation `a x = b` for `x`.
pub fn tensorsolve(
    a: &CoreIrValue,
    b: &CoreIrValue,
    axes: Option<&[isize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let a_shape_orig = crate::_src::numpy::lax_numpy::host_shape(a)?;
    let b_shape = crate::_src::numpy::lax_numpy::host_shape(b)?;
    let a_moved: CoreIrValue = if let Some(ax) = axes {
        let moved = canonicalize_linalg_axes(Some(ax), a_shape_orig.len())?;
        let mut perm: Vec<usize> = (0..a_shape_orig.len())
            .filter(|dim| !moved.contains(dim))
            .collect();
        perm.extend(moved);
        let perm_isize: Vec<isize> = perm.iter().map(|&d| d as isize).collect();
        crate::_src::numpy::lax_numpy::transpose(a, Some(&perm_isize))?
    } else {
        a.clone()
    };
    let a_shape = crate::_src::numpy::lax_numpy::host_shape(&a_moved)?;
    if a_shape.len() < b_shape.len() {
        return Err(value_error(format!(
            "tensorsolve requires a.ndim ({}) >= b.ndim ({})",
            a_shape.len(),
            b_shape.len()
        )));
    }
    let out_shape = &a_shape[b_shape.len()..];
    let prod: usize = out_shape.iter().product();
    let leading_prod: usize = a_shape[..b_shape.len()].iter().product();
    let b_prod: usize = b_shape.iter().product();
    if prod != leading_prod || prod != b_prod {
        return Err(value_error(format!(
            "Input arrays must be square for tensorsolve: a.shape={}, b.shape={}",
            py_shape(&a_shape),
            py_shape(&b_shape)
        )));
    }
    let a2d = crate::_src::numpy::lax_numpy::reshape(&a_moved, &[prod as isize, prod as isize])?;
    let b1d = crate::_src::numpy::lax_numpy::reshape(b, &[prod as isize])?;
    let sol1d = solve(&a2d, &b1d)?;
    let target: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
    crate::_src::numpy::lax_numpy::reshape(&sol1d, &target)
}

