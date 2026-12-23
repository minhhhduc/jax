//! Port of the host-computable parts of `jax/_src/numpy/linalg.py`.
//!
//! Matrix decompositions that need LAPACK-class kernels (`eig`, `svd`, `pinv`)
//! are not part of this module; the provided norms and solvers reuse the
//! translated `jax.scipy.linalg` host routines.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{
    HostArray, Num, num_to_f64, nums_to_storage, row_major_strides, storage_to_nums,
};
use crate::scipy::linalg as scipy_linalg;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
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

fn float_values(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn build(values: &[f64], shape: &[usize], dtype: crate::_src::dtypes::DType) -> CoreIrValue {
    let nums: Vec<Num> = values.iter().map(|&value| Num::F(value)).collect();
    Arc::new(
        HostArray::from_storage(shape.to_vec(), nums_to_storage(&nums, dtype))
            .expect("linalg result shape matches the buffer"),
    ) as CoreIrValue
}

/// Reduce values grouped by the given axes.
fn reduce_axes(
    values: &[f64],
    shape: &[usize],
    axes: &[usize],
    keepdims: bool,
    init: f64,
    combine: impl Fn(f64, f64) -> f64,
) -> (Vec<f64>, Vec<usize>) {
    let strides = row_major_strides(shape);
    let keep_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .map(|(dim, &size)| if axes.contains(&dim) { 1 } else { size })
        .collect();
    let out_size: usize = keep_shape.iter().product();
    let out_strides = row_major_strides(&keep_shape);
    let mut output = vec![init; out_size];
    let mut seen = vec![false; out_size];
    for (flat, &value) in values.iter().enumerate() {
        let mut remainder = flat;
        let mut out_flat = 0usize;
        for dim in 0..shape.len() {
            let coordinate = remainder.checked_div(strides[dim]).unwrap_or(0);
            remainder %= strides[dim].max(1);
            if !axes.contains(&dim) {
                out_flat += coordinate * out_strides[dim];
            }
        }
        if seen[out_flat] {
            output[out_flat] = combine(output[out_flat], value);
        } else {
            output[out_flat] = value;
            seen[out_flat] = true;
        }
    }
    let result_shape = if keepdims {
        keep_shape
    } else {
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| !axes.contains(dim))
            .map(|(_, &size)| size)
            .collect()
    };
    (output, result_shape)
}

/// `jnp.linalg.norm`.
///
/// Supports vector norms (`ord` = `None`, `2`, `1`, `inf`, `-inf`, `0` or a
/// general `p`) and matrix Frobenius/`1`/`inf` norms; `ord=2`/`nuc` on matrices
/// need an SVD and report `NotImplementedError`.
pub fn norm(
    x: &CoreIrValue,
    ord: Option<&str>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?;
    let shape = array.shape().to_vec();
    let rank = shape.len();
    let values = float_values(array);
    let axis_was_omitted = axis.is_none();
    let axes = canonicalize_linalg_axes(axis, rank)?;
    if axis_was_omitted && ord.is_none() {
        let squares: Vec<f64> = values.iter().map(|value| value * value).collect();
        let (sums, out_shape) = reduce_axes(&squares, &shape, &axes, keepdims, 0.0, |a, b| a + b);
        return Ok(build(
            &sums.iter().map(|value| value.sqrt()).collect::<Vec<_>>(),
            &out_shape,
            array.dtype(),
        ));
    }
    let is_matrix = axes.len() == 2;
    if is_matrix {
        let rows = shape[axes[0]];
        let columns = shape[axes[1]];
        match ord {
            None | Some("fro") | Some("f") => {
                let squares: Vec<f64> = values.iter().map(|value| value * value).collect();
                let (sums, out_shape) =
                    reduce_axes(&squares, &shape, &axes, keepdims, 0.0, |a, b| a + b);
                return Ok(build(
                    &sums.iter().map(|value| value.sqrt()).collect::<Vec<_>>(),
                    &out_shape,
                    array.dtype(),
                ));
            }
            Some("1") => {
                let (maxima, out_shape) =
                    matrix_norm_1(&values, &shape, axes[0], axes[1], keepdims);
                let _ = (rows, columns);
                return Ok(build(&maxima, &out_shape, array.dtype()));
            }
            Some("inf") => {
                let (maxima, out_shape) =
                    matrix_norm_inf(&values, &shape, axes[0], axes[1], keepdims);
                let _ = (rows, columns);
                return Ok(build(&maxima, &out_shape, array.dtype()));
            }
            Some(other) => {
                return Err(not_implemented(format!(
                    "jnp.linalg.norm matrix ord {other:?} needs an SVD kernel"
                )));
            }
        }
    }
    let absolute: Vec<f64> = values.iter().map(|value| value.abs()).collect();
    let (result, out_shape) = match ord {
        None | Some("2") => {
            let squares: Vec<f64> = absolute.iter().map(|value| value * value).collect();
            let (sums, out_shape) =
                reduce_axes(&squares, &shape, &axes, keepdims, 0.0, |a, b| a + b);
            (sums.iter().map(|value| value.sqrt()).collect(), out_shape)
        }
        Some("1") => reduce_axes(&absolute, &shape, &axes, keepdims, 0.0, |a, b| a + b),
        Some("inf") => reduce_axes(
            &absolute,
            &shape,
            &axes,
            keepdims,
            f64::NEG_INFINITY,
            f64::max,
        ),
        Some("-inf") => reduce_axes(&absolute, &shape, &axes, keepdims, f64::INFINITY, f64::min),
        Some("0") => {
            let nonzeros: Vec<f64> = values
                .iter()
                .map(|&value| f64::from(u8::from(value != 0.0)))
                .collect();
            reduce_axes(&nonzeros, &shape, &axes, keepdims, 0.0, |a, b| a + b)
        }
        Some(order) => {
            let p: f64 = order
                .parse()
                .map_err(|_| value_error(format!("Invalid norm order {order:?}")))?;
            let powered: Vec<f64> = absolute.iter().map(|value| value.powf(p)).collect();
            let (sums, out_shape) =
                reduce_axes(&powered, &shape, &axes, keepdims, 0.0, |a, b| a + b);
            (
                sums.iter().map(|value| value.powf(1.0 / p)).collect(),
                out_shape,
            )
        }
    };
    Ok(build(&result, &out_shape, array.dtype()))
}

fn matrix_norm_1(
    values: &[f64],
    shape: &[usize],
    row_axis: usize,
    column_axis: usize,
    keepdims: bool,
) -> (Vec<f64>, Vec<usize>) {
    matrix_extreme_sum(values, shape, row_axis, column_axis, keepdims, false)
}

fn matrix_norm_inf(
    values: &[f64],
    shape: &[usize],
    row_axis: usize,
    column_axis: usize,
    keepdims: bool,
) -> (Vec<f64>, Vec<usize>) {
    matrix_extreme_sum(values, shape, row_axis, column_axis, keepdims, true)
}

/// Max column sum (`ord=1`) or max row sum (`ord=inf`) over the matrix axes,
/// keeping every other axis.
fn matrix_extreme_sum(
    values: &[f64],
    shape: &[usize],
    row_axis: usize,
    column_axis: usize,
    keepdims: bool,
    rows: bool,
) -> (Vec<f64>, Vec<usize>) {
    let strides = row_major_strides(shape);
    let kept: Vec<usize> = (0..shape.len())
        .filter(|dim| *dim != row_axis && *dim != column_axis)
        .collect();
    let kept_shape: Vec<usize> = kept.iter().map(|&dim| shape[dim]).collect();
    let kept_strides = row_major_strides(&kept_shape);
    let out_size: usize = kept_shape.iter().product();
    let (outer_axis, inner_axis, outer_count, inner_count) = if rows {
        (row_axis, column_axis, shape[row_axis], shape[column_axis])
    } else {
        (column_axis, row_axis, shape[column_axis], shape[row_axis])
    };
    let mut coordinates = vec![0usize; shape.len()];
    let mut maxima = vec![f64::NEG_INFINITY; out_size];
    for (out_flat, slot) in maxima.iter_mut().enumerate() {
        let mut remainder = out_flat;
        for (position, &dim) in kept.iter().enumerate() {
            coordinates[dim] = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
        }
        let mut best = f64::NEG_INFINITY;
        for outer in 0..outer_count {
            coordinates[outer_axis] = outer;
            let mut sum = 0.0;
            for inner in 0..inner_count {
                coordinates[inner_axis] = inner;
                let mut flat = 0usize;
                for dim in 0..shape.len() {
                    flat += coordinates[dim] * strides[dim];
                }
                sum += values[flat].abs();
            }
            if sum > best {
                best = sum;
            }
        }
        *slot = best;
    }
    let result_shape = if keepdims {
        shape
            .iter()
            .enumerate()
            .map(|(dim, &size)| {
                if dim == row_axis || dim == column_axis {
                    1
                } else {
                    size
                }
            })
            .collect()
    } else {
        kept_shape
    };
    (maxima, result_shape)
}

/// `jnp.linalg.det`.
pub fn det(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    scipy_linalg::det(a)
}

/// `jnp.linalg.inv`.
pub fn inv(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    scipy_linalg::inv(a)
}

/// `jnp.linalg.solve`.
pub fn solve(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    scipy_linalg::solve(a, b, false)
}

/// `jnp.linalg.matrix_power`.
pub fn matrix_power(a: &CoreIrValue, n: i64) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape().to_vec();
    validate_square_matrix_shape(&shape, "matrix_power")?;
    if n == 0 {
        let dimension = shape[shape.len() - 1];
        let batch: usize = shape[..shape.len() - 2].iter().product();
        let mut identity = Vec::with_capacity(batch * dimension * dimension);
        for _ in 0..batch {
            for row in 0..dimension {
                for column in 0..dimension {
                    identity.push(f64::from(u8::from(row == column)));
                }
            }
        }
        return Ok(build(&identity, &shape, array.dtype()));
    }
    let mut exponent = n.unsigned_abs();
    let mut base = if n < 0 {
        inv(a)?
    } else {
        Arc::clone(a) as CoreIrValue
    };
    let mut result: Option<CoreIrValue> = None;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = Some(match result {
                Some(accumulator) => matmul(&accumulator, &base)?,
                None => Arc::clone(&base) as CoreIrValue,
            });
        }
        exponent >>= 1;
        if exponent > 0 {
            base = matmul(&base, &base)?;
        }
    }
    Ok(result.expect("positive exponent produces a result"))
}

fn matmul(lhs: &CoreIrValue, rhs: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let left = host(lhs)?;
    let right = host(rhs)?;
    let left_shape = left.shape().to_vec();
    let right_shape = right.shape().to_vec();
    let m = left_shape[left_shape.len() - 2];
    let k = left_shape[left_shape.len() - 1];
    let n = right_shape[right_shape.len() - 1];
    let batch: usize = left_shape[..left_shape.len() - 2].iter().product();
    let left_values = float_values(left);
    let right_values = float_values(right);
    let mut product = Vec::with_capacity(batch * m * n);
    for block in 0..batch {
        let lhs_mat = faer::Mat::<f64>::from_fn(m, k, |row, inner| {
            left_values[block * m * k + row * k + inner]
        });
        let rhs_mat = faer::Mat::<f64>::from_fn(k, n, |inner, column| {
            right_values[block * k * n + inner * n + column]
        });
        let out_mat = &lhs_mat * &rhs_mat;
        for row in 0..m {
            for column in 0..n {
                product.push(out_mat[(row, column)]);
            }
        }
    }
    let mut out_shape = left_shape[..left_shape.len() - 2].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    Ok(build(&product, &out_shape, left.dtype()))
}

/// `jnp.linalg.cholesky`: Cholesky decomposition delegating to `jax.scipy.linalg.cholesky`.
pub fn cholesky(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    scipy_linalg::cholesky(a, true)
}

/// `jnp.linalg.qr`: QR factorization delegating to `jax.scipy.linalg.qr`.
pub fn qr(a: &CoreIrValue, mode: &str) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> {
    let scipy_mode = match mode {
        "reduced" => "economic",
        "r" => "r",
        "complete" => "full",
        other => other,
    };
    scipy_linalg::qr(a, scipy_mode, false)
}

/// `jnp.linalg.svd`: Singular Value Decomposition delegating to `jax.scipy.linalg.svd`.
pub fn svd(
    a: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    scipy_linalg::svd(a, full_matrices, compute_uv)
}

/// `jnp.linalg.eigh`: Eigenvalues and eigenvectors of a symmetric/Hermitian matrix.
pub fn eigh(a: &CoreIrValue) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    scipy_linalg::eigh(a, None, true, false)
}

/// `jnp.linalg.eigvalsh`: Eigenvalues of a symmetric/Hermitian matrix.
pub fn eigvalsh(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (w, _) = scipy_linalg::eigh(a, None, true, true)?;
    Ok(w)
}

/// `jnp.linalg.slogdet`: sign and natural logarithm of the determinant.
pub fn slogdet(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let d = det(a)?;
    let arr = host(&d)?;
    let vals = float_values(arr);
    let signs: Vec<f64> = vals
        .iter()
        .map(|&v| {
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        })
        .collect();
    let logabs: Vec<f64> = vals.iter().map(|&v| v.abs().ln()).collect();
    Ok((
        build(&signs, arr.shape(), arr.dtype()),
        build(&logabs, arr.shape(), arr.dtype()),
    ))
}

/// `jnp.linalg.trace`: sum along diagonals of a 2-D array.
pub fn trace(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::trace(a)
}

/// `jnp.linalg.diagonal`: return specified diagonals of a 2-D array.
pub fn diagonal(a: &CoreIrValue, offset: isize) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::diag(a, offset)
}

/// `jnp.linalg.matrix_transpose`: transpose the last two axes.
pub fn matrix_transpose(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::matrix_transpose(a)
}

/// `jnp.linalg.cross`: cross product of two 3-D vectors.
pub fn cross(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::cross(a, b)
}

/// `jnp.linalg.outer`: outer product of two 1-D vectors.
pub fn outer(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::tensor_contractions::outer(a, b)
}

/// `jnp.linalg.vecdot`: vector dot product along the last axis.
pub fn vecdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::tensor_contractions::inner(a, b)
}

/// `jnp.linalg.matmul_`: matrix product of two 2-D arrays.
pub fn matmul_(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    super::tensor_contractions::matmul(a, b)
}
