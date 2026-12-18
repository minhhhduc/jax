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
    let axes: Vec<usize> = match axis {
        None => (0..rank).collect(),
        Some(axes) => axes
            .iter()
            .map(|&axis| {
                if axis < 0 {
                    (rank as isize + axis) as usize
                } else {
                    axis as usize
                }
            })
            .collect(),
    };
    if axes.iter().any(|&axis| axis >= rank) {
        return Err(value_error("axis is out of bounds"));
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
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error("matrix_power requires square matrices"));
    }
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
        for row in 0..m {
            for column in 0..n {
                let mut sum = 0.0;
                for inner in 0..k {
                    sum += left_values[block * m * k + row * k + inner]
                        * right_values[block * k * n + inner * n + column];
                }
                product.push(sum);
            }
        }
    }
    let mut out_shape = left_shape[..left_shape.len() - 2].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    Ok(build(&product, &out_shape, left.dtype()))
}
