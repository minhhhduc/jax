//! Port of the host-computable parts of `jax/_src/numpy/linalg.py`.
//!
//! Matrix decompositions that need LAPACK-class kernels (`eig`, `svd`, `pinv`)
//! are not part of this module; the provided norms and solvers reuse the
//! translated `jax.scipy.linalg` host routines.

use std::sync::Arc;

use faer::linalg::solvers::DenseSolveCore;
use num_complex::{Complex32, Complex64};

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, DType};
use crate::_src::host_array::{
    HostArray, HostStorage, Num, num_to_f64, nums_to_storage, row_major_strides, storage_to_nums,
};
use crate::_src::linalg_adapter;
use crate::scipy::linalg as scipy_linalg;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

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

fn real_norm_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float64 | DType::Complex128 => {
            dtypes::canonicalize_dtype(&dtype_config(), DType::Float64)
        }
        _ => DType::Float32,
    }
}

fn complex_values(array: &HostArray) -> Vec<Complex64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(|v| match v {
            Num::C(re, im) => Complex64::new(re, im),
            other => Complex64::new(num_to_f64(other), 0.0),
        })
        .collect()
}

fn build_complex(values: &[Complex64], shape: &[usize], dtype: DType) -> CoreIrValue {
    let storage = if dtype == DType::Complex128 {
        HostStorage::C128(values.to_vec())
    } else {
        HostStorage::C64(
            values
                .iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect(),
        )
    };
    Arc::new(HostArray::from_storage(shape.to_vec(), storage).expect("complex shape matches"))
        as CoreIrValue
}

fn symmetrize_last2(array: &HostArray) -> Result<CoreIrValue, CoreIrError> {
    let shape = array.shape().to_vec();
    let n = shape[shape.len() - 1];
    let batch: usize = shape[..shape.len() - 2].iter().product();
    let data = float_values(array);
    let mut out = vec![0.0_f64; data.len()];
    for b in 0..batch {
        let base = b * n * n;
        for r in 0..n {
            for c in 0..n {
                out[base + r * n + c] = 0.5 * (data[base + r * n + c] + data[base + c * n + r]);
            }
        }
    }
    Ok(build(&out, &shape, array.dtype()))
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
pub fn norm(
    x: &CoreIrValue,
    ord: Option<&str>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?;
    let shape = array.shape().to_vec();
    let rank = shape.len();
    let out_dtype = real_norm_dtype(array.dtype());
    let is_complex = is_complex_dtype(array.dtype());
    let values = float_values(array);
    let abs_values: Vec<f64> = if is_complex {
        complex_values(array).iter().map(|c| c.norm()).collect()
    } else {
        values.iter().map(|v| v.abs()).collect()
    };
    let axis_was_omitted = axis.is_none();
    let axes = canonicalize_linalg_axes(axis, rank)?;
    if axis_was_omitted && ord.is_none() {
        let squares: Vec<f64> = abs_values.iter().map(|value| value * value).collect();
        let (sums, out_shape) = reduce_axes(&squares, &shape, &axes, keepdims, 0.0, |a, b| a + b);
        return Ok(build(
            &sums.iter().map(|value| value.sqrt()).collect::<Vec<_>>(),
            &out_shape,
            out_dtype,
        ));
    }
    let is_matrix = axes.len() == 2;
    if is_matrix {
        match ord {
            None | Some("fro") | Some("f") => {
                let squares: Vec<f64> = abs_values.iter().map(|value| value * value).collect();
                let (sums, out_shape) =
                    reduce_axes(&squares, &shape, &axes, keepdims, 0.0, |a, b| a + b);
                return Ok(build(
                    &sums.iter().map(|value| value.sqrt()).collect::<Vec<_>>(),
                    &out_shape,
                    out_dtype,
                ));
            }
            Some("1") => {
                let (vals, out_shape) =
                    matrix_extreme_sum(&abs_values, &shape, axes[0], axes[1], keepdims, false, true);
                return Ok(build(&vals, &out_shape, out_dtype));
            }
            Some("-1") => {
                let (vals, out_shape) =
                    matrix_extreme_sum(&abs_values, &shape, axes[0], axes[1], keepdims, false, false);
                return Ok(build(&vals, &out_shape, out_dtype));
            }
            Some("inf") => {
                let (vals, out_shape) =
                    matrix_extreme_sum(&abs_values, &shape, axes[0], axes[1], keepdims, true, true);
                return Ok(build(&vals, &out_shape, out_dtype));
            }
            Some("-inf") => {
                let (vals, out_shape) =
                    matrix_extreme_sum(&abs_values, &shape, axes[0], axes[1], keepdims, true, false);
                return Ok(build(&vals, &out_shape, out_dtype));
            }
            Some(mode @ ("2" | "-2" | "nuc")) => {
                let (vals, out_shape) =
                    matrix_svd_norm(array, &shape, axes[0], axes[1], keepdims, mode);
                return Ok(build(&vals, &out_shape, out_dtype));
            }
            Some(other) => {
                return Err(value_error(format!(
                    "Invalid order '{other}' for matrix norm."
                )));
            }
        }
    }
    let (result, out_shape) = match ord {
        None | Some("2") => {
            let squares: Vec<f64> = abs_values.iter().map(|value| value * value).collect();
            let (sums, out_shape) =
                reduce_axes(&squares, &shape, &axes, keepdims, 0.0, |a, b| a + b);
            (sums.iter().map(|value| value.sqrt()).collect(), out_shape)
        }
        Some("1") => reduce_axes(&abs_values, &shape, &axes, keepdims, 0.0, |a, b| a + b),
        Some("inf") => reduce_axes(
            &abs_values,
            &shape,
            &axes,
            keepdims,
            f64::NEG_INFINITY,
            f64::max,
        ),
        Some("-inf") => reduce_axes(&abs_values, &shape, &axes, keepdims, f64::INFINITY, f64::min),
        Some("0") => {
            let nonzeros: Vec<f64> = abs_values
                .iter()
                .map(|&value| f64::from(u8::from(value != 0.0)))
                .collect();
            reduce_axes(&nonzeros, &shape, &axes, keepdims, 0.0, |a, b| a + b)
        }
        Some(order) => {
            let p: f64 = order
                .parse()
                .map_err(|_| value_error(format!("Invalid norm order {order:?}")))?;
            let powered: Vec<f64> = abs_values.iter().map(|value| value.powf(p)).collect();
            let (sums, out_shape) =
                reduce_axes(&powered, &shape, &axes, keepdims, 0.0, |a, b| a + b);
            (
                sums.iter().map(|value| value.powf(1.0 / p)).collect(),
                out_shape,
            )
        }
    };
    Ok(build(&result, &out_shape, out_dtype))
}

fn matrix_svd_norm(
    array: &HostArray,
    shape: &[usize],
    row_axis: usize,
    column_axis: usize,
    keepdims: bool,
    mode: &str,
) -> (Vec<f64>, Vec<usize>) {
    let strides = row_major_strides(shape);
    let kept: Vec<usize> = (0..shape.len())
        .filter(|dim| *dim != row_axis && *dim != column_axis)
        .collect();
    let kept_shape: Vec<usize> = kept.iter().map(|&dim| shape[dim]).collect();
    let kept_strides = row_major_strides(&kept_shape);
    let out_size: usize = kept_shape.iter().product();
    let m = shape[row_axis];
    let n = shape[column_axis];
    let is_complex = is_complex_dtype(array.dtype());
    let real_vals = if is_complex {
        Vec::new()
    } else {
        float_values(array)
    };
    let cplx_vals = if is_complex {
        complex_values(array)
    } else {
        Vec::new()
    };
    let mut coordinates = vec![0usize; shape.len()];
    let mut out = vec![0.0_f64; out_size];
    for (out_flat, slot) in out.iter_mut().enumerate() {
        let mut remainder = out_flat;
        for (position, &dim) in kept.iter().enumerate() {
            coordinates[dim] = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
        }
        let s: Vec<f64> = if is_complex {
            let mat = faer::Mat::<Complex64>::from_fn(m, n, |r, c| {
                let mut coords = coordinates.clone();
                coords[row_axis] = r;
                coords[column_axis] = c;
                let flat: usize = coords.iter().zip(strides.iter()).map(|(a, b)| a * b).sum();
                cplx_vals[flat]
            });
            let svd = mat.thin_svd().expect("faer thin_svd converges");
            let s_diag = svd.S().column_vector();
            (0..s_diag.nrows()).map(|i| s_diag[i].re).collect()
        } else {
            let mat = faer::Mat::<f64>::from_fn(m, n, |r, c| {
                let mut coords = coordinates.clone();
                coords[row_axis] = r;
                coords[column_axis] = c;
                let flat: usize = coords.iter().zip(strides.iter()).map(|(a, b)| a * b).sum();
                real_vals[flat]
            });
            let svd = mat.thin_svd().expect("faer thin_svd converges");
            let s_diag = svd.S().column_vector();
            (0..s_diag.nrows()).map(|i| s_diag[i]).collect()
        };
        *slot = match mode {
            "2" => s.into_iter().fold(0.0_f64, f64::max),
            "-2" => s.into_iter().fold(f64::INFINITY, f64::min),
            "nuc" => s.into_iter().sum(),
            _ => unreachable!(),
        };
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
    (out, result_shape)
}

/// Max/min column sum (`ord=1/-1`) or row sum (`ord=inf/-inf`) over the matrix axes.
fn matrix_extreme_sum(
    values: &[f64],
    shape: &[usize],
    row_axis: usize,
    column_axis: usize,
    keepdims: bool,
    rows: bool,
    take_max: bool,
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
    let mut results = vec![0.0_f64; out_size];
    for (out_flat, slot) in results.iter_mut().enumerate() {
        let mut remainder = out_flat;
        for (position, &dim) in kept.iter().enumerate() {
            coordinates[dim] = remainder.checked_div(kept_strides[position]).unwrap_or(0);
            remainder %= kept_strides[position].max(1);
        }
        let mut best = if take_max {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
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
            if if take_max { sum > best } else { sum < best } {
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
    (results, result_shape)
}

/// `jnp.linalg.det`.
pub fn det(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    scipy_linalg::det(a)
}

/// `jnp.linalg.inv`.
pub fn inv(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to inv must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    if is_complex_dtype(array.dtype()) {
        let n = shape[shape.len() - 1];
        let batch: usize = shape[..shape.len() - 2].iter().product();
        let data = complex_values(array);
        let mut out = Vec::with_capacity(data.len());
        for b in 0..batch {
            let mat = faer::Mat::<Complex64>::from_fn(n, n, |r, c| data[b * n * n + r * n + c]);
            let inv_m = mat.partial_piv_lu().inverse();
            for r in 0..n {
                for c in 0..n {
                    out.push(inv_m[(r, c)]);
                }
            }
        }
        return Ok(build_complex(&out, shape, array.dtype()));
    }
    scipy_linalg::inv(a)
}

/// `jnp.linalg.solve`.
pub fn solve(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_arr = host(a)?;
    let b_arr = host(b)?;
    let a_shape = a_arr.shape();
    let b_shape = b_arr.shape();
    if a_shape.len() < 2 {
        return Err(value_error(format!(
            "left hand array must be at least two dimensional; got a.shape={}",
            py_shape(a_shape)
        )));
    }
    if a_shape.len() >= 3
        && b_shape.len() == a_shape.len() - 1
        && b_shape[..b_shape.len() - 1] == a_shape[..a_shape.len() - 2]
        && b_shape[b_shape.len() - 1] == a_shape[a_shape.len() - 1]
    {
        return Err(value_error(format!(
            "Invalid shapes for solve: {}, {}. Prior to JAX v0.5.0, this would have been treated as a batched 1-dimensional solve. To recover this behavior, use solve(a, b[..., None]).squeeze(-1).",
            py_shape(a_shape),
            py_shape(b_shape)
        )));
    }
    if a_shape.len() >= 3 && b_shape.len() == 1 {
        let n = a_shape[a_shape.len() - 1];
        if a_shape[a_shape.len() - 2] != n || b_shape[0] != n {
            return Err(value_error(format!(
                "solve shapes are incompatible: {} and {}",
                py_shape(a_shape),
                py_shape(b_shape)
            )));
        }
        let batch_shape = &a_shape[..a_shape.len() - 2];
        let batch: usize = batch_shape.iter().product();
        let a_data = float_values(a_arr);
        let b_data = float_values(b_arr);
        let mut out = Vec::with_capacity(batch * n);
        for blk in 0..batch {
            let block = &a_data[blk * n * n..(blk + 1) * n * n];
            out.extend_from_slice(&linalg_adapter::solve_lu(block, n, &b_data, 1));
        }
        let mut out_shape = batch_shape.to_vec();
        out_shape.push(n);
        let out_dt = if matches!(a_arr.dtype(), DType::Float64 | DType::Complex128)
            || matches!(b_arr.dtype(), DType::Float64 | DType::Complex128)
        {
            DType::Float64
        } else {
            DType::Float32
        };
        return Ok(build(&out, &out_shape, out_dt));
    }
    scipy_linalg::solve(a, b, false)
}

/// `jnp.linalg.matrix_power`.
pub fn matrix_power(a: &CoreIrValue, n: i64) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape().to_vec();
    if shape.len() < 2 {
        return Err(type_error(format!(
            "{}-dimensional array given. Array must be at least two-dimensional",
            shape.len()
        )));
    }
    if shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(type_error("Last 2 dimensions of the array must be square"));
    }
    if n == 0 {
        let dimension = shape[shape.len() - 1];
        let batch: usize = shape[..shape.len() - 2].iter().product();
        if is_complex_dtype(array.dtype()) {
            let mut identity = Vec::with_capacity(batch * dimension * dimension);
            for _ in 0..batch {
                for row in 0..dimension {
                    for column in 0..dimension {
                        identity.push(Complex64::new(f64::from(u8::from(row == column)), 0.0));
                    }
                }
            }
            return Ok(build_complex(&identity, &shape, array.dtype()));
        }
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
    let mut out_shape = left_shape[..left_shape.len() - 2].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    if is_complex_dtype(left.dtype()) || is_complex_dtype(right.dtype()) {
        let left_values = complex_values(left);
        let right_values = complex_values(right);
        let mut product = Vec::with_capacity(batch * m * n);
        for block in 0..batch {
            let lhs_mat = faer::Mat::<Complex64>::from_fn(m, k, |row, inner| {
                left_values[block * m * k + row * k + inner]
            });
            let rhs_mat = faer::Mat::<Complex64>::from_fn(k, n, |inner, column| {
                right_values[block * k * n + inner * n + column]
            });
            let out_mat = &lhs_mat * &rhs_mat;
            for row in 0..m {
                for column in 0..n {
                    product.push(out_mat[(row, column)]);
                }
            }
        }
        let dt = if left.dtype() == DType::Complex128 || right.dtype() == DType::Complex128 {
            DType::Complex128
        } else {
            DType::Complex64
        };
        return Ok(build_complex(&product, &out_shape, dt));
    }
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
    Ok(build(&product, &out_shape, left.dtype()))
}

/// `jnp.linalg.cholesky`: Cholesky decomposition delegating to `jax.scipy.linalg.cholesky`.
pub fn cholesky(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.cholesky must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    let sym = symmetrize_last2(array)?;
    scipy_linalg::cholesky(&sym, true)
}

/// `jnp.linalg.qr`: QR factorization.
pub fn qr(a: &CoreIrValue, mode: &str) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> {
    match mode {
        "reduced" | "full" => scipy_linalg::qr(a, "economic", false),
        "r" => scipy_linalg::qr(a, "r", false),
        "complete" => scipy_linalg::qr(a, "full", false),
        "raw" => {
            let array = host(a)?;
            let shape = array.shape();
            if shape.len() != 2 {
                return Err(value_error("qr supports 2-dimensional inputs"));
            }
            let (m, n) = (shape[0], shape[1]);
            let k = m.min(n);
            // Store Householder vectors and R in column-major layout (`[n, m]` row-major).
            let mut data = float_values(array);
            let mut tau = vec![0.0_f64; k];
            for j in 0..k {
                let mut norm_sq = 0.0_f64;
                for i in j + 1..m {
                    norm_sq += data[i * n + j] * data[i * n + j];
                }
                let alpha = data[j * n + j];
                if norm_sq == 0.0 {
                    tau[j] = 0.0;
                } else {
                    let norm_x = (alpha * alpha + norm_sq).sqrt();
                    let beta = if alpha <= 0.0 { norm_x } else { -norm_x };
                    tau[j] = (beta - alpha) / beta;
                    let scale = 1.0 / (alpha - beta);
                    data[j * n + j] = beta;
                    for i in j + 1..m {
                        data[i * n + j] *= scale;
                    }
                    for col in j + 1..n {
                        let mut dot = data[j * n + col];
                        for i in j + 1..m {
                            dot += data[i * n + j] * data[i * n + col];
                        }
                        let factor = tau[j] * dot;
                        data[j * n + col] -= factor;
                        for i in j + 1..m {
                            data[i * n + col] -= factor * data[i * n + j];
                        }
                    }
                }
            }
            let mut h_t = Vec::with_capacity(n * m);
            for col in 0..n {
                for row in 0..m {
                    h_t.push(data[row * n + col]);
                }
            }
            Ok((
                Some(build(&h_t, &[n, m], array.dtype())),
                build(&tau, &[k], array.dtype()),
            ))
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
    scipy_linalg::svd(a, full_matrices, compute_uv)
}

/// `jnp.linalg.eigh`: Eigenvalues and eigenvectors of a symmetric/Hermitian matrix.
pub fn eigh(a: &CoreIrValue) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.eigh must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    let sym = symmetrize_last2(array)?;
    scipy_linalg::eigh(&sym, None, true, false)
}

/// `jnp.linalg.eigvalsh`: Eigenvalues of a symmetric/Hermitian matrix.
pub fn eigvalsh(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.eigh must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    let sym = symmetrize_last2(array)?;
    let (w, _) = scipy_linalg::eigh(&sym, None, true, true)?;
    Ok(w)
}

/// `jnp.linalg.slogdet`: sign and natural logarithm of the determinant (row-scaled to avoid overflow).
pub fn slogdet(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to slogdet must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let batch: usize = batch_shape.iter().product();
    let real_dt = real_norm_dtype(array.dtype());
    if is_complex_dtype(array.dtype()) {
        let data = complex_values(array);
        let mut signs = Vec::with_capacity(batch);
        let mut logabs = Vec::with_capacity(batch);
        for b in 0..batch {
            let base = b * n * n;
            let mut row_scales = vec![0.0_f64; n];
            let mut log_scale = 0.0_f64;
            let mut zero_row = false;
            for r in 0..n {
                let s = (0..n)
                    .map(|c| data[base + r * n + c].norm())
                    .fold(0.0_f64, f64::max);
                if s == 0.0 {
                    zero_row = true;
                    break;
                }
                row_scales[r] = s;
                log_scale += s.ln();
            }
            if zero_row {
                signs.push(Complex64::new(0.0, 0.0));
                logabs.push(f64::NEG_INFINITY);
            } else {
                let mat =
                    faer::Mat::<Complex64>::from_fn(n, n, |r, c| data[base + r * n + c] / row_scales[r]);
                let d = mat.determinant();
                let mag = d.norm();
                if mag == 0.0 {
                    signs.push(Complex64::new(0.0, 0.0));
                    logabs.push(f64::NEG_INFINITY);
                } else {
                    signs.push(d / mag);
                    logabs.push(log_scale + mag.ln());
                }
            }
        }
        return Ok((
            build_complex(&signs, batch_shape, array.dtype()),
            build(&logabs, batch_shape, real_dt),
        ));
    }
    let data = float_values(array);
    let mut signs = Vec::with_capacity(batch);
    let mut logabs = Vec::with_capacity(batch);
    for b in 0..batch {
        let base = b * n * n;
        let mut row_scales = vec![0.0_f64; n];
        let mut log_scale = 0.0_f64;
        let mut zero_row = false;
        for r in 0..n {
            let s = (0..n)
                .map(|c| data[base + r * n + c].abs())
                .fold(0.0_f64, f64::max);
            if s == 0.0 {
                zero_row = true;
                break;
            }
            row_scales[r] = s;
            log_scale += s.ln();
        }
        if zero_row {
            signs.push(0.0);
            logabs.push(f64::NEG_INFINITY);
        } else {
            let mat = faer::Mat::<f64>::from_fn(n, n, |r, c| data[base + r * n + c] / row_scales[r]);
            let d = mat.determinant();
            if d == 0.0 {
                signs.push(0.0);
                logabs.push(f64::NEG_INFINITY);
            } else {
                signs.push(if d > 0.0 { 1.0 } else { -1.0 });
                logabs.push(log_scale + d.abs().ln());
            }
        }
    }
    Ok((
        build(&signs, batch_shape, real_dt),
        build(&logabs, batch_shape, real_dt),
    ))
}

/// `jnp.linalg.trace`: sum along diagonals of the last two axes.
pub fn trace(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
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
    let array = host(a)?;
    let shape = array.shape();
    let rank = shape.len();
    if rank < 2 {
        return Err(value_error(format!(
            "diagonal requires at least 2 dimensions; got ndim={rank}"
        )));
    }
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    let (r0, c0, len) = if offset >= 0 {
        let off = offset as usize;
        (0usize, off, rows.min(cols.saturating_sub(off)))
    } else {
        let off = offset.unsigned_abs();
        (off, 0usize, cols.min(rows.saturating_sub(off)))
    };
    let batch_shape = &shape[..rank - 2];
    let batch: usize = batch_shape.iter().product();
    let nums = storage_to_nums(array.storage());
    let mut out = Vec::with_capacity(batch * len);
    let mat_size = rows * cols;
    for b in 0..batch {
        let base = b * mat_size;
        for i in 0..len {
            out.push(nums[base + (r0 + i) * cols + (c0 + i)]);
        }
    }
    let mut out_shape = batch_shape.to_vec();
    out_shape.push(len);
    Ok(Arc::new(
        HostArray::from_storage(out_shape, nums_to_storage(&out, array.dtype()))
            .expect("diagonal shape matches"),
    ) as CoreIrValue)
}

/// `jnp.linalg.matrix_transpose`: transpose the last two axes.
pub fn matrix_transpose(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = host(a)?.shape().len();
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
    let r1 = host(a)?.shape().len();
    let r2 = host(b)?.shape().len();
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
