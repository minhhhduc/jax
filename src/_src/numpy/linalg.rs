//! Port of the host-computable parts of `jax/_src/numpy/linalg.py`.
//!
//! Matrix decompositions that need LAPACK-class kernels (`eig`, `svd`, `pinv`)
//! are not part of this module; the provided norms and solvers reuse the
//! translated `jax.scipy.linalg` host routines.

use std::sync::Arc;

use faer::linalg::solvers::{DenseSolveCore, Solve};
use num_complex::{Complex32, Complex64};

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    HostArray, HostStorage, Num, num_to_f64, nums_to_storage, row_major_strides, storage_to_nums,
};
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

fn inexact_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => dtype,
        DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    }
}

fn promote_inexact(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let target = inexact_dtype(array.dtype());
    if array.dtype() == target {
        return Ok(Arc::clone(a));
    }
    let cast = array
        .cast(target)
        .map_err(|e| value_error(e.to_string()))?;
    Ok(Arc::new(cast) as CoreIrValue)
}

fn common_inexact_dtype(lhs: DType, rhs: DType) -> DType {
    let a = inexact_dtype(lhs);
    let b = inexact_dtype(rhs);
    match (a, b) {
        (DType::Complex128, _)
        | (_, DType::Complex128)
        | (DType::Complex64, DType::Float64)
        | (DType::Float64, DType::Complex64) => DType::Complex128,
        (DType::Complex64, _) | (_, DType::Complex64) => DType::Complex64,
        (DType::Float64, _) | (_, DType::Float64) => DType::Float64,
        _ => DType::Float32,
    }
}

fn promote_pair_inexact(
    a: &CoreIrValue,
    b: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let ha = host(a)?;
    let hb = host(b)?;
    let target = common_inexact_dtype(ha.dtype(), hb.dtype());
    let pa = if ha.dtype() == target {
        Arc::clone(a)
    } else {
        Arc::new(ha.cast(target).map_err(|e| value_error(e.to_string()))?) as CoreIrValue
    };
    let pb = if hb.dtype() == target {
        Arc::clone(b)
    } else {
        Arc::new(hb.cast(target).map_err(|e| value_error(e.to_string()))?) as CoreIrValue
    };
    Ok((pa, pb))
}

fn real_norm_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64 => DType::Float64,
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
    let (result, out_shape) = vector_norm_from_abs(&abs_values, &shape, &axes, ord, keepdims)?;
    Ok(build(&result, &out_shape, out_dtype))
}

fn vector_norm_from_abs(
    abs_values: &[f64],
    shape: &[usize],
    axes: &[usize],
    ord: Option<&str>,
    keepdims: bool,
) -> Result<(Vec<f64>, Vec<usize>), CoreIrError> {
    let result = match ord {
        None | Some("2") => {
            let squares: Vec<f64> = abs_values.iter().map(|value| value * value).collect();
            let (sums, out_shape) =
                reduce_axes(&squares, shape, axes, keepdims, 0.0, |a, b| a + b);
            (sums.iter().map(|value| value.sqrt()).collect(), out_shape)
        }
        Some("1") => reduce_axes(abs_values, shape, axes, keepdims, 0.0, |a, b| a + b),
        Some("inf") => reduce_axes(
            abs_values,
            shape,
            axes,
            keepdims,
            f64::NEG_INFINITY,
            f64::max,
        ),
        Some("-inf") => reduce_axes(abs_values, shape, axes, keepdims, f64::INFINITY, f64::min),
        Some("0") => {
            let nonzeros: Vec<f64> = abs_values
                .iter()
                .map(|&value| f64::from(u8::from(value != 0.0)))
                .collect();
            reduce_axes(&nonzeros, shape, axes, keepdims, 0.0, |a, b| a + b)
        }
        Some(order) => {
            let p: f64 = order
                .parse()
                .map_err(|_| value_error(format!("Invalid norm order {order:?}")))?;
            if p == 0.0 {
                let nonzeros: Vec<f64> = abs_values
                    .iter()
                    .map(|&value| f64::from(u8::from(value != 0.0)))
                    .collect();
                reduce_axes(&nonzeros, shape, axes, keepdims, 0.0, |a, b| a + b)
            } else if p.is_infinite() {
                if p.is_sign_positive() {
                    reduce_axes(
                        abs_values,
                        shape,
                        axes,
                        keepdims,
                        f64::NEG_INFINITY,
                        f64::max,
                    )
                } else {
                    reduce_axes(abs_values, shape, axes, keepdims, f64::INFINITY, f64::min)
                }
            } else {
                let powered: Vec<f64> = abs_values.iter().map(|value| value.powf(p)).collect();
                let (sums, out_shape) =
                    reduce_axes(&powered, shape, axes, keepdims, 0.0, |a, b| a + b);
                (
                    sums.iter().map(|value| value.powf(1.0 / p)).collect(),
                    out_shape,
                )
            }
        }
    };
    Ok(result)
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
    let promoted = promote_inexact(a)?;
    let array = host(&promoted)?;
    let shape = array.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error("Input must be square"));
    }
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let batch: usize = batch_shape.iter().product();
    let block_size = n * n;
    match array.storage() {
        HostStorage::F32(data) => {
            let mut out = Vec::with_capacity(batch);
            for b in 0..batch {
                if n == 0 {
                    out.push(1.0_f32);
                    continue;
                }
                let blk = &data[b * block_size..(b + 1) * block_size];
                let mat = faer::Mat::<f32>::from_fn(n, n, |r, c| blk[r * n + c]);
                let d = mat.determinant();
                if d.is_nan() && blk.iter().all(|v| v.is_finite()) {
                    out.push(0.0_f32);
                } else {
                    out.push(d);
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(batch_shape.to_vec(), HostStorage::F32(out))
                    .expect("det f32 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::F64(data) => {
            let mut out = Vec::with_capacity(batch);
            for b in 0..batch {
                if n == 0 {
                    out.push(1.0_f64);
                    continue;
                }
                let blk = &data[b * block_size..(b + 1) * block_size];
                let mat = faer::Mat::<f64>::from_fn(n, n, |r, c| blk[r * n + c]);
                let d = mat.determinant();
                if d.is_nan() && blk.iter().all(|v| v.is_finite()) {
                    out.push(0.0_f64);
                } else {
                    out.push(d);
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(batch_shape.to_vec(), HostStorage::F64(out))
                    .expect("det f64 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::C64(data) => {
            let mut out = Vec::with_capacity(batch);
            for b in 0..batch {
                if n == 0 {
                    out.push(Complex32::new(1.0, 0.0));
                    continue;
                }
                let blk = &data[b * block_size..(b + 1) * block_size];
                let mat = faer::Mat::<Complex32>::from_fn(n, n, |r, c| blk[r * n + c]);
                let d = mat.determinant();
                if (d.re.is_nan() || d.im.is_nan())
                    && blk.iter().all(|v| v.re.is_finite() && v.im.is_finite())
                {
                    out.push(Complex32::new(0.0, 0.0));
                } else {
                    out.push(d);
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(batch_shape.to_vec(), HostStorage::C64(out))
                    .expect("det c64 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::C128(data) => {
            let mut out = Vec::with_capacity(batch);
            for b in 0..batch {
                if n == 0 {
                    out.push(Complex64::new(1.0, 0.0));
                    continue;
                }
                let blk = &data[b * block_size..(b + 1) * block_size];
                let mat = faer::Mat::<Complex64>::from_fn(n, n, |r, c| blk[r * n + c]);
                let d = mat.determinant();
                if (d.re.is_nan() || d.im.is_nan())
                    && blk.iter().all(|v| v.re.is_finite() && v.im.is_finite())
                {
                    out.push(Complex64::new(0.0, 0.0));
                } else {
                    out.push(d);
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(batch_shape.to_vec(), HostStorage::C128(out))
                    .expect("det c128 shape matches"),
            ) as CoreIrValue)
        }
        _ => scipy_linalg::det(&promoted),
    }
}

/// `jnp.linalg.inv`.
pub fn inv(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let raw = host(a)?;
    let shape = raw.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to inv must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let array = host(&promoted)?;
    let n = shape[shape.len() - 1];
    let batch: usize = shape[..shape.len() - 2].iter().product();
    match array.storage() {
        HostStorage::C64(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let mat = faer::MatRef::from_column_major_slice(
                    &data[b * n * n..(b + 1) * n * n],
                    n,
                    n,
                )
                .transpose();
                let inv_m = mat.partial_piv_lu().inverse();
                for r in 0..n {
                    for c in 0..n {
                        out.push(inv_m[(r, c)]);
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::C64(out))
                    .expect("inv c64 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::C128(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let mat = faer::MatRef::from_column_major_slice(
                    &data[b * n * n..(b + 1) * n * n],
                    n,
                    n,
                )
                .transpose();
                let inv_m = mat.partial_piv_lu().inverse();
                for r in 0..n {
                    for c in 0..n {
                        out.push(inv_m[(r, c)]);
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::C128(out))
                    .expect("inv c128 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::F32(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let mat = faer::MatRef::from_column_major_slice(
                    &data[b * n * n..(b + 1) * n * n],
                    n,
                    n,
                )
                .transpose();
                let inv_m = mat.partial_piv_lu().inverse();
                for r in 0..n {
                    for c in 0..n {
                        out.push(inv_m[(r, c)]);
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::F32(out))
                    .expect("inv f32 shape matches"),
            ) as CoreIrValue)
        }
        _ => scipy_linalg::inv(&promoted),
    }
}

/// `jnp.linalg.solve`.
pub fn solve(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_raw = host(a)?;
    let b_raw = host(b)?;
    let a_shape = a_raw.shape().to_vec();
    let b_shape = b_raw.shape().to_vec();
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
    let batch: usize = batch_shape.iter().product();
    let (shared_rhs, nrhs, out_shape) = if b_shape.len() == 1 && b_shape[0] == n {
        let mut s = batch_shape.to_vec();
        s.push(n);
        (true, 1usize, s)
    } else if b_shape.len() == a_shape.len()
        && b_shape[..b_shape.len() - 2] == *batch_shape
        && b_shape[b_shape.len() - 2] == n
    {
        (false, b_shape[b_shape.len() - 1], b_shape.clone())
    } else {
        return Err(value_error(format!(
            "solve shapes are incompatible: {} and {}",
            py_shape(&a_shape),
            py_shape(&b_shape)
        )));
    };

    let (pa, pb) = promote_pair_inexact(a, b)?;
    let a_arr = host(&pa)?;
    let b_arr = host(&pb)?;

    macro_rules! solve_typed {
        ($ty:ty, $variant:ident, $adata:expr, $bdata:expr) => {{
            let mut out = Vec::with_capacity(batch * n * nrhs);
            for blk in 0..batch {
                let a_base = blk * n * n;
                let b_base = if shared_rhs { 0 } else { blk * n * nrhs };
                let ma = faer::Mat::<$ty>::from_fn(n, n, |r, c| $adata[a_base + r * n + c]);
                let mb = faer::Mat::<$ty>::from_fn(n, nrhs, |r, c| $bdata[b_base + r * nrhs + c]);
                let sol = ma.partial_piv_lu().solve(&mb);
                for r in 0..n {
                    for c in 0..nrhs {
                        out.push(sol[(r, c)]);
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(out_shape, HostStorage::$variant(out))
                    .expect("solve output shape matches"),
            ) as CoreIrValue)
        }};
    }

    match (a_arr.storage(), b_arr.storage()) {
        (HostStorage::F32(ad), HostStorage::F32(bd)) => solve_typed!(f32, F32, ad, bd),
        (HostStorage::F64(ad), HostStorage::F64(bd)) => solve_typed!(f64, F64, ad, bd),
        (HostStorage::C64(ad), HostStorage::C64(bd)) => solve_typed!(Complex32, C64, ad, bd),
        (HostStorage::C128(ad), HostStorage::C128(bd)) => solve_typed!(Complex64, C128, ad, bd),
        _ => scipy_linalg::solve(&pa, &pb, false),
    }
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

/// `jnp.linalg.cholesky`: Cholesky decomposition with inexact promotion and
/// Hermitian/symmetric averaging (`symmetrize_if_hermitian=True` default).
pub fn cholesky(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if crate::_src::api::is_traced_value(a) {
        return crate::_src::lax::linalg::cholesky_prim(a, true);
    }
    let raw = host(a)?;
    let shape = raw.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.cholesky must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let array = host(&promoted)?;
    let n = shape[shape.len() - 1];
    let batch: usize = shape[..shape.len() - 2].iter().product();
    match array.storage() {
        HostStorage::F32(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let base = b * n * n;
                let mat = faer::Mat::<f32>::from_fn(n, n, |r, c| {
                    0.5_f32 * (data[base + r * n + c] + data[base + c * n + r])
                });
                match mat.llt(faer::Side::Lower) {
                    Ok(chol) => {
                        let l = chol.L();
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c { l[(r, c)] } else { 0.0_f32 });
                            }
                        }
                    }
                    Err(_) => {
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c { f32::NAN } else { 0.0_f32 });
                            }
                        }
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::F32(out))
                    .expect("cholesky f32 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::F64(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let base = b * n * n;
                let mat = faer::Mat::<f64>::from_fn(n, n, |r, c| {
                    0.5_f64 * (data[base + r * n + c] + data[base + c * n + r])
                });
                match mat.llt(faer::Side::Lower) {
                    Ok(chol) => {
                        let l = chol.L();
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c { l[(r, c)] } else { 0.0_f64 });
                            }
                        }
                    }
                    Err(_) => {
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c { f64::NAN } else { 0.0_f64 });
                            }
                        }
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::F64(out))
                    .expect("cholesky f64 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::C64(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let base = b * n * n;
                let mat = faer::Mat::<Complex32>::from_fn(n, n, |r, c| {
                    (data[base + r * n + c] + data[base + c * n + r].conj()) * 0.5_f32
                });
                match mat.llt(faer::Side::Lower) {
                    Ok(chol) => {
                        let l = chol.L();
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c {
                                    l[(r, c)]
                                } else {
                                    Complex32::new(0.0, 0.0)
                                });
                            }
                        }
                    }
                    Err(_) => {
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c {
                                    Complex32::new(f32::NAN, f32::NAN)
                                } else {
                                    Complex32::new(0.0, 0.0)
                                });
                            }
                        }
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::C64(out))
                    .expect("cholesky c64 shape matches"),
            ) as CoreIrValue)
        }
        HostStorage::C128(data) => {
            let mut out = Vec::with_capacity(data.len());
            for b in 0..batch {
                let base = b * n * n;
                let mat = faer::Mat::<Complex64>::from_fn(n, n, |r, c| {
                    (data[base + r * n + c] + data[base + c * n + r].conj()) * 0.5_f64
                });
                match mat.llt(faer::Side::Lower) {
                    Ok(chol) => {
                        let l = chol.L();
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c {
                                    l[(r, c)]
                                } else {
                                    Complex64::new(0.0, 0.0)
                                });
                            }
                        }
                    }
                    Err(_) => {
                        for r in 0..n {
                            for c in 0..n {
                                out.push(if r >= c {
                                    Complex64::new(f64::NAN, f64::NAN)
                                } else {
                                    Complex64::new(0.0, 0.0)
                                });
                            }
                        }
                    }
                }
            }
            Ok(Arc::new(
                HostArray::from_storage(shape, HostStorage::C128(out))
                    .expect("cholesky c128 shape matches"),
            ) as CoreIrValue)
        }
        _ => {
            let sym = symmetrize_last2(array)?;
            scipy_linalg::cholesky(&sym, true)
        }
    }
}

/// `jnp.linalg.qr`: QR factorization.
pub fn qr(a: &CoreIrValue, mode: &str) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> {
    let a = &promote_inexact(a)?;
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
    let promoted = promote_inexact(a)?;
    scipy_linalg::svd(&promoted, full_matrices, compute_uv)
}

/// `jnp.linalg.eigh`: Eigenvalues and eigenvectors of a symmetric/Hermitian matrix.
pub fn eigh(a: &CoreIrValue) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let raw = host(a)?;
    let shape = raw.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.eigh must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let sym = symmetrize_last2(host(&promoted)?)?;
    scipy_linalg::eigh(&sym, None, true, false)
}

/// `jnp.linalg.eigvalsh`: Eigenvalues of a symmetric/Hermitian matrix.
pub fn eigvalsh(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let raw = host(a)?;
    let shape = raw.shape();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to linalg.eigh must have shape [..., n, n], got {}.",
            py_shape(shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let sym = symmetrize_last2(host(&promoted)?)?;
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

fn complex_result_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64 => DType::Complex128,
        _ => DType::Complex64,
    }
}

fn float_or_complex_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex128 => DType::Complex128,
        DType::Complex64 => DType::Complex64,
        DType::Float64 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    }
}

fn dtype_eps(dtype: DType) -> f64 {
    match dtype {
        DType::Float64 | DType::Complex128 => f64::EPSILON,
        _ => f32::EPSILON as f64,
    }
}

/// `jnp.linalg.eig`: eigenvalues and right eigenvectors of general square matrices via `faer`.
pub fn eig(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let raw = host(a)?;
    let shape = raw.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to eig must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let array = host(&promoted)?;
    let shape = array.shape();
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let batch: usize = batch_shape.iter().product();
    let out_dtype = complex_result_dtype(array.dtype());
    let mut w_shape = batch_shape.to_vec();
    w_shape.push(n);
    if n == 0 || batch == 0 {
        return Ok((
            build_complex(&[], &w_shape, out_dtype),
            build_complex(&[], shape, out_dtype),
        ));
    }
    let mut w_out = Vec::with_capacity(batch * n);
    let mut v_out = Vec::with_capacity(batch * n * n);
    if is_complex_dtype(array.dtype()) {
        let data = complex_values(array);
        for b in 0..batch {
            let base = b * n * n;
            let mat = faer::Mat::<Complex64>::from_fn(n, n, |r, c| data[base + r * n + c]);
            let decomp = mat
                .eigen()
                .map_err(|_| value_error("eig decomposition did not converge"))?;
            let s = decomp.S().column_vector();
            let u = decomp.U();
            for i in 0..n {
                w_out.push(s[i]);
            }
            for r in 0..n {
                for c in 0..n {
                    v_out.push(u[(r, c)]);
                }
            }
        }
    } else {
        let data = float_values(array);
        for b in 0..batch {
            let base = b * n * n;
            let mat = faer::Mat::<f64>::from_fn(n, n, |r, c| data[base + r * n + c]);
            let decomp = mat
                .eigen()
                .map_err(|_| value_error("eig decomposition did not converge"))?;
            let s = decomp.S().column_vector();
            let u = decomp.U();
            for i in 0..n {
                w_out.push(s[i]);
            }
            for r in 0..n {
                for c in 0..n {
                    v_out.push(u[(r, c)]);
                }
            }
        }
    }
    Ok((
        build_complex(&w_out, &w_shape, out_dtype),
        build_complex(&v_out, shape, out_dtype),
    ))
}

/// `jnp.linalg.eigvals`: eigenvalues of general square matrices via `faer`.
pub fn eigvals(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let raw = host(a)?;
    let shape = raw.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to eigvals must have shape [..., n, n], got {}.",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(a)?;
    let array = host(&promoted)?;
    let shape = array.shape();
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let batch: usize = batch_shape.iter().product();
    let out_dtype = complex_result_dtype(array.dtype());
    let mut w_shape = batch_shape.to_vec();
    w_shape.push(n);
    if n == 0 || batch == 0 {
        return Ok(build_complex(&[], &w_shape, out_dtype));
    }
    let mut w_out = Vec::with_capacity(batch * n);
    if is_complex_dtype(array.dtype()) {
        let data = complex_values(array);
        for b in 0..batch {
            let base = b * n * n;
            let mat = faer::Mat::<Complex64>::from_fn(n, n, |r, c| data[base + r * n + c]);
            let vals = mat
                .eigenvalues()
                .map_err(|_| value_error("eigvals did not converge"))?;
            w_out.extend(vals);
        }
    } else {
        let data = float_values(array);
        for b in 0..batch {
            let base = b * n * n;
            let mat = faer::Mat::<f64>::from_fn(n, n, |r, c| data[base + r * n + c]);
            let vals = mat
                .eigenvalues()
                .map_err(|_| value_error("eigvals did not converge"))?;
            w_out.extend(vals);
        }
    }
    Ok(build_complex(&w_out, &w_shape, out_dtype))
}

/// `jnp.linalg.pinv`: Moore-Penrose pseudoinverse via `faer` thin SVD.
pub fn pinv(a: &CoreIrValue, rcond: Option<f64>) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Argument to pinv must be at least 2-dimensional, got {}.",
            py_shape(shape)
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch_shape = &shape[..shape.len() - 2];
    let batch: usize = batch_shape.iter().product();
    let out_dtype = float_or_complex_dtype(array.dtype());
    let mut out_shape = batch_shape.to_vec();
    out_shape.push(n);
    out_shape.push(m);
    if batch == 0 || m == 0 || n == 0 {
        return if is_complex_dtype(out_dtype) {
            Ok(build_complex(&[], &out_shape, out_dtype))
        } else {
            Ok(build(&[], &out_shape, out_dtype))
        };
    }
    let rcond_val = rcond.unwrap_or(10.0 * m.max(n) as f64 * dtype_eps(out_dtype));
    if is_complex_dtype(out_dtype) {
        let data = complex_values(array);
        let mut out = Vec::with_capacity(batch * n * m);
        for b in 0..batch {
            let base = b * m * n;
            let mat = faer::Mat::<Complex64>::from_fn(m, n, |r, c| data[base + r * n + c]);
            let svd = mat
                .thin_svd()
                .map_err(|_| value_error("pinv SVD did not converge"))?;
            let u = svd.U();
            let v = svd.V();
            let s_col = svd.S().column_vector();
            let s_vals: Vec<f64> = (0..k).map(|i| s_col[i].re).collect();
            let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
            let cutoff = rcond_val * s_max;
            let s_inv: Vec<f64> = s_vals
                .iter()
                .map(|&sv| if sv > cutoff { 1.0 / sv } else { 0.0 })
                .collect();
            let v_scaled =
                faer::Mat::<Complex64>::from_fn(n, k, |r, c| v[(r, c)] * Complex64::new(s_inv[c], 0.0));
            let res = &v_scaled * u.adjoint();
            for r in 0..n {
                for c in 0..m {
                    out.push(res[(r, c)]);
                }
            }
        }
        Ok(build_complex(&out, &out_shape, out_dtype))
    } else {
        let data = float_values(array);
        let mut out = Vec::with_capacity(batch * n * m);
        for b in 0..batch {
            let base = b * m * n;
            let mat = faer::Mat::<f64>::from_fn(m, n, |r, c| data[base + r * n + c]);
            let svd = mat
                .thin_svd()
                .map_err(|_| value_error("pinv SVD did not converge"))?;
            let u = svd.U();
            let v = svd.V();
            let s_col = svd.S().column_vector();
            let s_vals: Vec<f64> = (0..k).map(|i| s_col[i]).collect();
            let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
            let cutoff = rcond_val * s_max;
            let s_inv: Vec<f64> = s_vals
                .iter()
                .map(|&sv| if sv > cutoff { 1.0 / sv } else { 0.0 })
                .collect();
            let v_scaled = faer::Mat::<f64>::from_fn(n, k, |r, c| v[(r, c)] * s_inv[c]);
            let res = &v_scaled * u.transpose();
            for r in 0..n {
                for c in 0..m {
                    out.push(res[(r, c)]);
                }
            }
        }
        Ok(build(&out, &out_shape, out_dtype))
    }
}

/// `jnp.linalg.lstsq`: linear least-squares solution via `faer` thin SVD.
/// Returns `(solution, residuals, rank, singular_values)`.
pub fn lstsq(
    a: &CoreIrValue,
    b: &CoreIrValue,
    rcond: Option<f64>,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let a_arr = host(a)?;
    let b_arr = host(b)?;
    let a_shape = a_arr.shape();
    let b_shape = b_arr.shape();
    if a_shape.len() != 2 {
        return Err(value_error(format!(
            "lstsq requires a 2-dimensional coefficient matrix, got a.shape={}",
            py_shape(a_shape)
        )));
    }
    if !matches!(b_shape.len(), 1 | 2) {
        return Err(value_error(format!(
            "lstsq requires a 1D or 2D right-hand side, got b.shape={}",
            py_shape(b_shape)
        )));
    }
    let (m, n) = (a_shape[0], a_shape[1]);
    if b_shape[0] != m {
        return Err(value_error(format!(
            "Incompatible dimensions for lstsq: a.shape={} and b.shape={}",
            py_shape(a_shape),
            py_shape(b_shape)
        )));
    }
    let b_is_1d = b_shape.len() == 1;
    let nrhs = if b_is_1d { 1 } else { b_shape[1] };
    let k = m.min(n);
    let is_complex = is_complex_dtype(a_arr.dtype()) || is_complex_dtype(b_arr.dtype());
    let is_wide = matches!(
        a_arr.dtype(),
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64
    ) || matches!(
        b_arr.dtype(),
        DType::Float64 | DType::Complex128 | DType::Int64 | DType::Uint64
    );
    let out_dtype = if is_complex {
        if is_wide {
            DType::Complex128
        } else {
            DType::Complex64
        }
    } else if is_wide {
        DType::Float64
    } else {
        DType::Float32
    };
    let real_dt = real_norm_dtype(out_dtype);
    let eps = dtype_eps(out_dtype);
    let rcond_eff = match rcond {
        None => m.max(n) as f64 * eps,
        Some(r) if r < 0.0 => eps,
        Some(r) => r,
    };
    let sol_shape = if b_is_1d { vec![n] } else { vec![n, nrhs] };

    if m == 0 || n == 0 || nrhs == 0 {
        let sol = if is_complex {
            build_complex(&vec![Complex64::new(0.0, 0.0); n * nrhs], &sol_shape, out_dtype)
        } else {
            build(&vec![0.0; n * nrhs], &sol_shape, out_dtype)
        };
        let res = build(&[], &[0], real_dt);
        let rank_arr = Arc::new(
            HostArray::from_storage(vec![], HostStorage::I32(vec![0])).expect("scalar rank"),
        ) as CoreIrValue;
        let s_arr = build(&[], &[k], real_dt);
        return Ok((sol, res, rank_arr, s_arr));
    }

    let (sol_val, residuals_vec, rank_val, s_vals) = if is_complex {
        let a_data = complex_values(a_arr);
        let b_data = complex_values(b_arr);
        let a_mat = faer::Mat::<Complex64>::from_fn(m, n, |r, c| a_data[r * n + c]);
        let b_mat = faer::Mat::<Complex64>::from_fn(m, nrhs, |r, c| b_data[r * nrhs + c]);
        let svd = a_mat
            .thin_svd()
            .map_err(|_| value_error("lstsq SVD did not converge"))?;
        let u = svd.U();
        let v = svd.V();
        let s_col = svd.S().column_vector();
        let s_vals: Vec<f64> = (0..k).map(|i| s_col[i].re).collect();
        let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
        let cutoff = rcond_eff * s_max;
        let rank = s_vals.iter().filter(|&&sv| sv > cutoff).count();
        let s_inv: Vec<f64> = s_vals
            .iter()
            .map(|&sv| if sv > cutoff { 1.0 / sv } else { 0.0 })
            .collect();
        let ut_b = u.adjoint() * &b_mat;
        let scaled = faer::Mat::<Complex64>::from_fn(k, nrhs, |r, c| {
            ut_b[(r, c)] * Complex64::new(s_inv[r], 0.0)
        });
        let x_mat = v * &scaled;
        let mut x_out = Vec::with_capacity(n * nrhs);
        for r in 0..n {
            for c in 0..nrhs {
                x_out.push(x_mat[(r, c)]);
            }
        }
        let residuals_vec = if m > n && rank == n {
            let diff = &b_mat - &a_mat * &x_mat;
            (0..nrhs)
                .map(|c| (0..m).map(|r| diff[(r, c)].norm_sqr()).sum::<f64>())
                .collect()
        } else {
            Vec::new()
        };
        (
            build_complex(&x_out, &sol_shape, out_dtype),
            residuals_vec,
            rank,
            s_vals,
        )
    } else {
        let a_data = float_values(a_arr);
        let b_data = float_values(b_arr);
        let a_mat = faer::Mat::<f64>::from_fn(m, n, |r, c| a_data[r * n + c]);
        let b_mat = faer::Mat::<f64>::from_fn(m, nrhs, |r, c| b_data[r * nrhs + c]);
        let svd = a_mat
            .thin_svd()
            .map_err(|_| value_error("lstsq SVD did not converge"))?;
        let u = svd.U();
        let v = svd.V();
        let s_col = svd.S().column_vector();
        let s_vals: Vec<f64> = (0..k).map(|i| s_col[i]).collect();
        let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
        let cutoff = rcond_eff * s_max;
        let rank = s_vals.iter().filter(|&&sv| sv > cutoff).count();
        let s_inv: Vec<f64> = s_vals
            .iter()
            .map(|&sv| if sv > cutoff { 1.0 / sv } else { 0.0 })
            .collect();
        let ut_b = u.transpose() * &b_mat;
        let scaled = faer::Mat::<f64>::from_fn(k, nrhs, |r, c| ut_b[(r, c)] * s_inv[r]);
        let x_mat = v * &scaled;
        let mut x_out = Vec::with_capacity(n * nrhs);
        for r in 0..n {
            for c in 0..nrhs {
                x_out.push(x_mat[(r, c)]);
            }
        }
        let residuals_vec = if m > n && rank == n {
            let diff = &b_mat - &a_mat * &x_mat;
            (0..nrhs)
                .map(|c| {
                    (0..m)
                        .map(|r| {
                            let d = diff[(r, c)];
                            d * d
                        })
                        .sum::<f64>()
                })
                .collect()
        } else {
            Vec::new()
        };
        (build(&x_out, &sol_shape, out_dtype), residuals_vec, rank, s_vals)
    };

    let res_shape = if residuals_vec.is_empty() {
        vec![0]
    } else {
        vec![nrhs]
    };
    let res_val = build(&residuals_vec, &res_shape, real_dt);
    let rank_arr = Arc::new(
        HostArray::from_storage(vec![], HostStorage::I32(vec![rank_val as i32]))
            .expect("scalar rank"),
    ) as CoreIrValue;
    let s_val = build(&s_vals, &[k], real_dt);
    Ok((sol_val, res_val, rank_arr, s_val))
}

/// `jnp.linalg.matrix_norm`: matrix norm over the last two axes.
pub fn matrix_norm(
    x: &CoreIrValue,
    ord: Option<&str>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let rank = host(x)?.shape().len();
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
    let array = host(x)?;
    let shape = array.shape().to_vec();
    let out_dtype = real_norm_dtype(array.dtype());
    let abs_values: Vec<f64> = if is_complex_dtype(array.dtype()) {
        complex_values(array).iter().map(|c| c.norm()).collect()
    } else {
        float_values(array).iter().map(|v| v.abs()).collect()
    };
    let axes = canonicalize_linalg_axes(axis, shape.len())?;
    let (result, out_shape) = vector_norm_from_abs(&abs_values, &shape, &axes, ord, keepdims)?;
    Ok(build(&result, &out_shape, out_dtype))
}

/// Compute singular values for each matrix in the trailing two axes of `array`.
fn batch_singular_values(array: &HostArray) -> Result<Vec<Vec<f64>>, CoreIrError> {
    let shape = array.shape();
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch: usize = shape[..shape.len() - 2].iter().product();
    let mut all = Vec::with_capacity(batch);
    if k == 0 {
        for _ in 0..batch {
            all.push(Vec::new());
        }
        return Ok(all);
    }
    match array.storage() {
        HostStorage::F32(data) => {
            for b in 0..batch {
                let base = b * m * n;
                let mat = faer::Mat::<f32>::from_fn(m, n, |r, c| data[base + r * n + c]);
                let svd = mat
                    .thin_svd()
                    .map_err(|_| value_error("SVD did not converge"))?;
                let s_col = svd.S().column_vector();
                all.push((0..k).map(|i| f64::from(s_col[i])).collect());
            }
        }
        HostStorage::C64(data) => {
            for b in 0..batch {
                let base = b * m * n;
                let mat = faer::Mat::<Complex32>::from_fn(m, n, |r, c| data[base + r * n + c]);
                let svd = mat
                    .thin_svd()
                    .map_err(|_| value_error("SVD did not converge"))?;
                let s_col = svd.S().column_vector();
                all.push((0..k).map(|i| f64::from(s_col[i].re)).collect());
            }
        }
        HostStorage::C128(data) => {
            for b in 0..batch {
                let base = b * m * n;
                let mat = faer::Mat::<Complex64>::from_fn(m, n, |r, c| data[base + r * n + c]);
                let svd = mat
                    .thin_svd()
                    .map_err(|_| value_error("SVD did not converge"))?;
                let s_col = svd.S().column_vector();
                all.push((0..k).map(|i| s_col[i].re).collect());
            }
        }
        _ => {
            let data = float_values(array);
            for b in 0..batch {
                let base = b * m * n;
                let mat = faer::Mat::<f64>::from_fn(m, n, |r, c| data[base + r * n + c]);
                let svd = mat
                    .thin_svd()
                    .map_err(|_| value_error("SVD did not converge"))?;
                let s_col = svd.S().column_vector();
                all.push((0..k).map(|i| s_col[i]).collect());
            }
        }
    }
    Ok(all)
}

/// `jnp.linalg.matrix_rank`: matrix rank estimated via SVD singular values > tol.
pub fn matrix_rank(m: &CoreIrValue, rtol: Option<f64>) -> Result<CoreIrValue, CoreIrError> {
    let array = host(m)?;
    let shape = array.shape();
    let x64 = dtype_config().enable_x64;
    if shape.len() < 2 {
        let any_nz = if is_complex_dtype(array.dtype()) {
            complex_values(array).iter().any(|c| c.norm() != 0.0)
        } else {
            float_values(array).iter().any(|&v| v != 0.0)
        };
        let storage = if x64 {
            HostStorage::I64(vec![i64::from(any_nz)])
        } else {
            HostStorage::I32(vec![i32::from(any_nz)])
        };
        return Ok(Arc::new(
            HostArray::from_storage(vec![], storage).expect("scalar matrix_rank"),
        ) as CoreIrValue);
    }
    let rows = shape[shape.len() - 2];
    let cols = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let eps = dtype_eps(float_or_complex_dtype(array.dtype()));
    let rtol_val = rtol.unwrap_or(rows.max(cols) as f64 * eps);
    let promoted = promote_inexact(m)?;
    let svs = batch_singular_values(host(&promoted)?)?;
    let storage = if x64 {
        let ranks: Vec<i64> = svs
            .into_iter()
            .map(|s| {
                let s_max = s.iter().copied().fold(0.0_f64, f64::max);
                let cutoff = s_max * rtol_val;
                s.into_iter().filter(|&sv| sv > cutoff).count() as i64
            })
            .collect();
        HostStorage::I64(ranks)
    } else {
        let ranks: Vec<i32> = svs
            .into_iter()
            .map(|s| {
                let s_max = s.iter().copied().fold(0.0_f64, f64::max);
                let cutoff = s_max * rtol_val;
                s.into_iter().filter(|&sv| sv > cutoff).count() as i32
            })
            .collect();
        HostStorage::I32(ranks)
    };
    Ok(Arc::new(
        HostArray::from_storage(batch_shape.to_vec(), storage).expect("matrix_rank shape matches"),
    ) as CoreIrValue)
}

/// `jnp.linalg.cond`: condition number of a matrix (or batch of matrices).
pub fn cond(x: &CoreIrValue, p: Option<&str>) -> Result<CoreIrValue, CoreIrError> {
    let raw = host(x)?;
    let shape = raw.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "cond requires at least 2 dimensions; got {}",
            py_shape(&shape)
        )));
    }
    let promoted = promote_inexact(x)?;
    let array = host(&promoted)?;
    let shape = array.shape();
    let batch_shape = &shape[..shape.len() - 2];
    let out_dtype = real_norm_dtype(array.dtype());
    match p {
        None | Some("2") | Some("-2") => {
            let svs = batch_singular_values(array)?;
            let reciprocal = p == Some("-2");
            let vals: Vec<f64> = svs
                .into_iter()
                .map(|s| {
                    if s.is_empty() {
                        return 0.0;
                    }
                    let s_max = s.iter().copied().fold(0.0_f64, f64::max);
                    let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
                    if reciprocal {
                        if s_max == 0.0 { f64::INFINITY } else { s_min / s_max }
                    } else if s_min == 0.0 {
                        f64::INFINITY
                    } else {
                        s_max / s_min
                    }
                })
                .collect();
            Ok(build(&vals, batch_shape, out_dtype))
        }
        Some(ord @ ("1" | "-1" | "inf" | "-inf" | "fro" | "f")) => {
            validate_square_matrix_shape(shape, "cond")?;
            let n_x = norm(&promoted, Some(ord), Some(&[-2, -1]), false)?;
            let x_inv = inv(&promoted)?;
            let n_inv = norm(&x_inv, Some(ord), Some(&[-2, -1]), false)?;
            let v_x = float_values(host(&n_x)?);
            let v_inv = float_values(host(&n_inv)?);
            let vals: Vec<f64> = v_x
                .into_iter()
                .zip(v_inv)
                .map(|(a, b)| {
                    if !b.is_finite() {
                        f64::INFINITY
                    } else {
                        a * b
                    }
                })
                .collect();
            Ok(build(&vals, batch_shape, out_dtype))
        }
        Some(other) => Err(value_error(format!("Invalid order '{other}' for cond."))),
    }
}

/// `jnp.linalg.multi_dot`: chained matrix product using optimal parenthesization DP.
pub fn multi_dot(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if arrays.len() < 2 {
        return Err(value_error("multi_dot expects at least two arrays"));
    }
    let first_ndim = host(&arrays[0])?.shape().len();
    let last_ndim = host(&arrays[arrays.len() - 1])?.shape().len();
    if first_ndim == 0 || first_ndim > 2 || last_ndim == 0 || last_ndim > 2 {
        return Err(value_error(
            "multi_dot first and last arrays must be 1D or 2D",
        ));
    }
    for (idx, arr) in arrays.iter().enumerate().skip(1).take(arrays.len() - 2) {
        if host(arr)?.shape().len() != 2 {
            return Err(value_error(format!(
                "multi_dot intermediate array at index {idx} must be 2D"
            )));
        }
    }
    let mut mats: Vec<CoreIrValue> = Vec::with_capacity(arrays.len());
    for (idx, arr) in arrays.iter().enumerate() {
        let h = host(arr)?;
        if idx == 0 && first_ndim == 1 {
            let n = h.shape()[0];
            let reshaped = h
                .reshape(&[1, n as isize])
                .map_err(|e| value_error(e.to_string()))?;
            mats.push(Arc::new(reshaped) as CoreIrValue);
        } else if idx + 1 == arrays.len() && last_ndim == 1 {
            let n = h.shape()[0];
            let reshaped = h
                .reshape(&[n as isize, 1])
                .map_err(|e| value_error(e.to_string()))?;
            mats.push(Arc::new(reshaped) as CoreIrValue);
        } else {
            mats.push(Arc::clone(arr));
        }
    }
    let count = mats.len();
    let mut dims = Vec::with_capacity(count + 1);
    dims.push(host(&mats[0])?.shape()[0]);
    for (i, m) in mats.iter().enumerate() {
        let s = host(m)?.shape();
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
    let prod_host = host(&product)?;
    let prod_shape = prod_host.shape();
    let final_shape: Option<Vec<isize>> = match (first_ndim == 1, last_ndim == 1) {
        (true, true) => Some(vec![]),
        (true, false) => Some(vec![prod_shape[1] as isize]),
        (false, true) => Some(vec![prod_shape[0] as isize]),
        (false, false) => None,
    };
    if let Some(target) = final_shape {
        let squeezed = prod_host
            .reshape(&target)
            .map_err(|e| value_error(e.to_string()))?;
        Ok(Arc::new(squeezed) as CoreIrValue)
    } else {
        Ok(product)
    }
}

/// `jnp.linalg.tensorinv`: invert an N-dimensional tensor by reshaping to 2D square matrix.
pub fn tensorinv(a: &CoreIrValue, ind: usize) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let shape = array.shape();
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
    let mat2d = Arc::new(
        array
            .reshape(&[prod as isize, prod as isize])
            .map_err(|e| value_error(e.to_string()))?,
    ) as CoreIrValue;
    let inv2d = inv(&mat2d)?;
    let mut out_shape: Vec<isize> = right.iter().map(|&d| d as isize).collect();
    out_shape.extend(left.iter().map(|&d| d as isize));
    let out = host(&inv2d)?
        .reshape(&out_shape)
        .map_err(|e| value_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}

/// `jnp.linalg.tensorsolve`: solve the tensor equation `a x = b` for `x`.
pub fn tensorsolve(
    a: &CoreIrValue,
    b: &CoreIrValue,
    axes: Option<&[isize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let a_orig = host(a)?;
    let b_arr = host(b)?;
    let a_moved: HostArray = if let Some(ax) = axes {
        let moved = canonicalize_linalg_axes(Some(ax), a_orig.shape().len())?;
        let mut perm: Vec<usize> = (0..a_orig.shape().len())
            .filter(|dim| !moved.contains(dim))
            .collect();
        perm.extend(moved);
        a_orig
            .transpose(Some(&perm))
            .map_err(|e| value_error(e.to_string()))?
    } else {
        a_orig.clone()
    };
    let a_shape = a_moved.shape();
    let b_shape = b_arr.shape();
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
            py_shape(a_shape),
            py_shape(b_shape)
        )));
    }
    let a2d = Arc::new(
        a_moved
            .reshape(&[prod as isize, prod as isize])
            .map_err(|e| value_error(e.to_string()))?,
    ) as CoreIrValue;
    let b1d = Arc::new(
        b_arr
            .reshape(&[prod as isize])
            .map_err(|e| value_error(e.to_string()))?,
    ) as CoreIrValue;
    let sol1d = solve(&a2d, &b1d)?;
    let target: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
    let out = host(&sol1d)?
        .reshape(&target)
        .map_err(|e| value_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}
