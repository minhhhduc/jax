//! Port of `jax/_src/scipy/sparse/linalg.py` (iterative solvers).
//!
//! The source accepts a linear operator as a callable; this crate represents
//! the operator as a dense host matrix (`A @ x`), which covers the matrix case
//! the source documents. Callable operators are a representation seam and are
//! not accepted here.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn values(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn matvec(matrix: &[f64], vector: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for row in 0..n {
        let mut sum = 0.0;
        for column in 0..n {
            sum += matrix[row * n + column] * vector[column];
        }
        out[row] = sum;
    }
    out
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

/// `jax.scipy.sparse.linalg.cg`: conjugate gradient for `A x = b`.
///
/// Returns `(x, info)` with `info = None`, matching the source's placeholder.
pub fn cg(
    a: &CoreIrValue,
    b: &CoreIrValue,
    tol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let matrix_host = host(a)?;
    let rhs_host = host(b)?;
    let matrix_shape = matrix_host.shape().to_vec();
    let rhs_shape = rhs_host.shape().to_vec();
    if matrix_shape.len() != 2 || matrix_shape[0] != matrix_shape[1] {
        return Err(value_error("cg requires a square matrix operator"));
    }
    let n = matrix_shape[0];
    let vector_length: usize = rhs_shape.iter().product();
    if vector_length != n {
        return Err(value_error(format!(
            "cg shapes are incompatible: A is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let matrix = values(matrix_host);
    let b_values = values(rhs_host);
    let iterations = maxiter.unwrap_or(10 * n);
    let residual_tolerance = tol * norm(&b_values).max(1.0);
    let mut x = vec![0.0; n];
    let mut r = b_values.clone();
    let mut p = r.clone();
    let mut rs_old = dot(&r, &r);
    let stop = if atol > 0.0 { atol } else { residual_tolerance };
    for _ in 0..iterations {
        if rs_old.sqrt() <= stop {
            break;
        }
        let ap = matvec(&matrix, &p, n);
        let denominator = dot(&p, &ap);
        if denominator == 0.0 {
            break;
        }
        let alpha = rs_old / denominator;
        for index in 0..n {
            x[index] += alpha * p[index];
            r[index] -= alpha * ap[index];
        }
        let rs_new = dot(&r, &r);
        if rs_new.sqrt() <= stop {
            break;
        }
        let beta = rs_new / rs_old;
        for index in 0..n {
            p[index] = r[index] + beta * p[index];
        }
        rs_old = rs_new;
    }
    let result: Vec<Num> = x.iter().map(|&value| Num::F(value)).collect();
    let dtype = if matches!(rhs_host.dtype(), crate::_src::dtypes::DType::Float64) {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    };
    let x_array = Arc::new(
        HostArray::from_storage(rhs_shape, nums_to_storage(&result, dtype))
            .expect("cg result shape matches the buffer"),
    ) as CoreIrValue;
    Ok((x_array, None))
}

/// `jax.scipy.sparse.linalg.bicgstab`: biconjugate gradient stabilized.
pub fn bicgstab(
    a: &CoreIrValue,
    b: &CoreIrValue,
    tol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let matrix_host = host(a)?;
    let rhs_host = host(b)?;
    let matrix_shape = matrix_host.shape().to_vec();
    let rhs_shape = rhs_host.shape().to_vec();
    if matrix_shape.len() != 2 || matrix_shape[0] != matrix_shape[1] {
        return Err(value_error("bicgstab requires a square matrix operator"));
    }
    let n = matrix_shape[0];
    let vector_length: usize = rhs_shape.iter().product();
    if vector_length != n {
        return Err(value_error(format!(
            "bicgstab shapes are incompatible: A is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let matrix = values(matrix_host);
    let b_values = values(rhs_host);
    let iterations = maxiter.unwrap_or(10 * n);
    let atol2 = (tol * tol * dot(&b_values, &b_values)).max(atol * atol);

    let mut x = vec![0.0; n];
    let mut r = b_values.clone();
    let rhat = r.clone();
    let mut rho = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut p = r.clone();
    let mut q = r.clone();
    for _ in 0..iterations {
        let rs = dot(&r, &r);
        if rs <= atol2 {
            break;
        }
        let rho_new = dot(&rhat, &r);
        if rho == 0.0 {
            // Breakdown (`k = -10` in the source): stop iterating.
            break;
        }
        let beta = rho_new / rho * alpha / omega;
        for index in 0..n {
            p[index] = r[index] + beta * (p[index] - omega * q[index]);
        }
        q = matvec(&matrix, &p, n);
        let denominator = dot(&rhat, &q);
        if denominator == 0.0 {
            break;
        }
        alpha = rho_new / denominator;
        let mut s = vec![0.0; n];
        for index in 0..n {
            s[index] = r[index] - alpha * q[index];
        }
        let exit_early = dot(&s, &s) < atol2;
        let t = matvec(&matrix, &s, n);
        let tt = dot(&t, &t);
        omega = if tt == 0.0 { 0.0 } else { dot(&t, &s) / tt };
        for index in 0..n {
            x[index] += alpha * p[index];
            if !exit_early {
                x[index] += omega * s[index];
            }
            r[index] = if exit_early {
                s[index]
            } else {
                s[index] - omega * t[index]
            };
        }
        if omega == 0.0 || alpha == 0.0 {
            break;
        }
        rho = rho_new;
        if exit_early {
            break;
        }
    }
    let result: Vec<Num> = x.iter().map(|&value| Num::F(value)).collect();
    let dtype = if matches!(rhs_host.dtype(), crate::_src::dtypes::DType::Float64) {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    };
    let x_array = Arc::new(
        HostArray::from_storage(rhs_shape, nums_to_storage(&result, dtype))
            .expect("bicgstab result shape matches the buffer"),
    ) as CoreIrValue;
    Ok((x_array, None))
}
