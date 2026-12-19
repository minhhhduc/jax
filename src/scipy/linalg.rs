//! Port of `jax/scipy/linalg.py` (dense linear algebra over host arrays).
//!
//! Batched inputs use the source convention: the matrices are the last two
//! axes (`a.shape[-2:]`) and the leading axes are batch dimensions. Computations
//! run in `f64` and are cast back to the input dtype.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn float_data(array: &HostArray) -> Vec<f64> {
    crate::_src::host_array::storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn build(values: Vec<f64>, shape: &[usize], dtype: DType) -> CoreIrValue {
    let dtype = match dtype {
        DType::Float64 | DType::Complex128 => DType::Float64,
        _ => DType::Float32,
    };
    let nums: Vec<Num> = values.iter().map(|&value| Num::F(value)).collect();
    Arc::new(
        HostArray::from_storage(shape.to_vec(), nums_to_storage(&nums, dtype))
            .expect("linalg result shape matches the buffer"),
    ) as CoreIrValue
}

fn matrix_shape(array: &HostArray) -> Result<(Vec<usize>, usize, usize), CoreIrError> {
    let shape = array.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error("Input must be at least 2-dimensional"));
    }
    let n = shape[shape.len() - 2];
    let m = shape[shape.len() - 1];
    let batch = shape[..shape.len() - 2].to_vec();
    Ok((batch, n, m))
}

/// Lower Cholesky factor (row-major `n x n`). Returns `None` when the matrix is
/// not positive definite, mirroring XLA's NaN result.
fn cholesky_lower(matrix: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut lower = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..=row {
            let mut sum = matrix[row * n + column];
            for k in 0..column {
                sum -= lower[row * n + k] * lower[column * n + k];
            }
            if row == column {
                if sum <= 0.0 || sum.is_nan() {
                    return None;
                }
                lower[row * n + column] = sum.sqrt();
            } else {
                lower[row * n + column] = sum / lower[column * n + column];
            }
        }
    }
    Some(lower)
}

/// LU decomposition with partial pivoting: returns `(lu, perm, sign)` where
/// `perm[row]` is the original row now occupying `row`.
fn lu_decompose(matrix: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<usize>, f64) {
    let mut lu = matrix.to_vec();
    let mut perm: Vec<usize> = (0..m).collect();
    let mut sign = 1.0;
    let steps = m.min(n);
    for column in 0..steps {
        let mut pivot = column;
        let mut best = lu[column * n + column].abs();
        for row in column + 1..m {
            let candidate = lu[row * n + column].abs();
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        if pivot != column {
            for k in 0..n {
                lu.swap(column * n + k, pivot * n + k);
            }
            perm.swap(column, pivot);
            sign = -sign;
        }
        let diagonal = lu[column * n + column];
        if diagonal == 0.0 {
            continue;
        }
        for row in column + 1..m {
            let factor = lu[row * n + column] / diagonal;
            lu[row * n + column] = factor;
            for k in column + 1..n {
                lu[row * n + k] -= factor * lu[column * n + k];
            }
        }
    }
    (lu, perm, sign)
}

fn lu_solve(lu: &[f64], perm: &[usize], n: usize, rhs: &[f64], transposed: bool) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for row in 0..n {
        x[row] = rhs[perm[row]];
    }
    if !transposed {
        // Forward substitution (unit lower triangular).
        for row in 0..n {
            let mut sum = x[row];
            for k in 0..row {
                sum -= lu[row * n + k] * x[k];
            }
            x[row] = sum;
        }
        // Back substitution.
        for row in (0..n).rev() {
            let mut sum = x[row];
            for k in row + 1..n {
                sum -= lu[row * n + k] * x[k];
            }
            x[row] = sum / lu[row * n + row];
        }
    } else {
        // Solve A^T x = b using U^T then L^T.
        let mut y = x.clone();
        for row in 0..n {
            let mut sum = y[row];
            for k in 0..row {
                sum -= lu[k * n + row] * y[k];
            }
            y[row] = sum / lu[row * n + row];
        }
        for row in (0..n).rev() {
            let mut sum = y[row];
            for k in row + 1..n {
                sum -= lu[k * n + row] * y[k];
            }
            y[row] = sum;
        }
        for row in 0..n {
            x[perm[row]] = y[row];
        }
    }
    x
}

/// `jax.scipy.linalg.cholesky`.
pub fn cholesky(a: &CoreIrValue, lower: bool) -> Result<CoreIrValue, CoreIrError> {
    let array = host(a)?;
    let (batch, n, m) = matrix_shape(array)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(array);
    let mut output = Vec::with_capacity(data.len());
    for block in 0..data.len() / (n * n).max(1) {
        let matrix = &data[block * n * n..(block + 1) * n * n];
        match cholesky_lower(matrix, n) {
            Some(lower_factor) => {
                if lower {
                    output.extend_from_slice(&lower_factor);
                } else {
                    for row in 0..n {
                        for column in 0..n {
                            output.push(lower_factor[column * n + row]);
                        }
                    }
                }
            }
            None => output.extend(std::iter::repeat_n(f64::NAN, n * n)),
        }
    }
    let mut shape = batch;
    shape.push(n);
    shape.push(n);
    Ok(build(output, &shape, array.dtype()))
}

/// `jax.scipy.linalg.solve_triangular`.
pub fn solve_triangular(
    a: &CoreIrValue,
    b: &CoreIrValue,
    lower: bool,
    transposed: bool,
    unit_diagonal: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let rhs_array = host(b)?;
    let (_, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let rhs_shape = rhs_array.shape().to_vec();
    if rhs_shape.len() != 2 || rhs_shape[0] != n {
        return Err(value_error(format!(
            "solve_triangular shapes are incompatible: a is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let data = float_data(matrix);
    let rhs = float_data(rhs_array);
    let columns = rhs_shape[1];
    let forward = (lower && !transposed) || (!lower && transposed);
    let mut output = vec![0.0; n * columns];
    for column in 0..columns {
        let mut solved = vec![0.0; n];
        let rows: Vec<usize> = if forward {
            (0..n).collect()
        } else {
            (0..n).rev().collect()
        };
        for &row in &rows {
            let mut sum = rhs[row * columns + column];
            let neighbours: Vec<usize> = if forward {
                (0..row).collect()
            } else {
                (row + 1..n).collect()
            };
            for k in neighbours {
                let coefficient = if transposed {
                    data[k * n + row]
                } else {
                    data[row * n + k]
                };
                sum -= coefficient * solved[k];
            }
            let diagonal = if unit_diagonal {
                1.0
            } else {
                data[row * n + row]
            };
            solved[row] = sum / diagonal;
        }
        for row in 0..n {
            output[row * columns + column] = solved[row];
        }
    }
    Ok(build(output, &[n, columns], rhs_array.dtype()))
}

/// `jax.scipy.linalg.solve`.
pub fn solve(
    a: &CoreIrValue,
    b: &CoreIrValue,
    transposed: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let rhs_array = host(b)?;
    let (_, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let rhs_shape = rhs_array.shape().to_vec();
    if rhs_shape.len() != 2 || rhs_shape[0] != n {
        return Err(value_error(format!(
            "solve shapes are incompatible: a is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let data = float_data(matrix);
    let rhs = float_data(rhs_array);
    let columns = rhs_shape[1];
    let mat = nalgebra::DMatrix::from_row_slice(n, n, &data);
    let mat = if transposed { mat.transpose() } else { mat };
    let b_mat = nalgebra::DMatrix::from_row_slice(n, columns, &rhs);
    let lu = mat.lu();
    let solved = lu.solve(&b_mat);
    let mut output = vec![f64::NAN; n * columns];
    if let Some(sol) = solved {
        for row in 0..n {
            for column in 0..columns {
                output[row * columns + column] = sol[(row, column)];
            }
        }
    }
    Ok(build(output, &[n, columns], rhs_array.dtype()))
}

/// `jax.scipy.linalg.inv` backed by `nalgebra` and parallelized across batches with `rayon`.
pub fn inv(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use rayon::prelude::*;

    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let block_size = n * n;
    let blocks = if block_size == 0 {
        0
    } else {
        data.len() / block_size
    };
    let out_blocks: Vec<Vec<f64>> = (0..blocks)
        .into_par_iter()
        .map(|block| {
            let block_data = &data[block * block_size..(block + 1) * block_size];
            let mat = nalgebra::DMatrix::from_row_slice(n, n, block_data);
            match mat.try_inverse() {
                Some(inv_mat) => {
                    let mut out = Vec::with_capacity(block_size);
                    for row in 0..n {
                        for col in 0..n {
                            out.push(inv_mat[(row, col)]);
                        }
                    }
                    out
                }
                None => vec![f64::NAN; block_size],
            }
        })
        .collect();
    let output: Vec<f64> = out_blocks.into_iter().flatten().collect();
    let mut shape = batch;
    shape.push(n);
    shape.push(n);
    Ok(build(output, &shape, matrix.dtype()))
}

/// `jax.scipy.linalg.det` backed by `nalgebra` and parallelized across batches with `rayon`.
pub fn det(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use rayon::prelude::*;

    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let block_size = n * n;
    let blocks = if block_size == 0 {
        0
    } else {
        data.len() / block_size
    };
    let determinants: Vec<f64> = (0..blocks)
        .into_par_iter()
        .map(|block| {
            let block_data = &data[block * block_size..(block + 1) * block_size];
            nalgebra::DMatrix::from_row_slice(n, n, block_data).determinant()
        })
        .collect();
    Ok(build(determinants, &batch, matrix.dtype()))
}

/// `jax.scipy.linalg.lu` (`A = P @ L @ U`).
pub fn lu(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let parts = lu_parts(a)?;
    Ok((parts.p, parts.l, parts.u))
}

/// `jax.scipy.linalg.lu(..., permute_l=True)`: returns `(P @ L, U)`.
pub fn lu_permute_l(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let parts = lu_parts(a)?;
    let (product, product_shape, dtype) = parts.product;
    Ok((build(product, &product_shape, dtype), parts.u))
}

struct LuParts {
    p: CoreIrValue,
    l: CoreIrValue,
    u: CoreIrValue,
    product: (Vec<f64>, Vec<usize>, DType),
}

/// Split LU into `P`, `L`, `U` and the `P @ L` product used by `permute_l`.
fn lu_parts(a: &CoreIrValue) -> Result<LuParts, CoreIrError> {
    let matrix = host(a)?;
    let (batch, m, n) = matrix_shape(matrix)?;
    let data = float_data(matrix);
    let k = m.min(n);
    let batch_count: usize = batch.iter().product::<usize>().max(1);
    let mut permutations = Vec::with_capacity(batch_count * m * m);
    let mut lowers = Vec::with_capacity(batch_count * m * k);
    let mut uppers = Vec::with_capacity(batch_count * k * n);
    for block in 0..batch_count {
        let block_data = &data[block * m * n..(block + 1) * m * n];
        let (packed, perm, _sign) = lu_decompose(block_data, m, n);
        for row in 0..m {
            for &pivot_row in perm.iter().take(m) {
                permutations.push(f64::from(u8::from(pivot_row == row)));
            }
        }
        for row in 0..m {
            for column in 0..k {
                lowers.push(if row > column {
                    packed[row * n + column]
                } else if row == column {
                    1.0
                } else {
                    0.0
                });
            }
        }
        for row in 0..k {
            for column in 0..n {
                uppers.push(if row <= column {
                    packed[row * n + column]
                } else {
                    0.0
                });
            }
        }
    }
    let dtype = matrix.dtype();
    let mut p_shape = batch.clone();
    p_shape.push(m);
    p_shape.push(m);
    let mut l_shape = batch.clone();
    l_shape.push(m);
    l_shape.push(k);
    let mut u_shape = batch;
    u_shape.push(k);
    u_shape.push(n);
    // `P @ L` per batch block.
    let mut product = Vec::with_capacity(batch_count * m * k);
    for block in 0..batch_count {
        for row in 0..m {
            for column in 0..k {
                let mut sum = 0.0;
                for inner in 0..m {
                    sum += permutations[block * m * m + row * m + inner]
                        * lowers[block * m * k + inner * k + column];
                }
                product.push(sum);
            }
        }
    }
    Ok(LuParts {
        p: build(permutations, &p_shape, dtype),
        l: build(lowers, &l_shape, dtype),
        u: build(uppers, &u_shape, dtype),
        product: (product, l_shape, dtype),
    })
}

/// Symmetric eigendecomposition with Jacobi rotations.
///
/// Returns `(eigenvalues ascending, eigenvectors)` where the eigenvectors are
/// the columns of the returned matrix (the source's `v`).
fn symmetric_eigen(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0; n * n];
    for row in 0..n {
        v[row * n + row] = 1.0;
    }
    for _sweep in 0..100 {
        let mut off_diagonal = 0.0;
        for row in 0..n {
            for column in row + 1..n {
                off_diagonal += a[row * n + column].abs();
            }
        }
        if off_diagonal <= 1e-14 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-18 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| {
        a[left * n + left]
            .partial_cmp(&a[right * n + right])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let eigenvalues: Vec<f64> = order.iter().map(|&index| a[index * n + index]).collect();
    let mut eigenvectors = vec![0.0; n * n];
    for (position, &source) in order.iter().enumerate() {
        for row in 0..n {
            eigenvectors[row * n + position] = v[row * n + source];
        }
    }
    (eigenvalues, eigenvectors)
}

/// `jax.scipy.linalg.eigh`.
///
/// `b` enables the generalized problem `a v = w b v` via the Cholesky
/// reduction `C = L^-1 A L^-T`; `eigvals_only` returns just the eigenvalues.
pub fn eigh(
    a: &CoreIrValue,
    b: Option<&CoreIrValue>,
    lower: bool,
    eigvals_only: bool,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let batch_count: usize = batch.iter().product::<usize>().max(1);
    let mut eigenvalues = Vec::with_capacity(batch_count * n);
    let mut eigenvectors = Vec::with_capacity(data.len());
    let chol = match b {
        Some(b) => {
            let b_host = host(b)?;
            let (b_batch, bn, bm) = matrix_shape(b_host)?;
            if b_batch != batch || bn != n || bm != n {
                return Err(value_error("eigh: b must have the same shape as a"));
            }
            Some(float_data(b_host))
        }
        None => None,
    };
    for block in 0..batch_count {
        // Symmetrize using the requested triangle.
        let raw = &data[block * n * n..(block + 1) * n * n];
        let mut symmetric = vec![0.0; n * n];
        for row in 0..n {
            for column in 0..n {
                // Diagonal entries are shared; the requested triangle is
                // mirrored into the other one.
                let value = if row == column || (row > column) == lower {
                    raw[row * n + column]
                } else {
                    raw[column * n + row]
                };
                symmetric[row * n + column] = value;
            }
        }
        let (values, vectors) = match &chol {
            None => symmetric_eigen(&symmetric, n),
            Some(chol_data) => {
                let b_block = &chol_data[block * n * n..(block + 1) * n * n];
                let mut b_matrix = vec![0.0; n * n];
                for row in 0..n {
                    for column in 0..n {
                        b_matrix[row * n + column] = if row == column || (row > column) == lower {
                            b_block[row * n + column]
                        } else {
                            b_block[column * n + row]
                        };
                    }
                }
                let l = cholesky_lower(&b_matrix, n)
                    .ok_or_else(|| value_error("eigh: b must be positive definite"))?;
                // C = L^-1 A L^-T, solved column by column.
                let mut temp = vec![0.0; n * n];
                for column in 0..n {
                    let rhs: Vec<f64> = (0..n).map(|row| symmetric[row * n + column]).collect();
                    let solved = solve_lower(&l, n, &rhs);
                    for row in 0..n {
                        temp[row * n + column] = solved[row];
                    }
                }
                let mut c_matrix = vec![0.0; n * n];
                for row in 0..n {
                    let rhs: Vec<f64> = (0..n).map(|column| temp[row * n + column]).collect();
                    let solved = solve_lower(&l, n, &rhs);
                    for column in 0..n {
                        c_matrix[row * n + column] = solved[column];
                    }
                }
                let (values, vectors_c) = symmetric_eigen(&c_matrix, n);
                // v = L^-T v_c, i.e. solve L^T x = v_c per column.
                let mut vectors = vec![0.0; n * n];
                for column in 0..n {
                    let rhs: Vec<f64> = (0..n).map(|row| vectors_c[row * n + column]).collect();
                    let mut solved = vec![0.0; n];
                    for row in (0..n).rev() {
                        let mut sum = rhs[row];
                        for k in row + 1..n {
                            sum -= l[k * n + row] * solved[k];
                        }
                        solved[row] = sum / l[row * n + row];
                    }
                    for row in 0..n {
                        vectors[row * n + column] = solved[row];
                    }
                }
                (values, vectors)
            }
        };
        eigenvalues.extend_from_slice(&values);
        eigenvectors.extend_from_slice(&vectors);
    }
    let mut w_shape = batch.clone();
    w_shape.push(n);
    let w = build(eigenvalues, &w_shape, matrix.dtype());
    if eigvals_only {
        return Ok((w, None));
    }
    let mut v_shape = batch;
    v_shape.push(n);
    v_shape.push(n);
    Ok((w, Some(build(eigenvectors, &v_shape, matrix.dtype()))))
}

fn solve_lower(lower: &[f64], n: usize, rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for row in 0..n {
        let mut sum = rhs[row];
        for k in 0..row {
            sum -= lower[row * n + k] * x[k];
        }
        x[row] = sum / lower[row * n + row];
    }
    x
}

/// `jax.scipy.linalg.qr` (Householder reflections).
///
/// `mode` is `"full"`, `"economic"` or `"r"`; the returned `q`/`r` follow the
/// source shapes (`q` is `m x m`/`m x k`, `r` is `m x n`/`k x n`, `k = min`).
pub fn qr(
    a: &CoreIrValue,
    mode: &str,
    pivoting: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> {
    if pivoting {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "qr pivoting is not translated",
        )));
    }
    if !matches!(mode, "full" | "economic" | "r") {
        return Err(value_error(format!(
            "Unsupported QR decomposition mode '{mode}'"
        )));
    }
    let matrix = host(a)?;
    let shape = matrix.shape().to_vec();
    if shape.len() != 2 {
        return Err(value_error("qr supports 2-dimensional inputs"));
    }
    let (m, n) = (shape[0], shape[1]);
    let k = m.min(n);
    let data = float_data(matrix);
    let mut r = data.clone();
    let mut q = vec![0.0; m * m];
    for row in 0..m {
        q[row * m + row] = 1.0;
    }
    for column in 0..k {
        // Householder vector for column `column` below the diagonal.
        let mut norm = 0.0;
        for row in column..m {
            norm += r[row * n + column] * r[row * n + column];
        }
        norm = norm.sqrt();
        if norm <= 0.0 {
            continue;
        }
        let alpha = if r[column * n + column] >= 0.0 {
            -norm
        } else {
            norm
        };
        let mut v = vec![0.0; m];
        v[column] = r[column * n + column] - alpha;
        for row in column + 1..m {
            v[row] = r[row * n + column];
        }
        let mut v_norm = 0.0;
        for value in &v {
            v_norm += value * value;
        }
        if v_norm <= 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm;
        // R <- H R
        for col in column..n {
            let mut dot = 0.0;
            for row in 0..m {
                dot += v[row] * r[row * n + col];
            }
            dot *= beta;
            for row in 0..m {
                r[row * n + col] -= dot * v[row];
            }
        }
        // Q <- Q H
        for row in 0..m {
            let mut dot = 0.0;
            for col in 0..m {
                dot += q[row * m + col] * v[col];
            }
            dot *= beta;
            for col in 0..m {
                q[row * m + col] -= dot * v[col];
            }
        }
    }
    let full = mode == "full";
    let r_rows = if full { m } else { k };
    let mut r_values = vec![0.0; r_rows * n];
    for row in 0..r_rows {
        for column in 0..n {
            r_values[row * n + column] = r[row * n + column];
        }
    }
    let r_array = build(r_values, &[r_rows, n], matrix.dtype());
    if mode == "r" {
        return Ok((None, r_array));
    }
    let q_cols = if full { m } else { k };
    let mut q_values = vec![0.0; m * q_cols];
    for row in 0..m {
        for column in 0..q_cols {
            q_values[row * q_cols + column] = q[row * m + column];
        }
    }
    Ok((Some(build(q_values, &[m, q_cols], matrix.dtype())), r_array))
}

/// Thin SVD via one-sided Jacobi rotations.
///
/// Returns `(u, s, vh)` for `a = u @ diag(s) @ vh` with `u` `m x k`, `s` `k`
/// and `vh` `k x n` (`k = min(m, n)`, economic shapes).
fn thin_svd(matrix: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let transpose = m < n;
    let (rows, columns) = if transpose { (n, m) } else { (m, n) };
    // Work on the taller orientation.
    let mut b = vec![0.0; rows * columns];
    for row in 0..m {
        for column in 0..n {
            b[if transpose {
                column * rows + row
            } else {
                row * columns + column
            }] = matrix[row * n + column];
        }
    }
    let mut v = vec![0.0; columns * columns];
    for index in 0..columns {
        v[index * columns + index] = 1.0;
    }
    for _sweep in 0..60 {
        let mut converged = true;
        for p in 0..columns {
            for q in p + 1..columns {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for row in 0..rows {
                    let bp = b[row * columns + p];
                    let bq = b[row * columns + q];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if gamma.abs() <= 1e-15 * (alpha * beta).sqrt().max(1.0) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for row in 0..rows {
                    let bp = b[row * columns + p];
                    let bq = b[row * columns + q];
                    b[row * columns + p] = c * bp - s * bq;
                    b[row * columns + q] = s * bp + c * bq;
                }
                for row in 0..columns {
                    let vp = v[row * columns + p];
                    let vq = v[row * columns + q];
                    v[row * columns + p] = c * vp - s * vq;
                    v[row * columns + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }
    let mut singular = vec![0.0; columns];
    for column in 0..columns {
        let mut norm = 0.0;
        for row in 0..rows {
            let value = b[row * columns + column];
            norm += value * value;
        }
        singular[column] = norm.sqrt();
    }
    let mut order: Vec<usize> = (0..columns).collect();
    order.sort_by(|&left, &right| {
        singular[right]
            .partial_cmp(&singular[left])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let sorted_singular: Vec<f64> = order.iter().map(|&index| singular[index]).collect();
    let mut u_columns = vec![0.0; rows * columns];
    for (position, &source) in order.iter().enumerate() {
        let norm = singular[source];
        for row in 0..rows {
            u_columns[row * columns + position] = if norm > 0.0 {
                b[row * columns + source] / norm
            } else {
                0.0
            };
        }
    }
    let mut vh = vec![0.0; columns * columns];
    for (position, &source) in order.iter().enumerate() {
        for row in 0..columns {
            vh[position * columns + row] = v[row * columns + source];
        }
    }
    if transpose {
        // A^T = U S Vh  =>  A = V S U^T.
        let mut u = vec![0.0; m * columns];
        for row in 0..m {
            for column in 0..columns {
                u[row * columns + column] = vh[column * columns + row];
            }
        }
        let mut vh_out = vec![0.0; columns * n];
        for row in 0..columns {
            for column in 0..n {
                vh_out[row * n + column] = u_columns[column * columns + row];
            }
        }
        (u, sorted_singular, vh_out)
    } else {
        let mut u = vec![0.0; m * columns];
        for row in 0..m {
            for column in 0..columns {
                u[row * columns + column] = u_columns[row * columns + column];
            }
        }
        (u, sorted_singular, vh)
    }
}

/// `jax.scipy.linalg.svd` (economic shapes; `full_matrices` is rejected).
pub fn svd(
    a: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    if full_matrices {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "svd with full_matrices=True is not translated",
        )));
    }
    let matrix = host(a)?;
    let shape = matrix.shape().to_vec();
    if shape.len() != 2 {
        return Err(value_error("svd supports 2-dimensional inputs"));
    }
    let (m, n) = (shape[0], shape[1]);
    let k = m.min(n);
    let data = float_data(matrix);
    let (u, s, vh) = thin_svd(&data, m, n);
    let s_array = build(s, &[k], matrix.dtype());
    if !compute_uv {
        return Ok((None, s_array, None));
    }
    Ok((
        Some(build(u, &[m, k], matrix.dtype())),
        s_array,
        Some(build(vh, &[k, n], matrix.dtype())),
    ))
}

fn matmul_flat(left: &[f64], right: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for row in 0..m {
        for column in 0..n {
            let mut sum = 0.0;
            for inner in 0..k {
                sum += left[row * k + inner] * right[inner * n + column];
            }
            out[row * n + column] = sum;
        }
    }
    out
}

fn identity(n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for index in 0..n {
        out[index * n + index] = 1.0;
    }
    out
}

fn add_scaled(left: &[f64], right: &[f64], scale: f64) -> Vec<f64> {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| a + scale * b)
        .collect()
}

fn scale(values: &[f64], factor: f64) -> Vec<f64> {
    values.iter().map(|value| value * factor).collect()
}

/// `jax.scipy.linalg.expm` (scaling and squaring with a degree-13 Padé
/// approximant).
pub fn expm(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let batch_count: usize = batch.iter().product::<usize>().max(1);
    let mut output = Vec::with_capacity(data.len());
    let coefficients = [
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    ];
    for block in 0..batch_count {
        let input = &data[block * n * n..(block + 1) * n * n];
        // 1-norm estimate for scaling.
        let mut norm: f64 = 0.0;
        for column in 0..n {
            let mut sum = 0.0;
            for row in 0..n {
                sum += input[row * n + column].abs();
            }
            norm = norm.max(sum);
        }
        let theta = 5.371920351148152;
        let mut squarings = 0u32;
        let mut scaled = input.to_vec();
        if norm > theta {
            let mut ratio = norm / theta;
            while ratio > 1.0 {
                ratio /= 2.0;
                squarings += 1;
            }
            let factor = 2f64.powi(-(squarings as i32));
            scaled = scale(input, factor);
        }
        let a2 = matmul_flat(&scaled, &scaled, n, n, n);
        let a4 = matmul_flat(&a2, &a2, n, n, n);
        let a6 = matmul_flat(&a4, &a2, n, n, n);
        let b = &coefficients;
        let eye = identity(n);
        // U = A ( A6 (b13 A6 + b11 A4 + b9 A2) + b7 A6 + b5 A4 + b3 A2 + b1 I )
        let inner_u = matmul_flat(
            &a6,
            &add_scaled(&add_scaled(&scale(&a6, b[13]), &a4, b[11]), &a2, b[9]),
            n,
            n,
            n,
        );
        let mut u_part = add_scaled(&inner_u, &a6, b[7]);
        u_part = add_scaled(&u_part, &a4, b[5]);
        u_part = add_scaled(&u_part, &a2, b[3]);
        u_part = add_scaled(&u_part, &eye, b[1]);
        let u = matmul_flat(&scaled, &u_part, n, n, n);
        // V = A6 (b12 A6 + b10 A4 + b8 A2) + b6 A6 + b4 A4 + b2 A2 + b0 I
        let inner_v = matmul_flat(
            &a6,
            &add_scaled(&add_scaled(&scale(&a6, b[12]), &a4, b[10]), &a2, b[8]),
            n,
            n,
            n,
        );
        let mut v = add_scaled(&inner_v, &a6, b[6]);
        v = add_scaled(&v, &a4, b[4]);
        v = add_scaled(&v, &a2, b[2]);
        v = add_scaled(&v, &eye, b[0]);
        let numerator = add_scaled(&v, &u, 1.0);
        let denominator = add_scaled(&v, &u, -1.0);
        let mut result = solve_square(&denominator, &numerator, n)?;
        for _ in 0..squarings {
            result = matmul_flat(&result, &result, n, n, n);
        }
        output.extend_from_slice(&result);
    }
    let mut shape = batch;
    shape.push(n);
    shape.push(n);
    Ok(build(output, &shape, matrix.dtype()))
}

fn solve_square(denominator: &[f64], numerator: &[f64], n: usize) -> Result<Vec<f64>, CoreIrError> {
    let (lu, perm, _sign) = lu_decompose(denominator, n, n);
    let mut result = vec![0.0; n * n];
    for column in 0..n {
        let rhs: Vec<f64> = (0..n).map(|row| numerator[row * n + column]).collect();
        let solved = lu_solve(&lu, &perm, n, &rhs, false);
        for row in 0..n {
            result[row * n + column] = solved[row];
        }
    }
    Ok(result)
}

/// `jax.scipy.linalg.sqrtm` through the Denman-Beavers iteration.
pub fn sqrtm(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let batch_count: usize = batch.iter().product::<usize>().max(1);
    let mut output = Vec::with_capacity(data.len());
    for block in 0..batch_count {
        let mut y = data[block * n * n..(block + 1) * n * n].to_vec();
        let mut z = identity(n);
        for _ in 0..30 {
            let y_inverse = solve_square(&y, &identity(n), n)?;
            let z_inverse = solve_square(&z, &identity(n), n)?;
            let next_y = scale(&add_scaled(&y, &z_inverse, 1.0), 0.5);
            let next_z = scale(&add_scaled(&z, &y_inverse, 1.0), 0.5);
            let delta: f64 = next_y
                .iter()
                .zip(y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            y = next_y;
            z = next_z;
            if delta <= 1e-15 {
                break;
            }
        }
        output.extend_from_slice(&y);
    }
    let mut shape = batch;
    shape.push(n);
    shape.push(n);
    Ok(build(output, &shape, matrix.dtype()))
}

/// Trace of a square row-major `[n, n]` matrix.
pub fn trace_square(matrix: &[f64], n: usize) -> Result<f64, CoreIrError> {
    if matrix.len() != n * n {
        return Err(value_error("matrix length must equal n * n"));
    }
    Ok((0..n).map(|i| matrix[i * n + i]).sum())
}

/// Frobenius norm of a slice.
pub fn frobenius_norm(matrix: &[f64]) -> f64 {
    matrix.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

/// Outer product of 1-D slices `a` and `b`, returning row-major `[a.len(), b.len()]`.
pub fn outer(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(a.len() * b.len());
    for &ai in a {
        for &bj in b {
            out.push(ai * bj);
        }
    }
    out
}

/// Kronecker product of row-major 2-D matrices `a` (`[ma, na]`) and `b` (`[mb, nb]`).
pub fn kron(
    a: &[f64],
    a_shape: (usize, usize),
    b: &[f64],
    b_shape: (usize, usize),
) -> Result<Vec<f64>, CoreIrError> {
    let (ma, na) = a_shape;
    let (mb, nb) = b_shape;
    if a.len() != ma * na || b.len() != mb * nb {
        return Err(value_error("kron buffer length does not match shape"));
    }
    let out_cols = na * nb;
    let mut out = vec![0.0; ma * mb * out_cols];
    for ia in 0..ma {
        for ja in 0..na {
            let av = a[ia * na + ja];
            for ib in 0..mb {
                for jb in 0..nb {
                    out[(ia * mb + ib) * out_cols + (ja * nb + jb)] = av * b[ib * nb + jb];
                }
            }
        }
    }
    Ok(out)
}

/// Solves `A x = b` for symmetric positive-definite row-major `[n, n]` matrix `A`
/// using `nalgebra`'s Cholesky factorization.
pub fn cholesky_solve(a: &[f64], b: &[f64]) -> Result<Vec<f64>, CoreIrError> {
    let n = b.len();
    if a.len() != n * n {
        return Err(value_error("matrix A length must equal n * n"));
    }
    let mat = nalgebra::DMatrix::from_row_slice(n, n, a);
    let rhs = nalgebra::DVector::from_column_slice(b);
    let chol = mat
        .cholesky()
        .ok_or_else(|| value_error("matrix is not positive definite"))?;
    Ok(chol.solve(&rhs).as_slice().to_vec())
}
