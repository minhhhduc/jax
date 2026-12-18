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
    let (lu, perm, _sign) = lu_decompose(&data, n, n);
    let mut output = vec![0.0; n * columns];
    for column in 0..columns {
        let column_rhs: Vec<f64> = (0..n).map(|row| rhs[row * columns + column]).collect();
        let solved = lu_solve(&lu, &perm, n, &column_rhs, transposed);
        for row in 0..n {
            output[row * columns + column] = solved[row];
        }
    }
    Ok(build(output, &[n, columns], rhs_array.dtype()))
}

/// `jax.scipy.linalg.inv`.
pub fn inv(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let mut output = Vec::with_capacity(data.len());
    for block in 0..data.len() / (n * n).max(1) {
        let block_data = &data[block * n * n..(block + 1) * n * n];
        let (lu, perm, _sign) = lu_decompose(block_data, n, n);
        let mut inverse = vec![0.0; n * n];
        for column in 0..n {
            let mut rhs = vec![0.0; n];
            rhs[column] = 1.0;
            let solved = lu_solve(&lu, &perm, n, &rhs, false);
            for row in 0..n {
                inverse[row * n + column] = solved[row];
            }
        }
        output.extend_from_slice(&inverse);
    }
    let mut shape = batch;
    shape.push(n);
    shape.push(n);
    Ok(build(output, &shape, matrix.dtype()))
}

/// `jax.scipy.linalg.det`.
pub fn det(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let mut determinants = Vec::with_capacity(batch.iter().product::<usize>().max(1));
    for block in 0..data.len() / (n * n).max(1) {
        let block_data = &data[block * n * n..(block + 1) * n * n];
        let (lu, _perm, sign) = lu_decompose(block_data, n, n);
        let mut value = sign;
        for diagonal in 0..n {
            value *= lu[diagonal * n + diagonal];
        }
        determinants.push(value);
    }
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
