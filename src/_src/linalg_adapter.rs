//! Thin row-major slice ↔ `faer::Mat<f64>` adapter helpers for JAX ports.
//!
//! Centralizes conversions and delegates dense linear algebra to `faer` so
//! downstream modules avoid hand-writing factorizations or thread pools.

use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Mat, Side};

/// Construct a `faer::Mat<f64>` from a row-major slice of shape `[rows, cols]`.
pub fn mat_from_row_major(data: &[f64], rows: usize, cols: usize) -> Mat<f64> {
    assert_eq!(data.len(), rows * cols, "buffer length must equal rows * cols");
    Mat::from_fn(rows, cols, |r, c| data[r * cols + c])
}

/// Flatten a `faer::MatRef<f64>` into a row-major `Vec<f64>`.
pub fn mat_to_row_major(mat: faer::MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(mat.nrows() * mat.ncols());
    for r in 0..mat.nrows() {
        for c in 0..mat.ncols() {
            out.push(mat[(r, c)]);
        }
    }
    out
}

/// Dense matrix-matrix product `A * B` for row-major `[m, k]` and `[k, n]`.
pub fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let ma = mat_from_row_major(a, m, k);
    let mb = mat_from_row_major(b, k, n);
    let mc = &ma * &mb;
    mat_to_row_major(mc.as_ref())
}

/// Lower Cholesky factor `L` of SPD row-major `[n, n]`, or `None` if not SPD.
pub fn cholesky_lower(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mat = mat_from_row_major(a, n, n);
    let chol = mat.llt(Side::Lower).ok()?;
    let l = chol.L();
    Some(mat_to_row_major(l))
}

/// Solve `A * X = B` for row-major `[n, n]` and `[n, rhs_cols]` using partial-pivot LU.
pub fn solve_lu(a: &[f64], n: usize, b: &[f64], rhs_cols: usize) -> Vec<f64> {
    let ma = mat_from_row_major(a, n, n);
    let mb = mat_from_row_major(b, n, rhs_cols);
    let sol = ma.partial_piv_lu().solve(&mb);
    mat_to_row_major(sol.as_ref())
}

/// Inverse of a square row-major `[n, n]` matrix using partial-pivot LU.
pub fn inverse_lu(a: &[f64], n: usize) -> Vec<f64> {
    let ma = mat_from_row_major(a, n, n);
    let inv = ma.partial_piv_lu().inverse();
    mat_to_row_major(inv.as_ref())
}

/// Determinant of a square row-major `[n, n]` matrix.
pub fn det(a: &[f64], n: usize) -> f64 {
    mat_from_row_major(a, n, n).determinant()
}
