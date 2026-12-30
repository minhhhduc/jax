//! Thin row-major slice ↔ `faer::Mat<f64>` adapter helpers for JAX ports.
//!
//! Centralizes conversions and delegates dense linear algebra to `faer` so
//! downstream modules avoid hand-writing factorizations or thread pools.

use faer::linalg::solvers::{DenseSolveCore, Solve};

/// Adaptive parallelism threshold (matches OpenBLAS/MKL): stay sequential for small
/// matrices instead of waking the Rayon pool, scale out only when the work is large.
#[inline]
pub(crate) fn linalg_par(n: usize) -> faer::Par {
    if n < 512 {
        faer::Par::Seq
    } else {
        faer::get_global_parallelism()
    }
}
use faer::{Mat, Side};

/// Zero-copy `faer::MatRef<'_, f64>` view over a row-major slice `[rows, cols]`.
#[inline]
pub fn mat_ref_from_row_major(data: &[f64], rows: usize, cols: usize) -> faer::MatRef<'_, f64> {
    assert_eq!(data.len(), rows * cols, "buffer length must equal rows * cols");
    faer::MatRef::from_column_major_slice(data, cols, rows).transpose()
}

/// Zero-copy `faer::MatRef<'_, f32>` view over a row-major slice `[rows, cols]`.
#[inline]
pub fn mat_ref_from_row_major_f32(data: &[f32], rows: usize, cols: usize) -> faer::MatRef<'_, f32> {
    assert_eq!(data.len(), rows * cols, "buffer length must equal rows * cols");
    faer::MatRef::from_column_major_slice(data, cols, rows).transpose()
}

/// Construct a `faer::Mat<f64>` from a row-major slice of shape `[rows, cols]`.
pub fn mat_from_row_major(data: &[f64], rows: usize, cols: usize) -> Mat<f64> {
    mat_ref_from_row_major(data, rows, cols).to_owned()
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
    let ma = mat_ref_from_row_major(a, m, k);
    let mb = mat_ref_from_row_major(b, k, n);
    let mut out = vec![0.0_f64; m * n];
    let mc = faer::MatMut::from_column_major_slice_mut(&mut out, n, m).transpose_mut();
    faer::linalg::matmul::matmul(
        mc,
        faer::Accum::Replace,
        ma,
        mb,
        1.0_f64,
        linalg_par(m.max(k).max(n)),
    );
    out
}

/// Matrix multiply `A (m x k) * B (k x n)` natively in `f32` via `faer`.
pub fn matmul_f32(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let ma = mat_ref_from_row_major_f32(a, m, k);
    let mb = mat_ref_from_row_major_f32(b, k, n);
    let mut out = vec![0.0_f32; m * n];
    let mc = faer::MatMut::from_column_major_slice_mut(&mut out, n, m).transpose_mut();
    faer::linalg::matmul::matmul(
        mc,
        faer::Accum::Replace,
        ma,
        mb,
        1.0_f32,
        linalg_par(m.max(k).max(n)),
    );
    out
}

/// Matrix multiply `A (m x k) * B (k x n)` natively in `Complex32` via `faer`.
pub fn matmul_c32(
    a: &[num_complex::Complex32],
    m: usize,
    k: usize,
    b: &[num_complex::Complex32],
    n: usize,
) -> Vec<num_complex::Complex32> {
    let ma = faer::MatRef::from_column_major_slice(a, k, m).transpose();
    let mb = faer::MatRef::from_column_major_slice(b, n, k).transpose();
    let mut out = vec![num_complex::Complex32::new(0.0, 0.0); m * n];
    let mc = faer::MatMut::from_column_major_slice_mut(&mut out, n, m).transpose_mut();
    faer::linalg::matmul::matmul(
        mc,
        faer::Accum::Replace,
        ma,
        mb,
        num_complex::Complex32::new(1.0, 0.0),
        linalg_par(m.max(k).max(n)),
    );
    out
}

/// Matrix multiply `A (m x k) * B (k x n)` natively in `Complex64` via `faer`.
pub fn matmul_c64(
    a: &[num_complex::Complex64],
    m: usize,
    k: usize,
    b: &[num_complex::Complex64],
    n: usize,
) -> Vec<num_complex::Complex64> {
    let ma = faer::MatRef::from_column_major_slice(a, k, m).transpose();
    let mb = faer::MatRef::from_column_major_slice(b, n, k).transpose();
    let mut out = vec![num_complex::Complex64::new(0.0, 0.0); m * n];
    let mc = faer::MatMut::from_column_major_slice_mut(&mut out, n, m).transpose_mut();
    faer::linalg::matmul::matmul(
        mc,
        faer::Accum::Replace,
        ma,
        mb,
        num_complex::Complex64::new(1.0, 0.0),
        linalg_par(m.max(k).max(n)),
    );
    out
}

/// Lower Cholesky factor `L` of SPD row-major `[n, n]`, or `None` if not SPD.
pub fn cholesky_lower(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mat = mat_ref_from_row_major(a, n, n);
    let chol = mat.llt(Side::Lower).ok()?;
    let l = chol.L();
    Some(mat_to_row_major(l))
}

/// Solve `A * X = B` for row-major `[n, n]` and `[n, rhs_cols]` using partial-pivot LU.
pub fn solve_lu(a: &[f64], n: usize, b: &[f64], rhs_cols: usize) -> Vec<f64> {
    let ma = mat_ref_from_row_major(a, n, n);
    let mb = mat_ref_from_row_major(b, n, rhs_cols);
    let sol = ma.partial_piv_lu().solve(mb);
    mat_to_row_major(sol.as_ref())
}

/// Inverse of a square row-major `[n, n]` matrix.
/// Uses stack-allocated `nalgebra` for `n <= 4` and `faer` partial-pivot LU for `n >= 5`.
pub fn inverse_lu(a: &[f64], n: usize) -> Vec<f64> {
    macro_rules! nalgebra_inv {
        ($mat:ty, $n:expr) => {
            if let Some(inv) = <$mat>::from_row_slice(a).try_inverse() {
                return (0..$n)
                    .flat_map(|r| (0..$n).map(move |c| inv[(r, c)]))
                    .collect();
            }
        };
    }
    match n {
        0 => return Vec::new(),
        1 => return vec![1.0 / a[0]],
        2 => nalgebra_inv!(nalgebra::Matrix2<f64>, 2),
        3 => nalgebra_inv!(nalgebra::Matrix3<f64>, 3),
        4 => nalgebra_inv!(nalgebra::Matrix4<f64>, 4),
        _ => {}
    }
    let ma = mat_ref_from_row_major(a, n, n);
    let inv = ma.partial_piv_lu().inverse();
    mat_to_row_major(inv.as_ref())
}

/// Determinant of a square row-major `[n, n]` matrix.
pub fn det(a: &[f64], n: usize) -> f64 {
    mat_ref_from_row_major(a, n, n).determinant()
}

/// Solve triangular `A x = B` for row-major square `A` (`n x n`) and `B`
/// (`n x cols`), delegating to faer's triangular solvers.
pub fn solve_triangular(
    a: &[f64],
    n: usize,
    b: &[f64],
    cols: usize,
    lower: bool,
    transposed: bool,
    unit_diagonal: bool,
) -> Vec<f64> {
    let lhs = mat_from_row_major(a, n, n);
    let lhs = if transposed { lhs.transpose().to_owned() } else { lhs };
    let mut rhs = mat_from_row_major(b, n, cols);
    // Transposing flips the triangular side of the stored matrix.
    let lower = lower != transposed;
    match (lower, unit_diagonal) {
        (true, false) => lhs.solve_lower_triangular_in_place(rhs.as_mut()),
        (true, true) => lhs.solve_unit_lower_triangular_in_place(rhs.as_mut()),
        (false, false) => lhs.solve_upper_triangular_in_place(rhs.as_mut()),
        (false, true) => lhs.solve_unit_upper_triangular_in_place(rhs.as_mut()),
    }
    mat_to_row_major(rhs.as_ref())
}

/// Transpose row-major `[rows, cols]` into row-major `[cols, rows]`.
pub fn transpose_row_major(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    mat_to_row_major(mat_from_row_major(data, rows, cols).transpose())
}

/// Row-major `n x n` identity matrix.
pub fn identity_row_major(n: usize) -> Vec<f64> {
    mat_to_row_major(Mat::<f64>::identity(n, n).as_ref())
}

/// Row-major Kronecker product of `a` (`ar x ac`) and `b` (`br x bc`).
pub fn kron_row_major(
    a: &[f64],
    ar: usize,
    ac: usize,
    b: &[f64],
    br: usize,
    bc: usize,
) -> Vec<f64> {
    let lhs = mat_from_row_major(a, ar, ac);
    let rhs = mat_from_row_major(b, br, bc);
    let mut out = Mat::<f64>::zeros(ar * br, ac * bc);
    faer::linalg::kron::kron(out.as_mut(), lhs.as_ref(), rhs.as_ref());
    mat_to_row_major(out.as_ref())
}

/// Solve `A x = b` for symmetric positive-definite row-major `[n, n]` matrix `A`.
pub fn cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    cholesky_solve_and_logdet_half(a, b, n).map(|(sol, _)| sol)
}

/// Solve `A x = b` and compute `0.5 * log|A| = sum(log(diag(L)))` for SPD row-major `[n, n]` `A`.
pub fn cholesky_solve_and_logdet_half(a: &[f64], b: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    let mat = mat_ref_from_row_major(a, n, n);
    let rhs = mat_ref_from_row_major(b, n, 1);
    let chol = mat.llt(Side::Lower).ok()?;
    let l = chol.L();
    let log_det_half: f64 = (0..n).map(|i| l[(i, i)].ln()).sum();
    let sol = chol.solve(rhs);
    Some(((0..n).map(|r| sol[(r, 0)]).collect(), log_det_half))
}

/// Invert SPD row-major `[n, n]` matrix `A` via Cholesky and return `(A^-1, log|A|)`.
pub fn cholesky_inverse_and_logdet(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    let mat = mat_ref_from_row_major(a, n, n);
    let chol = mat.llt(Side::Lower).ok()?;
    let l = chol.L();
    let log_det = 2.0 * (0..n).map(|i| l[(i, i)].ln()).sum::<f64>();
    let mut inverse = vec![0.0; n * n];
    for column in 0..n {
        let rhs = Mat::<f64>::from_fn(n, 1, |row, _| if row == column { 1.0 } else { 0.0 });
        let solved = chol.solve(&rhs);
        for row in 0..n {
            inverse[row * n + column] = solved[(row, 0)];
        }
    }
    Some((inverse, log_det))
}

/// Thin SVD of row-major `[m, n]` matrix `A`. Returns `(U[m*k], S[k], V[n*k])`.
pub fn thin_svd(a: &[f64], m: usize, n: usize) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let mat = mat_ref_from_row_major(a, m, n);
    let svd = mat.thin_svd().ok()?;
    let u = svd.U();
    let s = svd.S().column_vector();
    let v = svd.V();
    let k = s.nrows();
    let u_out = mat_to_row_major(u);
    let s_out = (0..k).map(|i| s[i]).collect();
    let v_out = mat_to_row_major(v);
    Some((u_out, s_out, v_out))
}

/// Symmetric eigendecomposition of row-major `[n, n]` matrix `A` (lower triangle).
/// Returns `(eigenvalues[n], eigenvectors[n*n])`.
pub fn self_adjoint_eigen(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mat = mat_ref_from_row_major(a, n, n);
    let eig = mat.self_adjoint_eigen(Side::Lower).ok()?;
    let v = eig.U();
    let w = eig.S().column_vector();
    Some(((0..n).map(|i| w[i]).collect(), mat_to_row_major(v)))
}

/// QR decomposition of row-major `[n, n]` matrix `A`. Returns `(Q[n*n], diag(R)[n])`.
pub fn qr_q_and_r_diag(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mat = mat_ref_from_row_major(a, n, n);
    let qr = mat.qr();
    let q = qr.compute_Q();
    let r = qr.R();
    let r_diag = (0..n).map(|i| r[(i, i)]).collect();
    (mat_to_row_major(q.as_ref()), r_diag)
}

/// Complex Schur decomposition `A = Q * T * Q^H` via `nalgebra::linalg::Schur`
/// (`faer` 0.24 does not expose Schur factorization). Returns row-major `(Q, T)`.
pub fn complex_schur(
    a: &[num_complex::Complex64],
    n: usize,
) -> Option<(Vec<num_complex::Complex64>, Vec<num_complex::Complex64>)> {
    let matrix = nalgebra::DMatrix::from_row_slice(n, n, a);
    let schur = nalgebra::linalg::Schur::try_new(matrix, f64::EPSILON, 0)?;
    let (q_mat, t_mat) = schur.unpack();
    let mut q = Vec::with_capacity(n * n);
    let mut t = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            q.push(q_mat[(r, c)]);
            t.push(t_mat[(r, c)]);
        }
    }
    Some((q, t))
}
