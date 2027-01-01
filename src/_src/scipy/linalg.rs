//! Port of `jax/scipy/linalg.py` (dense linear algebra over translated primitives).
//!
//! Batched inputs use the source convention: the matrices are the last two
//! axes (`a.shape[-2:]`) and the leading axes are batch dimensions.

use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::linalg_adapter;



pub fn cholesky<A: crate::numpy::NumpyOperand + ?Sized>(a: &A, lower: bool) -> A::Output {
    A::finish(a.core_value().and_then(|v| cholesky_core(&v, lower)))
}
pub fn solve<A: crate::numpy::NumpyOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    transposed: bool,
) -> A::Output {
    A::finish((|| solve_core(&a.core_value()?, &b.core_value()?, transposed))())
}
pub fn inv<A: crate::numpy::NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|v| inv_core(&v)))
}
pub fn det<A: crate::numpy::NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|v| det_core(&v)))
}
pub fn expm<A: crate::numpy::NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|v| expm_core(&v)))
}
pub fn sqrtm<A: crate::numpy::NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|v| sqrtm_core(&v)))
}
pub fn solve_triangular<
    A: crate::numpy::NumpyOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    a: &A,
    b: &B,
    lower: bool,
    transposed: bool,
    unit_diagonal: bool,
) -> A::Output {
    A::finish((|| {
        solve_triangular_core(
            &a.core_value()?,
            &b.core_value()?,
            lower,
            transposed,
            unit_diagonal,
        )
    })())
}

#[doc(hidden)]
pub trait ScipyLinalgOperand: crate::numpy::NumpyOperand {
    type Tuple2;
    type Tuple3;
    type OptFirst2;
    type OptSecond2;
    type OptOuter3;
    fn finish_tuple2(r: Result<(CoreIrValue, CoreIrValue), CoreIrError>) -> Self::Tuple2;
    fn finish_tuple3(
        r: Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>,
    ) -> Self::Tuple3;
    fn finish_opt_first2(
        r: Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>,
    ) -> Self::OptFirst2;
    fn finish_opt_second2(
        r: Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>,
    ) -> Self::OptSecond2;
    fn finish_opt_outer3(
        r: Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>,
    ) -> Self::OptOuter3;
}

macro_rules! impl_core_linalg_operand {
    ($($ty:ty),*) => {
        $(
            impl ScipyLinalgOperand for $ty {
                type Tuple2 = Result<(CoreIrValue, CoreIrValue), CoreIrError>;
                type Tuple3 = Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>;
                type OptFirst2 = Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>;
                type OptSecond2 = Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>;
                type OptOuter3 =
                    Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>;
                fn finish_tuple2(r: Self::Tuple2) -> Self::Tuple2 { r }
                fn finish_tuple3(r: Self::Tuple3) -> Self::Tuple3 { r }
                fn finish_opt_first2(r: Self::OptFirst2) -> Self::OptFirst2 { r }
                fn finish_opt_second2(r: Self::OptSecond2) -> Self::OptSecond2 { r }
                fn finish_opt_outer3(r: Self::OptOuter3) -> Self::OptOuter3 { r }
            }
        )*
    };
}
impl_core_linalg_operand!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);

macro_rules! impl_array_linalg_operand {
    ($($ty:ty),*) => {
        $(
            impl ScipyLinalgOperand for $ty {
                type Tuple2 = (crate::Array, crate::Array);
                type Tuple3 = (crate::Array, crate::Array, crate::Array);
                type OptFirst2 = (Option<crate::Array>, crate::Array);
                type OptSecond2 = (crate::Array, Option<crate::Array>);
                type OptOuter3 = (Option<crate::Array>, crate::Array, Option<crate::Array>);
                fn finish_tuple2(
                    r: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::Tuple2 {
                    crate::array::or_panic(r.and_then(|(a, b)| {
                        Ok((crate::Array::from_core(a)?, crate::Array::from_core(b)?))
                    }))
                }
                fn finish_tuple3(
                    r: Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::Tuple3 {
                    crate::array::or_panic(r.and_then(|(a, b, c)| {
                        Ok((
                            crate::Array::from_core(a)?,
                            crate::Array::from_core(b)?,
                            crate::Array::from_core(c)?,
                        ))
                    }))
                }
                fn finish_opt_first2(
                    r: Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>,
                ) -> Self::OptFirst2 {
                    crate::array::or_panic(r.and_then(|(a, b)| {
                        Ok((
                            a.map(crate::Array::from_core).transpose()?,
                            crate::Array::from_core(b)?,
                        ))
                    }))
                }
                fn finish_opt_second2(
                    r: Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>,
                ) -> Self::OptSecond2 {
                    crate::array::or_panic(r.and_then(|(a, b)| {
                        Ok((
                            crate::Array::from_core(a)?,
                            b.map(crate::Array::from_core).transpose()?,
                        ))
                    }))
                }
                fn finish_opt_outer3(
                    r: Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>,
                ) -> Self::OptOuter3 {
                    crate::array::or_panic(r.and_then(|(a, b, c)| {
                        Ok((
                            a.map(crate::Array::from_core).transpose()?,
                            crate::Array::from_core(b)?,
                            c.map(crate::Array::from_core).transpose()?,
                        ))
                    }))
                }
            }
        )*
    };
}
impl_array_linalg_operand!(crate::Array, &crate::Array);

/// `jax.scipy.linalg.lu` (`A = P @ L @ U`).
pub fn lu<A: ScipyLinalgOperand + ?Sized>(a: &A) -> A::Tuple3 {
    A::finish_tuple3(a.core_value().and_then(|v| lu_core(&v)))
}

/// `jax.scipy.linalg.lu(..., permute_l=True)`: returns `(P @ L, U)`.
pub fn lu_permute_l<A: ScipyLinalgOperand + ?Sized>(a: &A) -> A::Tuple2 {
    A::finish_tuple2(a.core_value().and_then(|v| lu_permute_l_core(&v)))
}

/// `jax.scipy.linalg.qr` (Householder reflections).
///
/// `mode` is `"full"`, `"economic"` or `"r"`; the returned `q`/`r` follow the
/// source shapes (`q` is `m x m`/`m x k`, `r` is `m x n`/`k x n`, `k = min`).
pub fn qr<A: ScipyLinalgOperand + ?Sized>(a: &A, mode: &str, pivoting: bool) -> A::OptFirst2 {
    A::finish_opt_first2(a.core_value().and_then(|v| qr_core(&v, mode, pivoting)))
}

/// `jax.scipy.linalg.eigh`.
///
/// `b` enables the generalized problem `a v = w b v` via the Cholesky
/// reduction `C = L^-1 A L^-T`; `eigvals_only` returns just the eigenvalues.
pub fn eigh<A: ScipyLinalgOperand + ?Sized>(
    a: &A,
    b: Option<&A>,
    lower: bool,
    eigvals_only: bool,
) -> A::OptSecond2 {
    A::finish_opt_second2((|| {
        let av = a.core_value()?;
        let bv = b.map(crate::numpy::NumpyOperand::core_value).transpose()?;
        eigh_core(&av, bv.as_ref(), lower, eigvals_only)
    })())
}

/// `jax.scipy.linalg.svd`.
pub fn svd<A: ScipyLinalgOperand + ?Sized>(
    a: &A,
    full_matrices: bool,
    compute_uv: bool,
) -> A::OptOuter3 {
    A::finish_opt_outer3(
        a.core_value()
            .and_then(|v| svd_core(&v, full_matrices, compute_uv)),
    )
}

/// `jax.scipy.linalg.rsf2csf`: convert the real Schur form `(T, Z)` into the
/// complex Schur form by rotating away the `2x2` blocks of `T`.
///
/// `check_finite` is unused by the source (`del check_finite`).
pub fn rsf2csf<A: ScipyLinalgOperand + ?Sized, B: ScipyLinalgOperand + ?Sized>(
    t: &A,
    z: &B,
    check_finite: bool,
) -> A::Tuple2 {
    let _ = check_finite;
    A::finish_tuple2((|| {
        let tv = t.core_value()?;
        let zv = z.core_value()?;
        rsf2csf_primitives(&tv, &zv)
    })())
}

/// Source-compatible modes accepted by `jax.scipy.linalg.qr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QrMode {
    Full,
    Economic,
    R,
}

impl QrMode {
    pub fn parse(mode: &str) -> Result<Self, CoreIrError> {
        match mode {
            "full" => Ok(Self::Full),
            "economic" => Ok(Self::Economic),
            "r" => Ok(Self::R),
            _ => Err(value_error(format!(
                "Unsupported QR decomposition mode '{mode}'"
            ))),
        }
    }
}

fn prom_clone(v: &CoreIrValue) -> CoreIrValue {
    CoreIrValue::clone(v)
}

/// `jax.scipy.linalg.cholesky`: promoted composition over `lax.linalg.cholesky`.
fn cholesky_core(a: &CoreIrValue, lower: bool) -> Result<CoreIrValue, CoreIrError> {
    // Python `jax/_src/scipy/linalg.py::_cholesky`: promote, factor
    // `a` (lower) or `conj(a^T)` (upper) through `lax.linalg.cholesky(symmetrize_input=False)`,
    // and conjugate-transpose the factor back for the upper form.
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    let input = if lower {
        prom_clone(&promoted)
    } else {
        crate::_src::lax::linalg::conj_last_two(&promoted)?
    };
    let factor = crate::_src::lax::linalg::cholesky(&input, false)?;
    if lower {
        Ok(factor)
    } else {
        crate::_src::lax::linalg::conj_last_two(&factor)
    }
}

/// `jax.scipy.linalg.solve_triangular` over `lax.linalg.triangular_solve`.
fn solve_triangular_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    lower: bool,
    transposed: bool,
    unit_diagonal: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let pa = crate::_src::numpy::linalg::promote_inexact(a)?;
    let pb = crate::_src::numpy::linalg::promote_inexact(b)?;
    let (pa, pb) = crate::_src::numpy::lax_numpy::promote_binary_args(&pa, &pb)?;
    let a_shape = crate::_src::numpy::lax_numpy::shape(&pa)?;
    let b_shape = crate::_src::numpy::lax_numpy::shape(&pb)?;
    if a_shape.len() < 2 {
        return Err(value_error("Input a must be at least 2-dimensional"));
    }
    let n = a_shape[a_shape.len() - 1];
    let a_batch = &a_shape[..a_shape.len() - 2];
    let vector_rhs = b_shape.last() == Some(&n)
        && (b_shape.len() == 1
            || (b_shape.len() == a_shape.len() - 1 && &b_shape[..b_shape.len() - 1] == a_batch));
    if vector_rhs {
        let mut matrix_shape = b_shape.clone();
        matrix_shape.push(1);
        let mut b_matrix = crate::_src::numpy::lax_numpy::reshape(
            &pb,
            &matrix_shape.iter().map(|&d| d as isize).collect::<Vec<_>>(),
        )?;
        if b_shape.len() == 1 && !a_batch.is_empty() {
            let mut target = a_batch.to_vec();
            target.push(n);
            target.push(1);
            b_matrix = crate::_src::lax::lax::broadcast_in_dim(
                &b_matrix,
                &target,
                &[a_batch.len(), a_batch.len() + 1],
            )?;
        }
        let solution = crate::_src::lax::linalg::triangular_solve_full(
            &pa,
            &b_matrix,
            true,
            lower,
            transposed,
            false,
            unit_diagonal,
        )?;
        let out_shape: Vec<isize> = if b_shape.len() == 1 {
            a_batch
                .iter()
                .copied()
                .chain(std::iter::once(n))
                .map(|d| d as isize)
                .collect()
        } else {
            b_shape.iter().map(|&d| d as isize).collect()
        };
        return crate::_src::numpy::lax_numpy::reshape(&solution, &out_shape);
    }
    crate::_src::lax::linalg::triangular_solve_full(
        &pa,
        &pb,
        true,
        lower,
        transposed,
        false,
        unit_diagonal,
    )
}

/// `jax.scipy.linalg.solve`.
fn solve_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    transposed: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = crate::_src::numpy::lax_numpy::shape(a)?;
    let b_shape = crate::_src::numpy::lax_numpy::shape(b)?;
    if a_shape.len() < 2 || a_shape[a_shape.len() - 2] != a_shape[a_shape.len() - 1] {
        return Err(value_error("Input must be square"));
    }
    let n = a_shape[a_shape.len() - 1];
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
            "solve shapes are incompatible: a has shape {a_shape:?}, b has shape {b_shape:?}"
        )));
    };
    let pa = crate::_src::numpy::linalg::promote_inexact(a)?;
    let pb = crate::_src::numpy::linalg::promote_inexact(b)?;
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
    let solution = crate::_src::lax::linalg::solve_matrix(&pa, &b_matrix, transposed)?;
    if shared_rhs {
        let out_isize: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
        crate::_src::numpy::lax_numpy::reshape(&solution, &out_isize)
    } else {
        Ok(solution)
    }
}

/// `jax.scipy.linalg.inv` (Python delegates to `jnp.linalg.inv`).
fn inv_core(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::numpy::linalg::inv(a)
}

/// `jax.scipy.linalg.det` (Python delegates to `jnp.linalg.det`).
fn det_core(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::numpy::linalg::det(a)
}

/// Python `jax/_src/scipy/linalg.py::_lu` composition over `lax.linalg.lu`.
fn lu_decompose_components(
    a: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    let shape = crate::_src::numpy::lax_numpy::shape(&promoted)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(value_error("Input must be at least 2-dimensional"));
    }
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let k = m.min(n);
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    let (lu, _pivots, permutation) = crate::_src::lax::linalg::lu(&promoted)?;

    // p[i, j] = (permutation[j] == i), vectorized over batch dims.
    let batch_shape = &shape[..rank - 2];
    let mut p_shape = batch_shape.to_vec();
    p_shape.push(m);
    p_shape.push(m);
    let rows = crate::_src::lax::lax::iota(DType::Int32, &p_shape, rank - 2)?;
    let mut perm_dims: Vec<usize> = (0..rank - 2).collect();
    perm_dims.push(rank - 1);
    let perm_b =
        crate::_src::lax::lax::broadcast_in_dim(&permutation, &p_shape, &perm_dims)?;
    let p_mask = crate::_src::lax::lax::eq(&rows, &perm_b)?;
    let p = crate::_src::numpy::lax_numpy::astype(&p_mask, dtype)?;

    // l = tril(lu, -1)[..., :k] + eye(m, k)
    let lower = crate::_src::numpy::lax_numpy::tril(&lu, -1)?;
    let mut l_limits = shape.clone();
    l_limits[rank - 1] = k;
    let l_tril = crate::_src::lax::lax::slice(&lower, &vec![0usize; rank], &l_limits, None)?;
    let eye_rows = crate::_src::lax::lax::iota(DType::Int32, &[m, k], 0)?;
    let eye_cols = crate::_src::lax::lax::iota(DType::Int32, &[m, k], 1)?;
    let eye_mask = crate::_src::lax::lax::eq(&eye_rows, &eye_cols)?;
    let eye = crate::_src::numpy::lax_numpy::astype(&eye_mask, dtype)?;
    let l = crate::_src::numpy::lax_numpy::binary(crate::_src::lax::lax::add_p(), &l_tril, &eye)?;

    // u = triu(lu)[..., :k, :]
    let upper = crate::_src::numpy::lax_numpy::triu(&lu, 0)?;
    let mut u_limits = shape.clone();
    u_limits[rank - 2] = k;
    let u = crate::_src::lax::lax::slice(&upper, &vec![0usize; rank], &u_limits, None)?;
    Ok((p, l, u))
}

fn lu_core(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let (p, l, u) = lu_decompose_components(a)?;
    let real_p = crate::_src::numpy::ufuncs::real(&p)?;
    Ok((real_p, l, u))
}

fn lu_permute_l_core(a: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let (p, l, u) = lu_decompose_components(a)?;
    let pl = crate::_src::numpy::tensor_contractions::matmul(&p, &l)?;
    Ok((pl, u))
}

fn eigh_core(
    a: &CoreIrValue,
    b: Option<&CoreIrValue>,
    lower: bool,
    eigvals_only: bool,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    if let Some(b) = b {
        // Python `_eigh_generalized` (type 1): C = L^-1 A L^-H, eigh(C),
        // v = L^-H v_c. Right-side solves via transposes.
        let (pa, pb) =
            crate::_src::numpy::lax_numpy::promote_binary_args(&promoted, b)?;
        let l = crate::_src::lax::linalg::cholesky(&pb, true)?;
        let a_sym = crate::_src::lax::linalg::symmetrize(&pa)?;
        let first = crate::_src::lax::linalg::triangular_solve_prim(
            &l, &a_sym, true, false, false,
        )?;
        let first_t = crate::_src::numpy::lax_numpy::matrix_transpose(&first)?;
        let y = crate::_src::lax::linalg::triangular_solve_prim(
            &l, &first_t, true, false, false,
        )?;
        let c = crate::_src::numpy::lax_numpy::matrix_transpose(&y)?;
        let (v, w) = crate::_src::lax::linalg::eigh(&c, lower, true)?;
        if eigvals_only {
            return Ok((w, None));
        }
        let v_out = crate::_src::lax::linalg::triangular_solve_prim(
            &l, &v, true, false, true,
        )?;
        return Ok((w, Some(v_out)));
    }
    let shape = crate::_src::numpy::lax_numpy::shape(&promoted)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to symmetric eigendecomposition must have shape [..., n, n], got shape {shape:?}"
        )));
    }
    let (v, w) = crate::_src::lax::linalg::eigh(&promoted, lower, true)?;
    if eigvals_only {
        return Ok((w, None));
    }
    Ok((w, Some(v)))
}

fn qr_core(
    a: &CoreIrValue,
    mode: &str,
    pivoting: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> {
    let mode = QrMode::parse(mode)?;
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    let full = mode != QrMode::Economic;
    if !pivoting {
        // Python `jax/_src/scipy/linalg.py::_qr` over `lax.linalg.qr`.
        let (q, r) = crate::_src::lax::linalg::qr(&promoted, full)?;
        if mode == QrMode::R {
            return Ok((None, r));
        }
        return Ok((Some(q), r));
    }
    let (q, r, _p) = crate::_src::lax::linalg::qr_pivoted(&promoted, full)?;
    if mode == QrMode::R {
        Ok((None, r))
    } else {
        Ok((Some(q), r))
    }
}

fn svd_core(
    a: &CoreIrValue,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    // Python `jax/_src/scipy/linalg.py::_svd` over `lax.linalg.svd`.
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    crate::_src::lax::linalg::svd(&promoted, full_matrices, compute_uv)
}

fn scalar_core(value: f64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::lax_numpy::{astype, scalar_f32, scalar_f64, scalar_i32_val};
    match dtype {
        DType::Float32 => scalar_f32(value as f32),
        DType::Float64 => scalar_f64(value),
        DType::Complex64 | DType::Complex128 => astype(&scalar_f64(value)?, dtype),
        DType::Int32 => scalar_i32_val(value as i32),
        other => Err(value_error(format!(
            "scalar_core unsupported dtype {other:?}"
        ))),
    }
}

fn filled_core(
    value: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let scalar = scalar_core(value, dtype)?;
    if shape.is_empty() {
        return Ok(scalar);
    }
    crate::_src::lax::lax::broadcast_in_dim(&scalar, shape, &[])
}

fn identity_batched(
    n: usize,
    batch_shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let rows = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 0)?;
    let cols = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 1)?;
    let eye_mask = crate::_src::lax::lax::eq(&rows, &cols)?;
    let eye = crate::_src::numpy::lax_numpy::astype(&eye_mask, dtype)?;
    if batch_shape.is_empty() {
        return Ok(eye);
    }
    let mut target = batch_shape.to_vec();
    target.push(n);
    target.push(n);
    crate::_src::lax::lax::broadcast_in_dim(
        &eye,
        &target,
        &[batch_shape.len(), batch_shape.len() + 1],
    )
}

/// Python `jax/_src/scipy/linalg.py::expm` composed of primitives.
fn pade_uv(a: &CoreIrValue, order: usize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::shape(a)?;
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(a)?;
    let identity = identity_batched(n, batch_shape, dtype)?;
    let matmul = |x: &CoreIrValue, y: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::tensor_contractions::matmul_precise(x, y)
    };
    let mul_scalar = |x: &CoreIrValue, c: f64| -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::lax_numpy::binary(
            crate::_src::lax::lax::mul_p(),
            x,
            &scalar_core(c, dtype)?,
        )
    };
    let addm = |x: &CoreIrValue, y: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::ufuncs::add(x, y)
    };
    let linear = |terms: &[(f64, &CoreIrValue)]| -> Result<CoreIrValue, CoreIrError> {
        let mut iter = terms.iter();
        let first = iter.next().expect("terms non-empty");
        let mut acc = mul_scalar(first.1, first.0)?;
        for (coeff, matrix) in iter {
            let term = mul_scalar(matrix, *coeff)?;
            acc = addm(&acc, &term)?;
        }
        Ok(acc)
    };
    let a2 = matmul(a, a)?;
    if order == 3 {
        let u = matmul(a, &linear(&[(1.0, &a2), (60.0, &identity)])?)?;
        let v = linear(&[(12.0, &a2), (120.0, &identity)])?;
        return Ok((u, v));
    }
    let a4 = matmul(&a2, &a2)?;
    if order == 5 {
        let u = matmul(
            a,
            &linear(&[(1.0, &a4), (420.0, &a2), (15120.0, &identity)])?,
        )?;
        let v = linear(&[(30.0, &a4), (3360.0, &a2), (30240.0, &identity)])?;
        return Ok((u, v));
    }
    let a6 = matmul(&a4, &a2)?;
    if order == 7 {
        let u = matmul(
            a,
            &linear(&[
                (1.0, &a6),
                (1512.0, &a4),
                (277200.0, &a2),
                (8648640.0, &identity),
            ])?,
        )?;
        let v = linear(&[
            (56.0, &a6),
            (25200.0, &a4),
            (1995840.0, &a2),
            (17297280.0, &identity),
        ])?;
        return Ok((u, v));
    }
    let a8 = matmul(&a6, &a2)?;
    if order == 9 {
        let u = matmul(
            a,
            &linear(&[
                (1.0, &a8),
                (3960.0, &a6),
                (2162160.0, &a4),
                (302702400.0, &a2),
                (8821612800.0, &identity),
            ])?,
        )?;
        let v = linear(&[
            (90.0, &a8),
            (110880.0, &a6),
            (30270240.0, &a4),
            (2075673600.0, &a2),
            (17643225600.0, &identity),
        ])?;
        return Ok((u, v));
    }
    let inner_u = linear(&[(1.0, &a6), (16380.0, &a4), (40840800.0, &a2)])?;
    let u = matmul(
        a,
        &addm(
            &matmul(&a6, &inner_u)?,
            &linear(&[
                (33522128640.0, &a6),
                (10559470521600.0, &a4),
                (1187353796428800.0, &a2),
                (32382376266240000.0, &identity),
            ])?,
        )?,
    )?;
    let inner_v = linear(&[(182.0, &a6), (960960.0, &a4), (1323241920.0, &a2)])?;
    let v = addm(
        &matmul(&a6, &inner_v)?,
        &linear(&[
            (670442572800.0, &a6),
            (129060195264000.0, &a4),
            (7771770303897600.0, &a2),
            (64764752532480000.0, &identity),
        ])?,
    )?;
    Ok((u, v))
}

pub(crate) fn expm_primitives(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::shape(a)?;
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Expected A to be a (batched) square matrix, got A.shape={shape:?}."
        )));
    }
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    if !matches!(
        dtype,
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(value_error(format!(
            "expm dtype {dtype:?} is not supported"
        )));
    }
    let real_dt = if matches!(dtype, DType::Float64 | DType::Complex128) {
        DType::Float64
    } else {
        DType::Float32
    };
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    if n == 0 || batch_shape.iter().any(|&d| d == 0) {
        return crate::_src::numpy::array_creation::zeros(&shape, dtype);
    }
    let abs_a = crate::_src::numpy::ufuncs::absolute(&promoted)?;
    let col_sums =
        crate::_src::numpy::reductions::sum(&abs_a, Some(&[-2]), false)?;
    let a_l1 = crate::_src::numpy::reductions::max(&col_sums, Some(&[-1]), false)?;
    let is_f64 = real_dt == DType::Float64;
    let maxnorm_value = if is_f64 { 5.371920351148152 } else { 3.925724783138660 };
    let maxnorm = scalar_core(maxnorm_value, real_dt)?;
    let ratio = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::div_p(),
        &a_l1,
        &maxnorm,
    )?;
    let log2_ratio =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::log2_p(), &ratio)?;
    let floor_value =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::floor_p(), &log2_ratio)?;
    let zero_real = scalar_core(0.0, real_dt)?;
    let n_sq_real = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::max_p(),
        &floor_value,
        &zero_real,
    )?;
    let scale_real =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::exp2_p(), &n_sq_real)?;
    let scale = crate::_src::numpy::lax_numpy::astype(&scale_real, dtype)?;
    let a_scaled = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::div_p(),
        &promoted,
        &scale,
    )?;

    let conds: &[f64] = if real_dt == DType::Float64 {
        &[
            1.495585217958292e-2,
            2.539398330063230e-1,
            9.504178996162932e-1,
            2.097847961257068,
        ]
    } else {
        &[4.258730016922831e-1, 1.880152677804762]
    };
    let branch_orders: &[usize] = if real_dt == DType::Float64 {
        &[3, 5, 7, 9, 13]
    } else {
        &[3, 5, 7]
    };
    let mut branch_index = scalar_core(0.0, DType::Int32)?;
    for cond in conds {
        let ge = crate::_src::numpy::ufuncs::greater_equal(
            &a_l1,
            &scalar_core(*cond, real_dt)?,
        )?;
        let ge_i = crate::_src::numpy::lax_numpy::astype(&ge, DType::Int32)?;
        branch_index = crate::_src::numpy::ufuncs::add(&branch_index, &ge_i)?;
    }
    let branch_aval = crate::_src::core::ShapedArray::new(
        shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect(),
        dtype,
        false,
    );
    let mut branches = Vec::with_capacity(branch_orders.len());
    for &order in branch_orders {
        branches.push(crate::_src::api::make_jaxpr(
            |args| {
                let (u, v) = pade_uv(&args[0], order)?;
                Ok(vec![u, v])
            },
            std::slice::from_ref(&branch_aval),
        )?);
    }
    let selected =
        crate::_src::lax::lax::cond_on(&branch_index, std::slice::from_ref(&a_scaled), &branches)?;
    let (u_sw, v_sw) = (selected[0].clone(), selected[1].clone());

    let matmul = |x: &CoreIrValue, y: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::tensor_contractions::matmul_precise(x, y)
    };
    let addm = |x: &CoreIrValue, y: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::ufuncs::add(x, y)
    };

    let bcast_pred = |pred: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        if batch_shape.is_empty() {
            Ok(pred.clone())
        } else {
            let dims: Vec<usize> = (0..batch_shape.len()).collect();
            crate::_src::lax::lax::broadcast_in_dim(pred, &shape, &dims)
        }
    };
    let p = addm(&u_sw, &v_sw)?;
    let q = crate::_src::numpy::ufuncs::subtract(&v_sw, &u_sw)?;
    let mut r = crate::_src::lax::linalg::solve_matrix(&q, &p, false)?;
    for i in 0..16 {
        let squared = matmul(&r, &r)?;
        let cond = crate::_src::numpy::ufuncs::less(
            &scalar_core(i as f64, real_dt)?,
            &n_sq_real,
        )?;
        let cond_b = bcast_pred(&cond)?;
        r = crate::_src::numpy::lax_numpy::where_(&cond_b, &squared, &r)?;
    }
    let too_many = crate::_src::numpy::ufuncs::greater(
        &n_sq_real,
        &scalar_core(16.0, real_dt)?,
    )?;
    let too_b = bcast_pred(&too_many)?;
    let nan_mat = filled_core(f64::NAN, &shape, dtype)?;
    crate::_src::numpy::lax_numpy::where_(&too_b, &nan_mat, &r)
}

fn expm_core(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    expm_primitives(a)
}

fn complex_sqrt_core(x: &CoreIrValue, complex_dt: DType) -> Result<CoreIrValue, CoreIrError> {
    let real_dt = if complex_dt == DType::Complex128 {
        DType::Float64
    } else {
        DType::Float32
    };
    let r = crate::_src::numpy::ufuncs::absolute(x)?;
    let re = crate::_src::numpy::ufuncs::real(x)?;
    let im = crate::_src::numpy::ufuncs::imag(x)?;
    let zero_real = scalar_core(0.0, real_dt)?;
    let two = scalar_core(2.0, real_dt)?;
    let sum = crate::_src::numpy::ufuncs::add(&r, &re)?;
    let half_sum =
        crate::_src::numpy::lax_numpy::binary(crate::_src::lax::lax::div_p(), &sum, &two)?;
    let nonneg_z = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::max_p(),
        &half_sum,
        &zero_real,
    )?;
    let re_part =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::sqrt_p(), &nonneg_z)?;
    let diff = crate::_src::numpy::ufuncs::subtract(&r, &re)?;
    let half_diff =
        crate::_src::numpy::lax_numpy::binary(crate::_src::lax::lax::div_p(), &diff, &two)?;
    let nonneg_d = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::max_p(),
        &half_diff,
        &zero_real,
    )?;
    let im_mag =
        crate::_src::numpy::lax_numpy::unary(crate::_src::lax::lax::sqrt_p(), &nonneg_d)?;
    let is_neg = crate::_src::numpy::ufuncs::less(&im, &zero_real)?;
    let neg_f = crate::_src::numpy::lax_numpy::astype(&is_neg, real_dt)?;
    let two_r = scalar_core(2.0, real_dt)?;
    let twice = crate::_src::numpy::ufuncs::multiply(&neg_f, &two_r)?;
    let one_r = scalar_core(1.0, real_dt)?;
    let sign = crate::_src::numpy::ufuncs::subtract(&one_r, &twice)?;
    let signed_im = crate::_src::numpy::ufuncs::multiply(&im_mag, &sign)?;
    crate::_src::lax::lax::complex(&re_part, &signed_im)
}

fn sqrtm_triu_core(t: &CoreIrValue, complex_dt: DType) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::shape(t)?;
    let n = shape[shape.len() - 1];
    let diag = crate::_src::numpy::linalg::diagonal(t, 0)?;
    let sqrt_diag = complex_sqrt_core(&diag, complex_dt)?;
    let scalar_i32 =
        |v: i32| -> Result<CoreIrValue, CoreIrError> { scalar_core(v as f64, DType::Int32) };
    let extract_vec = |v: &CoreIrValue, i: usize| -> Result<CoreIrValue, CoreIrError> {
        let s = crate::_src::lax::lax::slice(v, &[i], &[i + 1], None)?;
        crate::_src::numpy::lax_numpy::reshape(&s, &[])
    };
    let extract_mat = |m: &CoreIrValue, i: usize, j: usize| -> Result<CoreIrValue, CoreIrError> {
        let s = crate::_src::lax::lax::slice(m, &[i, j], &[i + 1, j + 1], None)?;
        crate::_src::numpy::lax_numpy::reshape(&s, &[])
    };
    let eye_rows = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 0)?;
    let eye_cols = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 1)?;
    let eye_mask = crate::_src::lax::lax::eq(&eye_rows, &eye_cols)?;
    let diag_b = crate::_src::lax::lax::broadcast_in_dim(&sqrt_diag, &[n, n], &[1])?;
    let zeros_mat = filled_core(0.0, &[n, n], complex_dt)?;
    let mut u = crate::_src::numpy::lax_numpy::where_(&eye_mask, &diag_b, &zeros_mat)?;
    let row_grid = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 0)?;
    let col_grid = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 1)?;
    let set_elem = |mat: &CoreIrValue,
                    i: usize,
                    j: usize,
                    val: &CoreIrValue|
     -> Result<CoreIrValue, CoreIrError> {
        let ri = crate::_src::numpy::ufuncs::equal(&row_grid, &scalar_i32(i as i32)?)?;
        let cj = crate::_src::numpy::ufuncs::equal(&col_grid, &scalar_i32(j as i32)?)?;
        let mask = crate::_src::numpy::ufuncs::logical_and(&ri, &cj)?;
        let val_b = crate::_src::lax::lax::broadcast_in_dim(val, &[n, n], &[])?;
        crate::_src::numpy::lax_numpy::where_(&mask, &val_b, mat)
    };
    for j in 0..n {
        for l in 0..j {
            let i = j - 1 - l;
            let mut s_acc = filled_core(0.0, &[], complex_dt)?;
            for k in (i + 1)..j {
                let u_ik = extract_mat(&u, i, k)?;
                let u_kj = extract_mat(&u, k, j)?;
                let prod = crate::_src::numpy::ufuncs::multiply(&u_ik, &u_kj)?;
                s_acc = crate::_src::numpy::ufuncs::add(&s_acc, &prod)?;
            }
            let t_ij = extract_mat(t, i, j)?;
            let eq_re = crate::_src::numpy::ufuncs::equal(
                &crate::_src::numpy::ufuncs::real(&t_ij)?,
                &crate::_src::numpy::ufuncs::real(&s_acc)?,
            )?;
            let eq_im = crate::_src::numpy::ufuncs::equal(
                &crate::_src::numpy::ufuncs::imag(&t_ij)?,
                &crate::_src::numpy::ufuncs::imag(&s_acc)?,
            )?;
            let cond = crate::_src::numpy::ufuncs::logical_and(&eq_re, &eq_im)?;
            let diag_i = extract_vec(&sqrt_diag, i)?;
            let diag_j = extract_vec(&sqrt_diag, j)?;
            let denom = crate::_src::numpy::ufuncs::add(&diag_i, &diag_j)?;
            let numer = crate::_src::numpy::ufuncs::subtract(&t_ij, &s_acc)?;
            let quotient =
                crate::_src::numpy::lax_numpy::binary(crate::_src::lax::lax::div_p(), &numer, &denom)?;
            let zero_scalar = filled_core(0.0, &[], complex_dt)?;
            let value = crate::_src::numpy::lax_numpy::where_(&cond, &zero_scalar, &quotient)?;
            u = set_elem(&u, i, j, &value)?;
        }
    }
    Ok(u)
}

/// Python `jax/_src/scipy/linalg.py::_sqrtm` composed of primitives.
pub(crate) fn sqrtm_primitives(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = crate::_src::numpy::lax_numpy::shape(a)?;
    if shape.len() != 2 {
        return Err(value_error("sqrtm requires a 2-dimensional square matrix"));
    }
    let n = shape[0];
    if shape[1] != n {
        return Err(value_error("Input must be square"));
    }
    let promoted = crate::_src::numpy::linalg::promote_inexact(a)?;
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(&promoted)?;
    let complex_dt = if matches!(dtype, DType::Float64 | DType::Complex128) {
        DType::Complex128
    } else if matches!(dtype, DType::Float32 | DType::Complex64) {
        DType::Complex64
    } else {
        return Err(value_error(format!(
            "sqrtm does not support dtype {dtype:?}"
        )));
    };
    if n == 0 {
        return crate::_src::numpy::array_creation::zeros(&[0, 0], complex_dt);
    }
    let a_complex = if dtype == complex_dt {
        promoted
    } else {
        crate::_src::numpy::lax_numpy::astype(&promoted, complex_dt)?
    };
    let (t, z_opt) = crate::_src::lax::linalg::schur(&a_complex, true)?;
    let z = z_opt.ok_or_else(|| value_error("schur did not return vectors"))?;
    let sqrt_t = sqrtm_triu_core(&t, complex_dt)?;
    let z_adj = crate::_src::numpy::ufuncs::conj(
        &crate::_src::numpy::lax_numpy::matrix_transpose(&z)?,
    )?;
    let left = crate::_src::numpy::tensor_contractions::matmul(&z, &sqrt_t)?;
    crate::_src::numpy::tensor_contractions::matmul(&left, &z_adj)
}

/// `jax.scipy.linalg.sqrtm` returning complex matrix square root (matching
/// upstream `jax.scipy.linalg.sqrtm`, which uses complex Schur decomposition).
fn sqrtm_core(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    sqrtm_primitives(a)
}

// ---------------------------------------------------------------------------
// `rsf2csf`
// ---------------------------------------------------------------------------

/// Real component dtype behind an inexact `dtype` (`dtypes.to_real_dtype`).
fn real_component_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 => DType::Float32,
        DType::Complex128 => DType::Float64,
        other => other,
    }
}

/// Source `dtypes.finfo(dtype).eps` for the real component of `dtype`.
fn finfo_eps(dtype: DType) -> f64 {
    if matches!(real_component_dtype(dtype), DType::Float32) {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    }
}

/// `jax/_src/scipy/linalg.py::promote_dtypes_complex` applied to `(T, Z)`.
fn promote_dtypes_complex(
    t: &CoreIrValue,
    z: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::dtypes::{
        lattice_builtin_result_type, to_complex_dtype, ArrayDType, DTypeInput,
    };
    use crate::_src::numpy::lax_numpy::{astype, value_dtype};

    let t_dt = value_dtype(t)?;
    let z_dt = value_dtype(z)?;
    let (promoted, _) = lattice_builtin_result_type(
        &crate::_src::abstract_arrays::dtype_config(),
        &[
            DTypeInput::Array(ArrayDType::strong(t_dt)),
            DTypeInput::Array(ArrayDType::strong(z_dt)),
        ],
    )
    .map_err(|e| crate::_src::core::type_error(e.to_string()))?;
    let target = to_complex_dtype(promoted);
    let t = if t_dt == target {
        t.clone()
    } else {
        astype(t, target)?
    };
    let z = if z_dt == target {
        z.clone()
    } else {
        astype(z, target)?
    };
    Ok((t, z))
}

/// Static `matrix[row, col]` of a rank-2 matrix as a rank-0 array.
fn matrix_cell(matrix: &CoreIrValue, row: usize, col: usize) -> Result<CoreIrValue, CoreIrError> {
    let block = crate::_src::lax::lax::slice(matrix, &[row, col], &[row + 1, col + 1], None)?;
    crate::_src::numpy::lax_numpy::reshape(&block, &[])
}

/// `matrix.at[row, :].set(value)` where `value` is the rank-1 replacement row.
fn write_row(
    matrix: &CoreIrValue,
    arange: &CoreIrValue,
    row: usize,
    values: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let n = crate::_src::numpy::lax_numpy::shape(matrix)?[0];
    let hit =
        crate::_src::numpy::ufuncs::equal(arange, &scalar_core(row as f64, DType::Int32)?)?;
    let mask = crate::_src::lax::lax::broadcast_in_dim(&hit, &[n, n], &[0])?;
    let broadcast = crate::_src::lax::lax::broadcast_in_dim(values, &[n, n], &[1])?;
    crate::_src::numpy::lax_numpy::where_(&mask, &broadcast, matrix)
}

/// `matrix.at[:, col].set(value)` where `value` is the rank-1 replacement column.
fn write_col(
    matrix: &CoreIrValue,
    arange: &CoreIrValue,
    col: usize,
    values: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let n = crate::_src::numpy::lax_numpy::shape(matrix)?[0];
    let hit =
        crate::_src::numpy::ufuncs::equal(arange, &scalar_core(col as f64, DType::Int32)?)?;
    let mask = crate::_src::lax::lax::broadcast_in_dim(&hit, &[n, n], &[1])?;
    let broadcast = crate::_src::lax::lax::broadcast_in_dim(values, &[n, n], &[0])?;
    crate::_src::numpy::lax_numpy::where_(&mask, &broadcast, matrix)
}

/// Source `_rsf2csf_2d._update_T_Z`: rotate the trailing `2x2` block at row/column
/// `m - 1` into complex Schur form, accumulating the rotation into `Z`.
fn rsf2csf_rotate(
    t: &CoreIrValue,
    z: &CoreIrValue,
    m: usize,
    n: usize,
    arange: &CoreIrValue,
    zero: &CoreIrValue,
    t_dtype: DType,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    use crate::_src::numpy::{linalg as jnp_linalg, tensor_contractions, ufuncs};

    let index =
        |v: usize| -> Result<CoreIrValue, CoreIrError> { scalar_core(v as f64, DType::Int32) };
    let vec1 = |v: &CoreIrValue, i: usize| -> Result<CoreIrValue, CoreIrError> {
        let cell = lax::slice(v, &[i], &[i + 1], None)?;
        jnp::reshape(&cell, &[])
    };

    // mu = jnp_linalg.eigvals(T[m-1:m+1, m-1:m+1]) - T[m, m]
    let block = lax::slice(t, &[m - 1, m - 1], &[m + 1, m + 1], None)?;
    let mu = ufuncs::subtract(&jnp_linalg::eigvals(&block)?, &matrix_cell(t, m, m)?)?;
    let mu0 = vec1(&mu, 0)?;
    // r = jnp_linalg.norm(jnp.array([mu[0], T[m, m-1]])).astype(T.dtype)
    let sub_diag = matrix_cell(t, m, m - 1)?;
    let pair = jnp::stack(&[mu0.clone(), sub_diag.clone()], 0)?;
    let r = jnp::astype(&jnp_linalg::norm(&pair, None, None, false)?, t_dtype)?;
    let c = ufuncs::divide(&mu0, &r)?;
    let s = ufuncs::divide(&sub_diag, &r)?;
    // G = jnp.array([[c.conj(), s], [-s, c]], dtype=T.dtype)
    let g_row0 = jnp::stack(&[lax::conj(&c)?, s.clone()], 0)?;
    let g_row1 = jnp::stack(&[lax::neg(&s)?, c], 0)?;
    let g = jnp::astype(&jnp::stack(&[g_row0, g_row1], 0)?, t_dtype)?;
    let g_adjoint = jnp::transpose(&lax::conj(&g)?, None)?;

    // Rows: rotate the block rows on the columns at or right of `m - 1`.
    let row_block = lax::slice(t, &[m - 1, 0], &[m + 1, n], None)?;
    let col_mask = ufuncs::greater_equal(arange, &index(m - 1)?)?;
    let col_zeroed = jnp::where_(&col_mask, &row_block, zero)?;
    let row_rotated = tensor_contractions::matmul(&g, &col_zeroed)?;
    let col_keep = ufuncs::logical_not(&col_mask)?;
    let row_new = jnp::where_(&col_keep, &row_block, &row_rotated)?;
    let mut t_new = t.clone();
    for (offset, row) in [m - 1, m].into_iter().enumerate() {
        let values = lax::slice(&row_new, &[offset, 0], &[offset + 1, n], None)?;
        let values = jnp::reshape(&values, &[n as isize])?;
        t_new = write_row(&t_new, arange, row, &values)?;
    }

    // Columns: rotate on the rows at or above `m`, restricted to the `2` rotated columns.
    let col_block = lax::slice(&t_new, &[0, m - 1], &[n, m + 1], None)?;
    let row_mask = ufuncs::less(arange, &index(m + 1)?)?;
    let row_mask2 = lax::broadcast_in_dim(&row_mask, &[n, 1], &[0])?;
    let row_zeroed = jnp::where_(&row_mask2, &col_block, zero)?;
    let col_rotated = tensor_contractions::matmul(&row_zeroed, &g_adjoint)?;
    let row_keep = ufuncs::logical_not(&row_mask2)?;
    let col_new = jnp::where_(&row_keep, &col_block, &col_rotated)?;
    for (offset, col) in [m - 1, m].into_iter().enumerate() {
        let values = lax::slice(&col_new, &[0, offset], &[n, offset + 1], None)?;
        let values = jnp::reshape(&values, &[n as isize])?;
        t_new = write_col(&t_new, arange, col, &values)?;
    }

    // Z = lax.dynamic_update_slice_in_dim(Z, Z[:, m-1:m+1] @ G.conj().T, m-1, axis=1)
    let z_block = lax::slice(z, &[0, m - 1], &[n, m + 1], None)?;
    let z_rotated = tensor_contractions::matmul(&z_block, &g_adjoint)?;
    let mut z_new = z.clone();
    for (offset, col) in [m - 1, m].into_iter().enumerate() {
        let values = lax::slice(&z_rotated, &[0, offset], &[n, offset + 1], None)?;
        let values = jnp::reshape(&values, &[n as isize])?;
        z_new = write_col(&z_new, arange, col, &values)?;
    }
    Ok((t_new, z_new))
}

/// Source `@jit def _rsf2csf_2d` body for a single `(n, n)` pair.
fn rsf2csf_2d_body(
    t: &CoreIrValue,
    z: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::numpy::lax_numpy as jnp;

    let (t, z) = promote_dtypes_complex(t, z)?;
    let t_dtype = jnp::value_dtype(&t)?;
    let eps = scalar_core(finfo_eps(t_dtype), real_component_dtype(t_dtype))?;
    let n = jnp::shape(&t)?[0];
    if n <= 1 {
        return Ok((t, z));
    }
    let zero = filled_core(0.0, &[], t_dtype)?;
    let zero_matrix = crate::_src::lax::lax::broadcast_in_dim(&zero, &[n, n], &[])?;
    let row_grid = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 0)?;
    let col_grid = crate::_src::lax::lax::iota(DType::Int32, &[n, n], 1)?;
    let mat_aval = crate::_src::core::ShapedArray::new(
        vec![num_bigint::BigInt::from(n), num_bigint::BigInt::from(n)],
        t_dtype,
        false,
    );
    let branch_avals = [mat_aval.clone(), mat_aval];
    let false_branch = crate::_src::api::make_jaxpr(
        |args| Ok(vec![args[0].clone(), args[1].clone()]),
        &branch_avals,
    )?;
    let mut t_cur = t;
    let mut z_cur = z;
    // `lax.fori_loop(1, N, _rsf2csf_iter, (T, Z))` with a static trip count.
    for m in (1..n).rev() {
        let sub_diag = crate::_src::lax::lax::abs(&matrix_cell(&t_cur, m, m - 1)?)?;
        let diag_prev = crate::_src::lax::lax::abs(&matrix_cell(&t_cur, m - 1, m - 1)?)?;
        let diag_cur = crate::_src::lax::lax::abs(&matrix_cell(&t_cur, m, m)?)?;
        let scale = crate::_src::lax::lax::add(&diag_prev, &diag_cur)?;
        let threshold = crate::_src::lax::lax::mul(&eps, &scale)?;
        let rotate = crate::_src::lax::lax::gt(&sub_diag, &threshold)?;
        let true_branch = crate::_src::api::make_jaxpr(
            |args| {
                let branch_arange = crate::_src::lax::lax::iota(DType::Int32, &[n], 0)?;
                let branch_zero = filled_core(0.0, &[], t_dtype)?;
                let (t_rotated, z_rotated) = rsf2csf_rotate(
                    &args[0],
                    &args[1],
                    m,
                    n,
                    &branch_arange,
                    &branch_zero,
                    t_dtype,
                )?;
                Ok(vec![t_rotated, z_rotated])
            },
            &branch_avals,
        )?;
        let mut selected = crate::_src::lax::lax::cond_on(
            &rotate,
            &[t_cur, z_cur],
            &[false_branch.clone(), true_branch],
        )?;
        z_cur = selected.pop().expect("cond_on returns (T, Z)");
        t_cur = selected.pop().expect("cond_on returns (T, Z)");
        // T = T.at[m, m-1].set(0.0)
        let row_hit = crate::_src::numpy::ufuncs::equal(
            &row_grid,
            &scalar_core(m as f64, DType::Int32)?,
        )?;
        let col_hit = crate::_src::numpy::ufuncs::equal(
            &col_grid,
            &scalar_core((m - 1) as f64, DType::Int32)?,
        )?;
        let hit = crate::_src::numpy::ufuncs::logical_and(&row_hit, &col_hit)?;
        t_cur = jnp::where_(&hit, &zero_matrix, &t_cur)?;
    }
    Ok((t_cur, z_cur))
}

/// Source `_rsf2csf_2d` for a single `(n, n)` pair (`@jit` in source).
fn rsf2csf_2d(t: &CoreIrValue, z: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::api::JaxCallable;

    if crate::_src::numpy::lax_numpy::shape(t)?[0] <= 1 {
        return promote_dtypes_complex(t, z);
    }
    let mut out = crate::_src::api::jit(
        |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            let (t_out, z_out) = rsf2csf_2d_body(&args[0], &args[1])?;
            Ok(vec![t_out, z_out])
        },
    )
    .call_values(&[t.clone(), z.clone()])?;
    let z_out = out.pop().expect("rsf2csf_2d returns (T, Z)");
    let t_out = out.pop().expect("rsf2csf_2d returns (T, Z)");
    Ok((t_out, z_out))
}

/// Source `jax.scipy.linalg.rsf2csf` composed of primitives.
pub(crate) fn rsf2csf_primitives(
    t: &CoreIrValue,
    z: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::numpy::lax_numpy as jnp;

    let t_shape = jnp::shape(t)?;
    let z_shape = jnp::shape(z)?;
    // Source `rsf2csf` validation, in order.
    if t_shape.len() < 2 || t_shape[t_shape.len() - 1] != t_shape[t_shape.len() - 2] {
        return Err(value_error("Input 'T' must be square."));
    }
    if z_shape.len() < 2 || z_shape[z_shape.len() - 1] != z_shape[z_shape.len() - 2] {
        return Err(value_error("Input 'Z' must be square."));
    }
    let n = t_shape[t_shape.len() - 1];
    if n != z_shape[z_shape.len() - 1] {
        return Err(value_error(format!(
            "Input array shapes must match: Z: {} vs. T: {}",
            crate::_src::numpy::linalg::py_shape(&z_shape),
            crate::_src::numpy::linalg::py_shape(&t_shape),
        )));
    }
    // `vectorize(_rsf2csf_2d, signature="(n,n),(n,n)->(n,n),(n,n)")` broadcasts the
    // leading batch axes and applies the kernel to each matrix.
    let mut operands = crate::_src::numpy::lax_numpy::broadcast_arrays(&[t.clone(), z.clone()])?;
    let z_b = operands.pop().expect("broadcast_arrays preserves length");
    let t_b = operands.pop().expect("broadcast_arrays preserves length");
    let full_shape = jnp::shape(&t_b)?;
    if full_shape.len() == 2 {
        return rsf2csf_2d(&t_b, &z_b);
    }
    let batch: usize = full_shape[..full_shape.len() - 2].iter().product();
    if batch == 0 {
        let (t_promoted, _) = promote_dtypes_complex(&t_b, &z_b)?;
        let dtype = jnp::value_dtype(&t_promoted)?;
        let empty = crate::_src::numpy::array_creation::zeros(&full_shape, dtype)?;
        return Ok((empty.clone(), empty));
    }
    let flat = [batch as isize, n as isize, n as isize];
    let t_flat = jnp::reshape(&t_b, &flat)?;
    let z_flat = jnp::reshape(&z_b, &flat)?;
    let matrix = [n as isize, n as isize];
    let mut t_parts = Vec::with_capacity(batch);
    let mut z_parts = Vec::with_capacity(batch);
    for b in 0..batch {
        let t_i = jnp::reshape(
            &crate::_src::lax::lax::slice(&t_flat, &[b, 0, 0], &[b + 1, n, n], None)?,
            &matrix,
        )?;
        let z_i = jnp::reshape(
            &crate::_src::lax::lax::slice(&z_flat, &[b, 0, 0], &[b + 1, n, n], None)?,
            &matrix,
        )?;
        let (t_out, z_out) = rsf2csf_2d(&t_i, &z_i)?;
        t_parts.push(t_out);
        z_parts.push(z_out);
    }
    let out_shape: Vec<isize> = full_shape.iter().map(|&d| d as isize).collect();
    let t_out = jnp::reshape(&jnp::stack(&t_parts, 0)?, &out_shape)?;
    let z_out = jnp::reshape(&jnp::stack(&z_parts, 0)?, &out_shape)?;
    Ok((t_out, z_out))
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

/// Names exported by the pinned `jax.scipy.linalg` facade.
pub const SCIPY_LINALG_PUBLIC_EXPORTS: &[&str] = &[
    "block_diag",
    "cholesky",
    "cho_factor",
    "cho_solve",
    "circulant",
    "companion",
    "convolution_matrix",
    "det",
    "dft",
    "eigh",
    "eigh_tridiagonal",
    "expm",
    "expm_frechet",
    "fiedler",
    "fiedler_companion",
    "funm",
    "hadamard",
    "helmert",
    "hessenberg",
    "hankel",
    "hilbert",
    "inv",
    "invhilbert",
    "invpascal",
    "leslie",
    "lu",
    "lu_factor",
    "lu_solve",
    "pascal",
    "polar",
    "qr",
    "qr_multiply",
    "rsf2csf",
    "schur",
    "sqrtm",
    "solve",
    "solve_sylvester",
    "solve_triangular",
    "svd",
    "toeplitz",
];

pub fn has_linalg_export(name: &str) -> bool {
    SCIPY_LINALG_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

/// Outer product of 1-D slices `a` and `b`, returning row-major `[a.len(), b.len()]`.
pub fn outer(a: &[f64], b: &[f64]) -> Vec<f64> {
    linalg_adapter::matmul(a, a.len(), 1, b, b.len())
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
    Ok(linalg_adapter::kron_row_major(a, ma, na, b, mb, nb))
}

/// Solves `A x = b` for symmetric positive-definite row-major `[n, n]` matrix `A`
/// via `linalg_adapter::cholesky_solve`.
pub fn cholesky_solve(a: &[f64], b: &[f64]) -> Result<Vec<f64>, CoreIrError> {
    let n = b.len();
    if a.len() != n * n {
        return Err(value_error("matrix A length must equal n * n"));
    }
    linalg_adapter::cholesky_solve(a, b, n)
        .ok_or_else(|| value_error("matrix is not positive definite"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::numpy::lax_numpy::asarray;
    use crate::Array;

    #[test]
    fn solve_and_solve_triangular_accept_1d_rhs() {
        let a = asarray(ndarray::arr2(&[[2.0_f64, 0.0], [1.0, 4.0]]).into_dyn()).unwrap();
        let b = asarray(ndarray::arr1(&[4.0_f64, 10.0]).into_dyn()).unwrap();
        let x1 = solve(&a, &b, false).unwrap();
        let h1 = Array::from_core(x1).unwrap().to_host::<f64>().unwrap();
        assert_eq!(h1.shape(), &[2]);
        let v1: Vec<f64> = h1.iter().copied().collect();
        assert!((v1[0] - 2.0).abs() < 1e-12 && (v1[1] - 2.0).abs() < 1e-12);

        let x2 = solve_triangular(&a, &b, true, false, false).unwrap();
        let h2 = Array::from_core(x2).unwrap().to_host::<f64>().unwrap();
        assert_eq!(h2.shape(), &[2]);
        let v2: Vec<f64> = h2.iter().copied().collect();
        assert!((v2[0] - 2.0).abs() < 1e-12 && (v2[1] - 2.0).abs() < 1e-12);
    }
}
