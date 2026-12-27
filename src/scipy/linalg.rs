//! Port of `jax/scipy/linalg.py` (dense linear algebra over host arrays).
//!
//! Batched inputs use the source convention: the matrices are the last two
//! axes (`a.shape[-2:]`) and the leading axes are batch dimensions. Computations
//! run in `f64` and are cast back to the input dtype.

use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, num_to_f64};
use crate::_src::linalg_adapter;


fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}


/// Complex data of a host array as `Complex64` values (real arrays become `im = 0`).
fn complex_data(array: &HostArray) -> Vec<num_complex::Complex64> {
    use crate::_src::host_array::HostStorage;
    match array.storage() {
        HostStorage::C64(values) => values
            .iter()
            .map(|z| num_complex::Complex64::new(z.re as f64, z.im as f64))
            .collect(),
        HostStorage::C128(values) => values.clone(),
        other => crate::_src::host_array::storage_to_nums(other)
            .into_iter()
            .map(|value| {
                num_complex::Complex64::new(crate::_src::host_array::num_to_f64(value), 0.0)
            })
            .collect(),
    }
}

/// Hermitian Cholesky factorization; `None` when the matrix is not positive definite.
fn cholesky_lower_hermitian(
    matrix: &[num_complex::Complex64],
    n: usize,
) -> Option<Vec<num_complex::Complex64>> {
    use num_complex::Complex64;
    let mut factor = vec![Complex64::new(0.0, 0.0); n * n];
    for row in 0..n {
        for column in 0..=row {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..column {
                sum += factor[row * n + k] * factor[column * n + k].conj();
            }
            if row == column {
                let diagonal = matrix[row * n + row] - sum;
                if diagonal.re <= 0.0 || !diagonal.im.abs().is_finite() {
                    return None;
                }
                factor[row * n + row] = Complex64::new(diagonal.re.sqrt(), 0.0);
            } else {
                let pivot = factor[column * n + column].re;
                if pivot == 0.0 {
                    return None;
                }
                factor[row * n + column] =
                    (matrix[row * n + column] - sum) / Complex64::new(pivot, 0.0);
            }
        }
    }
    Some(factor)
}


/// `0.5 * (x + x^T)` in f32 — Python's `symmetrize` before the factorization.
fn symmetrize_real_f32(matrix: &[f32], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * n);
    for row in 0..n {
        for column in 0..n {
            out.push((matrix[row * n + column] + matrix[column * n + row]) * 0.5);
        }
    }
    out
}

/// `0.5 * (x + x^T)` in f64.
fn symmetrize_real(matrix: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * n);
    for row in 0..n {
        for column in 0..n {
            out.push((matrix[row * n + column] + matrix[column * n + row]) * 0.5);
        }
    }
    out
}

/// `0.5 * (x + x^H)` for complex matrices.
fn symmetrize_hermitian(
    matrix: &[num_complex::Complex64],
    n: usize,
) -> Vec<num_complex::Complex64> {
    let mut out = Vec::with_capacity(n * n);
    for row in 0..n {
        for column in 0..n {
            out.push((matrix[row * n + column] + matrix[column * n + row].conj()) * 0.5);
        }
    }
    out
}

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

fn float_data(array: &HostArray) -> Vec<f64> {
    match array.storage() {
        crate::_src::host_array::HostStorage::F64(values) => values.clone(),
        crate::_src::host_array::HostStorage::F32(values) => {
            values.iter().map(|&v| f64::from(v)).collect()
        }
        other => crate::_src::host_array::storage_to_nums(other)
            .into_iter()
            .map(num_to_f64)
            .collect(),
    }
}

fn build(values: Vec<f64>, shape: &[usize], dtype: DType) -> CoreIrValue {
    let storage = match dtype {
        DType::Float64 | DType::Complex128 => crate::_src::host_array::HostStorage::F64(values),
        _ => crate::_src::host_array::HostStorage::F32(values.into_iter().map(|v| v as f32).collect()),
    };
    Arc::new(
        HostArray::from_storage(shape.to_vec(), storage)
            .expect("linalg result shape matches the buffer"),
    ) as CoreIrValue
}

/// Complex LU with partial pivoting (`complex64` math).
fn lu_decompose_complex(
    matrix: &[num_complex::Complex64],
    m: usize,
    n: usize,
) -> (Vec<num_complex::Complex64>, Vec<usize>, Vec<usize>) {
    let mut lu = matrix.to_vec();
    let mut perm: Vec<usize> = (0..m).collect();
    let mut swaps: Vec<usize> = Vec::with_capacity(m.min(n));
    let steps = m.min(n);
    for column in 0..steps {
        let mut pivot = column;
        let mut best = lu[column * n + column].norm();
        for row in column + 1..m {
            let candidate = lu[row * n + column].norm();
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        swaps.push(pivot);
        if pivot != column {
            for k in 0..n {
                lu.swap(column * n + k, pivot * n + k);
            }
            perm.swap(column, pivot);
        }
        let diagonal = lu[column * n + column];
        if diagonal.norm() == 0.0 {
            continue;
        }
        for row in column + 1..m {
            let factor = lu[row * n + column] / diagonal;
            lu[row * n + column] = factor;
            for k in column + 1..n {
                let column_value = lu[column * n + k];
                lu[row * n + k] -= factor * column_value;
            }
        }
    }
    (lu, perm, swaps)
}

/// Host implementation of `lu_p`: returns `(packed LU, 0-based pivots, permutation)`.
pub(crate) fn lu_host(input: &HostArray) -> Result<Vec<HostArray>, CoreIrError> {
    let shape = input.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Input 0 to lu must have rank at least 2, but got shape={shape:?}"
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch_shape = &shape[..shape.len() - 2];
    let batch_count: usize = batch_shape.iter().product();
    let mut piv_shape = batch_shape.to_vec();
    piv_shape.push(k);
    let mut perm_shape = batch_shape.to_vec();
    perm_shape.push(m);
    let dtype = input.dtype();
    match dtype {
        DType::Float32 | DType::Float64 => {
            let data = float_data(input);
            let mut packed = Vec::with_capacity(batch_count * m * n);
            let mut pivots = Vec::with_capacity(batch_count * k);
            let mut perms = Vec::with_capacity(batch_count * m);
            for block in 0..batch_count {
                let block_data = &data[block * m * n..(block + 1) * m * n];
                let (lu, perm, swaps, _sign) = lu_decompose(block_data, m, n);
                packed.extend(lu);
                pivots.extend(swaps.iter().map(|&p| p as i32));
                perms.extend(perm.iter().map(|&p| p as i32));
            }
            let packed_array = host_from_f64(packed, &shape, dtype)?;
            Ok(vec![
                packed_array,
                HostArray::from_storage(
                    piv_shape,
                    crate::_src::host_array::HostStorage::I32(pivots),
                )
                .map_err(|e| value_error(e.to_string()))?,
                HostArray::from_storage(
                    perm_shape,
                    crate::_src::host_array::HostStorage::I32(perms),
                )
                .map_err(|e| value_error(e.to_string()))?,
            ])
        }
        DType::Complex64 | DType::Complex128 => {
            let data = complex_data(input);
            let mut packed = Vec::with_capacity(batch_count * m * n);
            let mut pivots = Vec::with_capacity(batch_count * k);
            let mut perms = Vec::with_capacity(batch_count * m);
            for block in 0..batch_count {
                let block_data = &data[block * m * n..(block + 1) * m * n];
                let (lu, perm, swaps) = lu_decompose_complex(block_data, m, n);
                packed.extend(lu);
                pivots.extend(swaps.iter().map(|&p| p as i32));
                perms.extend(perm.iter().map(|&p| p as i32));
            }
            let packed_array = host_from_complex(packed, &shape, dtype)?;
            Ok(vec![
                packed_array,
                HostArray::from_storage(
                    piv_shape,
                    crate::_src::host_array::HostStorage::I32(pivots),
                )
                .map_err(|e| value_error(e.to_string()))?,
                HostArray::from_storage(
                    perm_shape,
                    crate::_src::host_array::HostStorage::I32(perms),
                )
                .map_err(|e| value_error(e.to_string()))?,
            ])
        }
        other => Err(value_error(format!(
            "lu host eval requires a float/complex matrix, got {other:?}"
        ))),
    }
}

fn host_from_f64(values: Vec<f64>, shape: &[usize], dtype: DType) -> Result<HostArray, CoreIrError> {
    use crate::_src::host_array::HostStorage;
    let storage = match dtype {
        DType::Float64 => HostStorage::F64(values),
        DType::Float32 => HostStorage::F32(values.into_iter().map(|v| v as f32).collect()),
        other => return Err(value_error(format!("unsupported host dtype {other:?}"))),
    };
    HostArray::from_storage(shape.to_vec(), storage).map_err(|e| value_error(e.to_string()))
}

fn host_from_complex(
    values: Vec<num_complex::Complex64>,
    shape: &[usize],
    dtype: DType,
) -> Result<HostArray, CoreIrError> {
    use crate::_src::host_array::HostStorage;
    let storage = if dtype == DType::Complex128 {
        HostStorage::C128(values)
    } else {
        HostStorage::C64(
            values
                .into_iter()
                .map(|z| num_complex::Complex32::new(z.re as f32, z.im as f32))
                .collect(),
        )
    };
    HostArray::from_storage(shape.to_vec(), storage).map_err(|e| value_error(e.to_string()))
}

/// Host `geqrf` factorization: returns `(packed_reflectors, taus)`.
pub(crate) fn geqrf_host(input: &HostArray) -> Result<Vec<HostArray>, CoreIrError> {
    let shape = input.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Input 0 to geqrf must have rank at least 2, but got shape={shape:?}"
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch_shape = &shape[..shape.len() - 2];
    let batch_count: usize = batch_shape.iter().product();
    let mut tau_shape = batch_shape.to_vec();
    tau_shape.push(k);
    let dtype = input.dtype();
    match dtype {
        DType::Float32 | DType::Float64 => {
            let mut data = float_data(input);
            let mut taus = vec![0.0f64; batch_count * k];
            for b in 0..batch_count {
                let block = &mut data[b * m * n..(b + 1) * m * n];
                let tau = &mut taus[b * k..(b + 1) * k];
                for j in 0..k {
                    if m - j <= 1 {
                        tau[j] = 0.0;
                        continue;
                    }
                    let mut norm2 = 0.0;
                    for r in j..m {
                        norm2 += block[r * n + j] * block[r * n + j];
                    }
                    let norm = norm2.sqrt();
                    if norm == 0.0 {
                        tau[j] = 0.0;
                        continue;
                    }
                    let alpha = block[j * n + j];
                    let beta = if alpha >= 0.0 { -norm } else { norm };
                    let tau_j = (beta - alpha) / beta;
                    tau[j] = tau_j;
                    let denom = alpha - beta;
                    let mut v = vec![0.0f64; m - j];
                    v[0] = 1.0;
                    for r in (j + 1)..m {
                        v[r - j] = block[r * n + j] / denom;
                    }
                    block[j * n + j] = beta;
                    for r in (j + 1)..m {
                        block[r * n + j] = v[r - j];
                    }
                    if tau_j != 0.0 {
                        for c in (j + 1)..n {
                            let mut dot = 0.0;
                            for r in j..m {
                                dot += v[r - j] * block[r * n + c];
                            }
                            let scale = tau_j * dot;
                            for r in j..m {
                                block[r * n + c] -= scale * v[r - j];
                            }
                        }
                    }
                }
            }
            Ok(vec![
                host_from_f64(data, &shape, dtype)?,
                host_from_f64(taus, &tau_shape, dtype)?,
            ])
        }
        DType::Complex64 | DType::Complex128 => {
            let mut data = complex_data(input);
            let mut taus = vec![num_complex::Complex64::new(0.0, 0.0); batch_count * k];
            for b in 0..batch_count {
                let block = &mut data[b * m * n..(b + 1) * m * n];
                let tau = &mut taus[b * k..(b + 1) * k];
                for j in 0..k {
                    if m - j <= 1 {
                        tau[j] = num_complex::Complex64::new(0.0, 0.0);
                        continue;
                    }
                    let mut norm2 = 0.0;
                    for r in j..m {
                        norm2 += block[r * n + j].norm_sqr();
                    }
                    let norm = norm2.sqrt();
                    if norm == 0.0 {
                        tau[j] = num_complex::Complex64::new(0.0, 0.0);
                        continue;
                    }
                    let alpha = block[j * n + j];
                    let phase = if alpha.norm() > 0.0 {
                        alpha / alpha.norm()
                    } else {
                        num_complex::Complex64::new(1.0, 0.0)
                    };
                    let beta = -phase * norm;
                    let tau_j = (beta - alpha) / beta;
                    tau[j] = tau_j;
                    let denom = alpha - beta;
                    let mut v = vec![num_complex::Complex64::new(0.0, 0.0); m - j];
                    v[0] = num_complex::Complex64::new(1.0, 0.0);
                    for r in (j + 1)..m {
                        v[r - j] = block[r * n + j] / denom;
                    }
                    block[j * n + j] = beta;
                    for r in (j + 1)..m {
                        block[r * n + j] = v[r - j];
                    }
                    if tau_j.norm() != 0.0 {
                        for c in (j + 1)..n {
                            let mut dot = num_complex::Complex64::new(0.0, 0.0);
                            for r in j..m {
                                dot += v[r - j].conj() * block[r * n + c];
                            }
                            let scale = tau_j * dot;
                            for r in j..m {
                                block[r * n + c] -= scale * v[r - j];
                            }
                        }
                    }
                }
            }
            Ok(vec![
                host_from_complex(data, &shape, dtype)?,
                host_from_complex(taus, &tau_shape, dtype)?,
            ])
        }
        other => Err(value_error(format!(
            "geqrf host eval requires a float/complex matrix, got {other:?}"
        ))),
    }
}

/// Host `geqp3` (column-pivoted Householder QR) for real float arrays.
pub(crate) fn geqp3_host(
    input: &HostArray,
    jpvt: &HostArray,
) -> Result<Vec<HostArray>, CoreIrError> {
    let shape = input.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Input 0 to geqp3 must have rank at least 2, but got shape={shape:?}"
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch_shape = &shape[..shape.len() - 2];
    let batch_count: usize = batch_shape.iter().product();
    let dtype = input.dtype();
    if !matches!(dtype, DType::Float32 | DType::Float64) {
        return Err(value_error(format!(
            "geqp3 host eval requires a float matrix, got {dtype:?}"
        )));
    }
    let mut data = float_data(input);
    let mut taus_all = vec![0.0f64; batch_count * k];
    let mut jpvt_out = vec![0i32; batch_count * n];
    for b in 0..batch_count {
        let block = &mut data[b * m * n..(b + 1) * m * n];
        let tau = &mut taus_all[b * k..(b + 1) * k];
        let jout = &mut jpvt_out[b * n..(b + 1) * n];
        let mut perm: Vec<usize> = (0..n).collect();
        let mut col_norm = vec![0.0f64; n];
        for c in 0..n {
            let mut sum = 0.0;
            for r in 0..m {
                sum += block[r * n + c] * block[r * n + c];
            }
            col_norm[c] = sum;
        }
        for j in 0..k {
            let mut pivot = j;
            let mut best = col_norm[j];
            for c in (j + 1)..n {
                if col_norm[c] > best {
                    best = col_norm[c];
                    pivot = c;
                }
            }
            if pivot != j {
                for r in 0..m {
                    block.swap(r * n + j, r * n + pivot);
                }
                perm.swap(j, pivot);
                col_norm.swap(j, pivot);
            }
            let mut tau_j = 0.0;
            if m - j > 1 {
                let mut norm2 = 0.0;
                for r in j..m {
                    norm2 += block[r * n + j] * block[r * n + j];
                }
                let norm = norm2.sqrt();
                if norm != 0.0 {
                    let alpha = block[j * n + j];
                    let beta = if alpha >= 0.0 { -norm } else { norm };
                    tau_j = (beta - alpha) / beta;
                    let denom = alpha - beta;
                    let mut v = vec![0.0f64; m - j];
                    v[0] = 1.0;
                    for r in (j + 1)..m {
                        v[r - j] = block[r * n + j] / denom;
                    }
                    block[j * n + j] = beta;
                    for r in (j + 1)..m {
                        block[r * n + j] = v[r - j];
                    }
                    if tau_j != 0.0 {
                        for c in (j + 1)..n {
                            let mut dot = 0.0;
                            for r in j..m {
                                dot += v[r - j] * block[r * n + c];
                            }
                            let scale = tau_j * dot;
                            for r in j..m {
                                block[r * n + c] -= scale * v[r - j];
                            }
                        }
                    }
                }
            }
            tau[j] = tau_j;
            for c in (j + 1)..n {
                let mut sum = 0.0;
                for r in (j + 1)..m {
                    sum += block[r * n + c] * block[r * n + c];
                }
                col_norm[c] = sum;
            }
        }
        for c in 0..n {
            jout[c] = perm[c] as i32 + 1;
        }
    }
    let mut tau_shape = batch_shape.to_vec();
    tau_shape.push(k);
    let r_array = host_from_f64(data, &shape, dtype)?;
    let jpvt_array = HostArray::from_storage(
        jpvt.shape().to_vec(),
        crate::_src::host_array::HostStorage::I32(jpvt_out),
    )
    .map_err(|e| value_error(e.to_string()))?;
    let tau_array = host_from_f64(taus_all, &tau_shape, dtype)?;
    let _ = jpvt;
    Ok(vec![r_array, jpvt_array, tau_array])
}

/// Host `householder_product` (`orgqr`/`ungqr`): builds Q from packed reflectors.
pub(crate) fn householder_product_host(
    a: &HostArray,
    taus: &HostArray,
) -> Result<HostArray, CoreIrError> {
    let shape = a.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Input 0 to householder_product must have rank at least 2, but got shape={shape:?}"
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    if m < n {
        return Err(value_error(format!(
            "The first argument to householder_product must have at least as many rows as columns, got shape {shape:?}"
        )));
    }
    let tau_shape = taus.shape().to_vec();
    let k = tau_shape.last().copied().unwrap_or(0);
    if k > m.min(n) {
        return Err(value_error(
            "The second argument to householder_product must not have more rows than the minimum of the first argument's rows and columns.",
        ));
    }
    let batch_shape = &shape[..shape.len() - 2];
    let batch_count: usize = batch_shape.iter().product();
    let dtype = a.dtype();
    match dtype {
        DType::Float32 | DType::Float64 => {
            let source = float_data(a);
            let tau_data = float_data(taus);
            let mut out = vec![0.0f64; batch_count * m * n];
            for b in 0..batch_count {
                let src = &source[b * m * n..(b + 1) * m * n];
                let tau = &tau_data[b * k..(b + 1) * k];
                let q = &mut out[b * m * n..(b + 1) * m * n];
                for r in 0..m {
                    for c in 0..n {
                        if r == c {
                            q[r * n + c] = 1.0;
                        }
                    }
                }
                for j in (0..k).rev() {
                    let mut v = vec![0.0f64; m - j];
                    v[0] = 1.0;
                    for r in (j + 1)..m {
                        v[r - j] = src[r * n + j];
                    }
                    for c in 0..n {
                        let mut dot = 0.0;
                        for r in j..m {
                            dot += v[r - j] * q[r * n + c];
                        }
                        let scale = tau[j] * dot;
                        for r in j..m {
                            q[r * n + c] -= scale * v[r - j];
                        }
                    }
                }
            }
            host_from_f64(out, &shape, dtype)
        }
        DType::Complex64 | DType::Complex128 => {
            let source = complex_data(a);
            let tau_data = complex_data(taus);
            let mut out = vec![num_complex::Complex64::new(0.0, 0.0); batch_count * m * n];
            for b in 0..batch_count {
                let src = &source[b * m * n..(b + 1) * m * n];
                let tau = &tau_data[b * k..(b + 1) * k];
                let q = &mut out[b * m * n..(b + 1) * m * n];
                for r in 0..m {
                    if r < n {
                        q[r * n + r] = num_complex::Complex64::new(1.0, 0.0);
                    }
                }
                for j in (0..k).rev() {
                    let mut v = vec![num_complex::Complex64::new(0.0, 0.0); m - j];
                    v[0] = num_complex::Complex64::new(1.0, 0.0);
                    for r in (j + 1)..m {
                        v[r - j] = src[r * n + j];
                    }
                    for c in 0..n {
                        let mut dot = num_complex::Complex64::new(0.0, 0.0);
                        for r in j..m {
                            dot += v[r - j].conj() * q[r * n + c];
                        }
                        let scale = tau[j] * dot;
                        for r in j..m {
                            q[r * n + c] -= scale * v[r - j];
                        }
                    }
                }
            }
            host_from_complex(out, &shape, dtype)
        }
        other => Err(value_error(format!(
            "householder_product host eval requires a float/complex matrix, got {other:?}"
        ))),
    }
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

/// Lower Cholesky factor (row-major `n x n`) delegated to `faer` via `linalg_adapter`.
fn cholesky_lower(matrix: &[f64], n: usize) -> Option<Vec<f64>> {
    linalg_adapter::cholesky_lower(matrix, n)
}

/// LU decomposition with partial pivoting: returns `(lu, perm, sign)` where
/// `perm[row]` is the original row now occupying `row`.
///
/// ponytail: hand-written because `jax.scipy.linalg.lu` accepts rectangular
/// `[m, n]` and faer 0.24's `partial_piv_lu` is square-only. Use faer's
/// `PartialPivLu` (through `linalg_adapter`) if rectangular `lu` leaves scope.
fn lu_decompose(matrix: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<usize>, Vec<usize>, f64) {
    let mut lu = matrix.to_vec();
    let mut perm: Vec<usize> = (0..m).collect();
    let mut swaps: Vec<usize> = Vec::with_capacity(m.min(n));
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
        swaps.push(pivot);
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
    (lu, perm, swaps, sign)
}

fn prom_clone(v: &CoreIrValue) -> CoreIrValue {
    CoreIrValue::clone(v)
}

/// Host `eigh` primitive: returns `(v, w)` with eigenvalues ascending.
pub(crate) fn eigh_host(
    input: &HostArray,
    lower: bool,
) -> Result<Vec<HostArray>, CoreIrError> {
    let shape = input.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
        return Err(value_error(format!(
            "Argument to eigh must have shape [..., n, n], got {shape:?}"
        )));
    }
    let n = shape[shape.len() - 1];
    let batch_shape = &shape[..shape.len() - 2];
    let batch_count: usize = batch_shape.iter().product();
    let dtype = input.dtype();
    let (w_dtype, v_storage_values, w_values) = match dtype {
        DType::Float32 | DType::Float64 => {
            let data = float_data(input);
            let mut vectors = Vec::with_capacity(batch_count * n * n);
            let mut values = Vec::with_capacity(batch_count * n);
            for block in 0..batch_count {
                let raw = &data[block * n * n..(block + 1) * n * n];
                let mut symmetric = vec![0.0f64; n * n];
                for row in 0..n {
                    for column in 0..n {
                        let value = if row == column || (row > column) == lower {
                            raw[row * n + column]
                        } else {
                            raw[column * n + row]
                        };
                        symmetric[row * n + column] = value;
                    }
                }
                let (eigenvalues, eigenvectors) = symmetric_eigen(&symmetric, n);
                values.extend(eigenvalues);
                vectors.extend(eigenvectors);
            }
            let w_shape_data = (dtype, vectors, values);
            (dtype, w_shape_data.1, w_shape_data.2)
        }
        DType::Complex64 | DType::Complex128 => {
            return Err(value_error(
                "eigh host eval for complex dtypes is not implemented yet",
            ));
        }
        other => {
            return Err(value_error(format!(
                "eigh does not accept dtype {other:?}"
            )));
        }
    };
    let mut v_shape = batch_shape.to_vec();
    v_shape.push(n);
    v_shape.push(n);
    let mut w_shape = batch_shape.to_vec();
    w_shape.push(n);
    let v = host_from_f64(v_storage_values, &v_shape, dtype)?;
    let w = host_from_f64(w_values, &w_shape, w_dtype)?;
    Ok(vec![v, w])
}

/// `jax.scipy.linalg.cholesky`.
fn cholesky_core(a: &CoreIrValue, lower: bool) -> Result<CoreIrValue, CoreIrError> {
    if crate::_src::api::is_traced_value(a) {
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
        return if lower {
            Ok(factor)
        } else {
            crate::_src::lax::linalg::conj_last_two(&factor)
        };
    }
    let array = host(a)?;
    let (batch, n, m) = matrix_shape(array)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    if let crate::_src::host_array::HostStorage::F32(data) = array.storage() {
        let mut output = Vec::with_capacity(data.len());
        let block_size = n * n;
        for block in 0..data.len() / block_size.max(1) {
            // Python symmetrizes first: `0.5 * (x + x^H)`.
            let symmetrized =
                symmetrize_real_f32(&data[block * block_size..(block + 1) * block_size], n);
            let mat = linalg_adapter::mat_ref_from_row_major_f32(&symmetrized, n, n);
            match mat.llt(faer::Side::Lower) {
                Ok(chol) => {
                    let l = chol.L();
                    if lower {
                        for row in 0..n {
                            for column in 0..n {
                                output.push(l[(row, column)]);
                            }
                        }
                    } else {
                        for row in 0..n {
                            for column in 0..n {
                                output.push(l[(column, row)]);
                            }
                        }
                    }
                }
                // Python (LAPACK/Eigen) leaves the lower triangle NaN and zeroes the rest.
                Err(_) => {
                    for row in 0..n {
                        for column in 0..n {
                            output.push(if column <= row { f32::NAN } else { 0.0 });
                        }
                    }
                }
            }
        }
        let mut shape = batch;
        shape.push(n);
        shape.push(n);
        return Ok(Arc::new(
            HostArray::from_storage(shape, crate::_src::host_array::HostStorage::F32(output))
                .expect("cholesky f32 shape matches"),
        ) as CoreIrValue);
    }
    if matches!(
        array.dtype(),
        DType::Complex64 | DType::Complex128
    ) {
        // Hermitian Cholesky: `L[i][j] = (A[i][j] - sum_k L[i][k] conj(L[j][k])) / L[j][j]`.
        let data = complex_data(array);
        let mut output: Vec<num_complex::Complex64> = Vec::with_capacity(data.len());
        for block in 0..data.len() / (n * n).max(1) {
            let matrix = symmetrize_hermitian(
                &data[block * n * n..(block + 1) * n * n],
                n,
            );
            let factor = cholesky_lower_hermitian(&matrix, n);
            match factor {
                Some(factor) => {
                    for row in 0..n {
                        for column in 0..n {
                            output.push(if lower {
                                factor[row * n + column]
                            } else {
                                factor[column * n + row].conj()
                            });
                        }
                    }
                }
                None => {
                    for row in 0..n {
                        for column in 0..n {
                            output.push(if column <= row {
                                num_complex::Complex64::new(f64::NAN, f64::NAN)
                            } else {
                                num_complex::Complex64::new(0.0, 0.0)
                            });
                        }
                    }
                }
            }
        }
        let mut shape = batch;
        shape.push(n);
        shape.push(n);
        let storage = if array.dtype() == DType::Complex128 {
            crate::_src::host_array::HostStorage::C128(output)
        } else {
            crate::_src::host_array::HostStorage::C64(
                output
                    .into_iter()
                    .map(|z| num_complex::Complex32::new(z.re as f32, z.im as f32))
                    .collect(),
            )
        };
        return Ok(Arc::new(
            HostArray::from_storage(shape, storage)
                .map_err(|error| value_error(error.to_string()))?,
        ) as CoreIrValue);
    }
    let data = float_data(array);
    let mut output = Vec::with_capacity(data.len());
    for block in 0..data.len() / (n * n).max(1) {
        let matrix = symmetrize_real(&data[block * n * n..(block + 1) * n * n], n);
        match cholesky_lower(&matrix, n) {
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
            // Python (LAPACK/Eigen) leaves the lower triangle NaN and zeroes the rest.
            None => {
                for row in 0..n {
                    for column in 0..n {
                        output.push(if column <= row { f64::NAN } else { 0.0 });
                    }
                }
            }
        }
    }
    let mut shape = batch;
    shape.push(n);
    shape.push(n);
    Ok(build(output, &shape, array.dtype()))
}

/// Host triangular solve kernel (used by host eval of `triangular_solve_p`).
pub(crate) fn solve_triangular_host(
    matrix: &HostArray,
    rhs_array: &HostArray,
    lower: bool,
    transposed: bool,
    unit_diagonal: bool,
) -> Result<HostArray, CoreIrError> {
    let a_shape = matrix.shape().to_vec();
    if a_shape.len() < 2 || a_shape[a_shape.len() - 2] != a_shape[a_shape.len() - 1] {
        return Err(value_error("Input must be square"));
    }
    let n = a_shape[a_shape.len() - 1];
    let batch_shape = &a_shape[..a_shape.len() - 2];
    let rhs_shape = rhs_array.shape().to_vec();
    let (columns, out_shape) = if rhs_shape.len() == a_shape.len()
        && rhs_shape[..rhs_shape.len() - 2] == *batch_shape
        && rhs_shape[rhs_shape.len() - 2] == n
    {
        (rhs_shape[rhs_shape.len() - 1], rhs_shape.clone())
    } else if rhs_shape.len() == a_shape.len() - 1
        && rhs_shape[..rhs_shape.len() - 1] == *batch_shape
        && rhs_shape[rhs_shape.len() - 1] == n
    {
        (1usize, rhs_shape.clone())
    } else {
        return Err(value_error(format!(
            "solve_triangular shapes are incompatible: a is {a_shape:?}, b has shape {rhs_shape:?}"
        )));
    };
    let batch_count: usize = batch_shape.iter().product::<usize>().max(1);
    let data = float_data(matrix);
    let rhs = float_data(rhs_array);
    let mut output = Vec::with_capacity(rhs.len());
    let a_block = n * n;
    let rhs_block = n * columns;
    for b in 0..batch_count {
        let a_blk = &data[b * a_block..(b + 1) * a_block];
        let rhs_blk = &rhs[b * rhs_block..(b + 1) * rhs_block];
        output.extend(linalg_adapter::solve_triangular(
            a_blk,
            n,
            rhs_blk,
            columns,
            lower,
            transposed,
            unit_diagonal,
        ));
    }
    host_from_f64(output, &out_shape, rhs_array.dtype())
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
    let a_shape = crate::_src::numpy::lax_numpy::host_shape(a)?;
    let b_shape = crate::_src::numpy::lax_numpy::host_shape(b)?;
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
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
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

/// Symmetric eigendecomposition with Jacobi rotations.
///
/// Returns `(eigenvalues ascending, eigenvectors)` where the eigenvectors are
/// the columns of the returned matrix (the source's `v`).
fn symmetric_eigen(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mat = linalg_adapter::mat_from_row_major(matrix, n, n);
    let eig = mat
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("faer self_adjoint_eigen converges");
    let s = eig.S().column_vector();
    let eigenvalues: Vec<f64> = (0..s.nrows()).map(|i| s[i]).collect();
    let eigenvectors = linalg_adapter::mat_to_row_major(eig.U());
    (eigenvalues, eigenvectors)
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
    let shape = crate::_src::numpy::lax_numpy::host_shape(&promoted)?;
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

/// SVD delegated to `faer::Mat::svd` / `thin_svd` (SIMD + library-managed parallelism).
fn compute_svd(
    matrix: &[f64],
    m: usize,
    n: usize,
    full_matrices: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mat = linalg_adapter::mat_from_row_major(matrix, m, n);
    let svd = mat.svd().expect("faer svd converges");
    let s_diag = svd.S().column_vector();
    let s: Vec<f64> = (0..s_diag.nrows()).map(|i| s_diag[i]).collect();
    let u_mat = svd.U();
    let u_cols = if full_matrices { m } else { s.len() };
    let mut u = Vec::with_capacity(m * u_cols);
    for row in 0..m {
        for col in 0..u_cols {
            u.push(u_mat[(row, col)]);
        }
    }
    let v = svd.V();
    let vh_rows = if full_matrices { n } else { s.len() };
    let mut vh = Vec::with_capacity(vh_rows * n);
    for row in 0..vh_rows {
        for col in 0..n {
            vh.push(v[(col, row)]);
        }
    }
    (u, s, vh)
}

/// Host SVD primitive eval: returns `[s, u, vt]` (or `[s]` when `!compute_uv`).
pub(crate) fn svd_host(
    input: &HostArray,
    full_matrices: bool,
    compute_uv: bool,
) -> Result<Vec<HostArray>, CoreIrError> {
    let shape = input.shape().to_vec();
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Input 0 to svd must have rank at least 2, but got shape={shape:?}"
        )));
    }
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = m.min(n);
    let batch_shape = &shape[..shape.len() - 2];
    let batch_count: usize = batch_shape.iter().product();
    let dtype = input.dtype();
    let real_dtype = if matches!(dtype, DType::Complex64 | DType::Complex128) {
        return Err(value_error(
            "svd host eval for complex dtypes is not implemented yet",
        ));
    } else {
        match dtype {
            DType::Float32 | DType::Float64 => dtype,
            other => {
                return Err(value_error(format!(
                    "svd does not accept dtype {other:?}"
                )))
            }
        }
    };
    let data = float_data(input);
    let u_cols = if full_matrices { m } else { k };
    let vt_rows = if full_matrices { n } else { k };
    let mut all_u = Vec::with_capacity(batch_count * m * u_cols);
    let mut all_s = Vec::with_capacity(batch_count * k);
    let mut all_vt = Vec::with_capacity(batch_count * vt_rows * n);
    for block in 0..batch_count {
        let block_data = &data[block * m * n..(block + 1) * m * n];
        let (u, s, vt) = compute_svd(block_data, m, n, full_matrices);
        all_u.extend(u);
        all_s.extend(s);
        all_vt.extend(vt);
    }
    let mut s_shape = batch_shape.to_vec();
    s_shape.push(k);
    let s_array = host_from_f64(all_s, &s_shape, real_dtype)?;
    if !compute_uv {
        return Ok(vec![s_array]);
    }
    let mut u_shape = batch_shape.to_vec();
    u_shape.push(m);
    u_shape.push(u_cols);
    let mut vt_shape = batch_shape.to_vec();
    vt_shape.push(vt_rows);
    vt_shape.push(n);
    Ok(vec![
        s_array,
        host_from_f64(all_u, &u_shape, dtype)?,
        host_from_f64(all_vt, &vt_shape, dtype)?,
    ])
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

fn matmul_flat(left: &[f64], right: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    linalg_adapter::matmul(left, m, k, right, n)
}

fn identity(n: usize) -> Vec<f64> {
    linalg_adapter::identity_row_major(n)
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

/// `jax.scipy.linalg.expm` (scaling and squaring with a degree-13 PadÃ©
/// approximant).
fn expm_core(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let matrix = host(a)?;
    let (batch, n, m) = matrix_shape(matrix)?;
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let batch_count: usize = batch.iter().product();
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
    Ok(linalg_adapter::solve_lu(denominator, n, numerator, n))
}
/// `jax.scipy.linalg.sqrtm` returning complex matrix square root (matching
/// upstream `jax.scipy.linalg.sqrtm`, which uses complex Schur decomposition).
fn sqrtm_core(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use faer::linalg::solvers::Solve;
    use num_complex::{Complex32, Complex64};

    let matrix = host(a)?;
    let shape = matrix.shape().to_vec();
    if shape.len() != 2 {
        return Err(value_error("sqrtm requires a 2-dimensional square matrix"));
    }
    let (n, m) = (shape[0], shape[1]);
    if n != m {
        return Err(value_error("Input must be square"));
    }
    let data = float_data(matrix);
    let result: Vec<Complex64> = if n == 0 || data.iter().all(|&v| v == 0.0) {
        vec![Complex64::new(0.0, 0.0); n * n]
    } else if n == 1 {
        vec![Complex64::new(data[0], 0.0).sqrt()]
    } else {
        let mat = linalg_adapter::mat_from_row_major(&data, n, n);
        let eig_out = mat.eigen().ok().and_then(|eig| {
            let u = eig.U();
            let s = eig.S().column_vector();
            let sqrt_s: Vec<Complex64> = (0..n).map(|i| s[i].sqrt()).collect();
            let u_c = faer::Mat::<Complex64>::from_fn(n, n, |r, c| u[(r, c)]);
            let det_norm = u_c.determinant().norm();
            if !det_norm.is_finite() || det_norm <= 1e-12 {
                return None;
            }
            // Solve U^T X^T = (U diag(sqrt(s)))^T so X = U diag(sqrt(s)) U^{-1}.
            let u_t = faer::Mat::<Complex64>::from_fn(n, n, |r, c| u[(c, r)]);
            let rhs_t = faer::Mat::<Complex64>::from_fn(n, n, |r, c| u[(c, r)] * sqrt_s[r]);
            let x_t = u_t.partial_piv_lu().solve(&rhs_t);
            let mut out = Vec::with_capacity(n * n);
            for r in 0..n {
                for c in 0..n {
                    out.push(x_t[(c, r)]);
                }
            }
            Some(out)
        });
        if let Some(out) = eig_out {
            out
        } else {
            // Fallback for defective matrices via Denman-Beavers iteration.
            let mut y = data;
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
            y.into_iter().map(|v| Complex64::new(v, 0.0)).collect()
        }
    };
    let storage = if matches!(matrix.dtype(), DType::Float64 | DType::Complex128) {
        crate::_src::host_array::HostStorage::C128(result)
    } else {
        crate::_src::host_array::HostStorage::C64(
            result
                .into_iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect(),
        )
    };
    Ok(Arc::new(
        HostArray::from_storage(vec![n, n], storage).expect("sqrtm result shape matches buffer"),
    ) as CoreIrValue)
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
/// using `faer`'s Cholesky (`llt`) factorization.
pub fn cholesky_solve(a: &[f64], b: &[f64]) -> Result<Vec<f64>, CoreIrError> {
    let n = b.len();
    if a.len() != n * n {
        return Err(value_error("matrix A length must equal n * n"));
    }
    let mat = faer::Mat::from_fn(n, n, |r, c| a[r * n + c]);
    let rhs = faer::Mat::from_fn(n, 1, |r, _| b[r]);
    use faer::linalg::solvers::Solve;
    let chol = mat
        .llt(faer::Side::Lower)
        .map_err(|_| value_error("matrix is not positive definite"))?;
    let sol = chol.solve(&rhs);
    Ok((0..n).map(|r| sol[(r, 0)]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_and_solve_triangular_accept_1d_rhs() {
        let a = Arc::new(
            HostArray::from_storage(
                vec![2, 2],
                crate::_src::host_array::HostStorage::F64(vec![2.0, 0.0, 1.0, 4.0]),
            )
            .unwrap(),
        ) as CoreIrValue;
        let b = Arc::new(HostArray::from_vec_f64(vec![4.0, 10.0])) as CoreIrValue;
        let x1 = solve(&a, &b, false).unwrap();
        let h1 = host(&x1).unwrap();
        assert_eq!(h1.shape(), &[2]);
        let crate::_src::host_array::HostStorage::F64(v1) = h1.storage() else { panic!() };
        assert!((v1[0] - 2.0).abs() < 1e-12 && (v1[1] - 2.0).abs() < 1e-12);

        let x2 = solve_triangular(&a, &b, true, false, false).unwrap();
        let h2 = host(&x2).unwrap();
        assert_eq!(h2.shape(), &[2]);
        let crate::_src::host_array::HostStorage::F64(v2) = h2.storage() else { panic!() };
        assert!((v2[0] - 2.0).abs() < 1e-12 && (v2[1] - 2.0).abs() < 1e-12);
    }
}
