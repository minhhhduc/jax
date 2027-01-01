//! Front-end contract for `jax._src.third_party.scipy.linalg`.
//!
//! Every numeric step is staged through the translated LAX primitives and the
//! native PJRT `schur` lowering; no host array execution or kernel
//! reimplementation is involved. Only the `disp=False` scalar error estimate is
//! read back, because [`FunmResult::error`] is a host `f64` in this API.

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, JaxprParams};
use crate::_src::dtypes::DType;
use crate::_src::lax::{lax, linalg as lax_linalg};
use crate::_src::numpy::{
    array_creation, linalg as jnp_linalg, reductions, tensor_contractions, ufuncs,
};
use crate::_src::numpy::lax_numpy as jnp;

/// Result of the source `disp` switch. `error` is present only when
/// `disp=False`.
#[derive(Clone, Debug)]
pub struct FunmResult {
    pub value: CoreIrValue,
    pub error: Option<f64>,
}

/// Scalar of real floating `dtype` holding `value`.
fn real_const(value: f64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    match dtype {
        DType::Float32 => jnp::scalar_f32(value as f32),
        DType::Float64 => jnp::scalar_f64(value),
        other => Err(value_error(format!(
            "funm requires a real floating dtype, got {other}"
        ))),
    }
}

/// Source `M[row, col]` for a static index pair.
fn element(matrix: &CoreIrValue, row: usize, col: usize) -> Result<CoreIrValue, CoreIrError> {
    let cell = lax::slice(matrix, &[row, col], &[row + 1, col + 1], None)?;
    lax::squeeze(&cell, &[0, 1])
}

/// Source `M[row]` for a static row index.
fn matrix_row(matrix: &CoreIrValue, n: usize, index: usize) -> Result<CoreIrValue, CoreIrError> {
    let row = lax::slice(matrix, &[index, 0], &[index + 1, n], None)?;
    lax::squeeze(&row, &[0])
}

/// Source `M[:, col]` for a static column index.
fn matrix_col(matrix: &CoreIrValue, n: usize, index: usize) -> Result<CoreIrValue, CoreIrError> {
    let col = lax::slice(matrix, &[0, index], &[n, index + 1], None)?;
    lax::squeeze(&col, &[1])
}

/// Source `M.at[row, col].set(value)` for a static index pair.
fn set_element(
    matrix: &CoreIrValue,
    row: usize,
    col: usize,
    value: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let update = lax::reshape(value, &[1, 1])?;
    let args = [
        matrix.clone(),
        update,
        jnp::scalar_i32_val(row as i32)?,
        jnp::scalar_i32_val(col as i32)?,
    ];
    jnp::apply(lax::dynamic_update_slice_p(), &args, JaxprParams::default())
}

/// Source `(jnp.arange(N) >= low) & (jnp.arange(N) < high)` for static bounds.
fn index_window(
    index: &CoreIrValue,
    low: usize,
    high: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let above = lax::ge(index, &jnp::scalar_i32_val(low as i32)?)?;
    let below = lax::lt(index, &jnp::scalar_i32_val(high as i32)?)?;
    lax::bitwise_and(&above, &below)
}

/// Algorithm 11.1.1 from Golub and Van Loan "Matrix Computations", evaluated on
/// the complex Schur factors. The source `lax.fori_loop` bounds are static
/// (`T.shape[0]`), so the translation walks the same index pairs and stages one
/// primitive per source operation.
pub fn _algorithm_11_1_1(
    f: &CoreIrValue,
    t: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let n = jnp::shape(t)?[0];
    let zero = array_creation::zeros(&[], jnp::value_dtype(f)?)?;
    let index = lax::iota(DType::Int32, &[n], 0)?;
    let mut f = f.clone();
    let mut min_denominator = lax::abs(&element(t, 0, 0)?)?;
    for p in 1..n {
        for i in 1..=(n - p) {
            let j = i + p;
            let shift = lax::sub(&element(&f, j - 1, j - 1)?, &element(&f, i - 1, i - 1)?)?;
            let mut s = lax::mul(&element(t, i - 1, j - 1)?, &shift)?;
            let window = index_window(&index, i, j - 1)?;
            let left = lax::dot(
                &jnp::where_(&window, &matrix_row(t, n, i - 1)?, &zero)?,
                &jnp::where_(&window, &matrix_col(&f, n, j - 1)?, &zero)?,
                None,
            )?;
            let right = lax::dot(
                &jnp::where_(&window, &matrix_row(&f, n, i - 1)?, &zero)?,
                &jnp::where_(&window, &matrix_col(t, n, j - 1)?, &zero)?,
                None,
            )?;
            s = lax::add(&s, &lax::sub(&left, &right)?)?;
            let denominator =
                lax::sub(&element(t, j - 1, j - 1)?, &element(t, i - 1, i - 1)?)?;
            let nonzero = lax::ne(&denominator, &zero)?;
            let quotient = lax::div(&s, &denominator)?;
            s = jnp::where_(&nonzero, &quotient, &s)?;
            f = set_element(&f, i - 1, j - 1, &s)?;
            min_denominator = lax::min(&min_denominator, &lax::abs(&denominator)?)?;
        }
    }
    Ok((f, min_denominator))
}

/// Reads the scalar `disp=False` error estimate back from the device.
fn real_scalar(value: &CoreIrValue) -> Result<f64, CoreIrError> {
    let array = crate::Array::from_core(value.clone())?;
    match array.dtype() {
        DType::Float32 => Ok(array
            .to_host::<f32>()?
            .iter()
            .next()
            .copied()
            .unwrap_or(f32::NAN) as f64),
        DType::Float64 => Ok(array
            .to_host::<f64>()?
            .iter()
            .next()
            .copied()
            .unwrap_or(f64::NAN)),
        other => Err(value_error(format!(
            "funm error estimate must be real, got {other}"
        ))),
    }
}

/// Evaluates a matrix-valued function through the Schur decomposition,
/// matching the source `disp` contract.
///
/// The source runs `schur(A_arr)` followed by `rsf2csf(T, Z)`: a real input
/// first produces the real quasi-triangular `T` with its `2x2` blocks, and
/// `rsf2csf` rotates those blocks into the complex Schur form.
pub fn funm<F>(a: &CoreIrValue, func: F, disp: bool) -> Result<FunmResult, CoreIrError>
where
    F: Fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
{
    let a_arr = jnp::asarray(a)?;
    let shape = jnp::shape(&a_arr)?;
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(value_error("expected square array_like input"));
    }

    let (t, z) = lax_linalg::schur(&a_arr, true)?;
    let z = z.ok_or_else(|| value_error("schur did not return Schur vectors"))?;
    let (t, z) = crate::_src::scipy::linalg::rsf2csf_primitives(&t, &z)?;

    let diagonal = jnp::diag(&t, 0)?;
    let f = jnp::diag(&func(&diagonal)?, 0)?;
    let f = jnp::astype(&f, jnp::value_dtype(&t)?)?;

    let (f, min_denominator) = _algorithm_11_1_1(&f, &t)?;
    let f = tensor_contractions::matmul(
        &tensor_contractions::matmul(&z, &f)?,
        &jnp::transpose(&lax::conj(&z)?, None)?,
    )?;

    if disp {
        return Ok(FunmResult { value: f, error: None });
    }

    // Source `F.dtype.char.lower()` selects the epsilon: `'F'` (complex64) takes
    // the float32 eps and `'D'` (complex128) the float64 one. The source's
    // separate `'e'` branch is shadowed by its trailing `else`, which this
    // covers as well.
    let real_dtype = match jnp::value_dtype(&f)? {
        DType::Float32 | DType::Complex64 => DType::Float32,
        _ => DType::Float64,
    };
    let tolerance = match real_dtype {
        DType::Float32 => f32::EPSILON as f64,
        _ => f64::EPSILON,
    };
    let tol = real_const(tolerance, real_dtype)?;
    let min_denominator = jnp::where_(
        &lax::eq(&min_denominator, &real_const(0.0, real_dtype)?)?,
        &tol,
        &min_denominator,
    )?;
    let upper = jnp_linalg::norm(&jnp::triu(&t, 1)?, Some("1"), None, false)?;
    let scaled = lax::mul(&lax::div(&tol, &min_denominator)?, &upper)?;
    let bounded = lax::min(&real_const(1.0, real_dtype)?, &lax::max(&tol, &scaled)?)?;
    let err = jnp::where_(
        &reductions::any(&ufuncs::isinf(&f)?, None, false)?,
        &real_const(f64::INFINITY, real_dtype)?,
        &bounded,
    )?;
    Ok(FunmResult {
        value: f,
        error: Some(real_scalar(&err)?),
    })
}

/// Source-compatible default form of `funm`, where `disp=True`.
pub fn funm_default<F>(a: &CoreIrValue, func: F) -> Result<FunmResult, CoreIrError>
where
    F: Fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
{
    funm(a, func, true)
}

pub use crate::scipy::linalg::*;
