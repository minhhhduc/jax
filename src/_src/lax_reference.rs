//! Port of `jax/_src/lax_reference.py`: reference implementations of lax
//! primitives over host arrays.
//!
//! Scope: the reference math for elementwise, trigonometric, special, bitwise,
//! shape, slicing, padding, broadcasting and contraction operations.
//!
//! External dependencies (user decision): `scipy.special` is replaced by the
//! audited pure-Rust `so-special` crate (f64 math, cast back to the input
//! dtype), and `opt_einsum` by `ndarray-einsum` (ndarray 0.17, matching this
//! crate). NaN/Inf propagation follows NumPy for the translated functions.
//!
//! Provider boundaries, documented rather than stubbed: convolution windows
//! (`conv*`, `reduce_window`), sort/gather (`sort_key_val`, `select_and_gather_add`)
//! and `ragged_dot` still need host-array kernels; they report
//! `NdArrayValueError::UnsupportedOperation`.

use ndarray::ArrayD;
use ndarray_einsum::einsum;
use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use super::dtypes::DType;
use super::ndarray_host::{
    BinOp, NdArrayValue, NdArrayValueError, NdArrayScalar, NdArrayStorage, Num, UnOp, broadcast_shapes,
};

/// Source `np.asarray` for host inputs (identity for arrays).
pub fn asarray(x: &NdArrayValue) -> NdArrayValue {
    x.clone()
}

fn as_f64(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.cast(DType::Float64)
}

fn scalar_f64(value: f64) -> Result<NdArrayValue, NdArrayValueError> {
    NdArrayValue::scalar(NdArrayScalar::F64(value))
}

fn scalar_i64(value: i64) -> Result<NdArrayValue, NdArrayValueError> {
    NdArrayValue::scalar(NdArrayScalar::I64(value))
}

fn fill_like(x: &NdArrayValue, value: NdArrayScalar) -> Result<NdArrayValue, NdArrayValueError> {
    NdArrayValue::full(x.shape().to_vec(), value)
}

/// Source `np.where(cond, x, y)`.
pub fn where_select(
    cond: &NdArrayValue,
    x: &NdArrayValue,
    y: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    NdArrayValue::where_select(cond, x, y)
}

fn cast_like(result: &NdArrayValue, dtype: DType) -> Result<NdArrayValue, NdArrayValueError> {
    result.cast(dtype)
}

// ---------------------------------------------------------------------------
// Elementwise math
// ---------------------------------------------------------------------------

pub fn neg(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.unary(UnOp::Negative)
}

pub fn sign(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.unary(UnOp::Sign)
}

pub fn floor(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    if x.dtype() == DType::Float32 || x.dtype() == DType::Float64 {
        x.unary(UnOp::Floor)
    } else {
        Ok(x.clone())
    }
}

pub fn ceil(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    if x.dtype() == DType::Float32 || x.dtype() == DType::Float64 {
        x.unary(UnOp::Ceil)
    } else {
        Ok(x.clone())
    }
}

/// Source `round`: round-half-away-from-zero via trunc(x + copysign(nextafter(.5, 0))).
pub fn round(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let storage = match x.storage() {
        NdArrayStorage::F32(vals) => {
            let half = nextafter_f32(0.5, 0.0);
            NdArrayStorage::F32(vals.iter().map(|&v| (v + half.copysign(v)).trunc()).collect())
        }
        NdArrayStorage::F64(vals) => {
            let half = nextafter_f64(0.5, 0.0);
            NdArrayStorage::F64(vals.iter().map(|&v| (v + half.copysign(v)).trunc()).collect())
        }
        _ => {
            let dtype = x.dtype();
            let half = nextafter_constant(0.5, 0.0, dtype);
            let result = as_f64(x)?.map_float(|v| (v + half.copysign(v)).trunc())?;
            return cast_like(&result, dtype);
        }
    };
    NdArrayValue::from_storage(x.shape().to_vec(), storage)
}

fn nextafter_constant(from: f64, to: f64, dtype: DType) -> f64 {
    if dtype == DType::Float32 {
        return f64::from(nextafter_f32(from as f32, to as f32));
    }
    nextafter_f64(from, to)
}

pub fn nextafter(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = x.zip_float(y, |from, to| {
        let from32 = from as f32;
        let to32 = to as f32;
        if dtype == DType::Float32 {
            f64::from(nextafter_f32(from32, to32))
        } else {
            nextafter_f64(from, to)
        }
    })?;
    cast_like(&result, dtype)
}

fn nextafter_f64(from: f64, to: f64) -> f64 {
    if from.is_nan() || to.is_nan() {
        return f64::NAN;
    }
    if from == to {
        return to;
    }
    if from == 0.0 {
        return if to > 0.0 {
            f64::from_bits(1)
        } else {
            -f64::from_bits(1)
        };
    }
    let bits = from.to_bits();
    let next = if (to > from) == (from > 0.0) {
        bits + 1
    } else {
        bits - 1
    };
    f64::from_bits(next)
}

fn nextafter_f32(from: f32, to: f32) -> f32 {
    if from.is_nan() || to.is_nan() {
        return f32::NAN;
    }
    if from == to {
        return to;
    }
    if from == 0.0 {
        return if to > 0.0 {
            f32::from_bits(1)
        } else {
            -f32::from_bits(1)
        };
    }
    let bits = from.to_bits();
    let next = if (to > from) == (from > 0.0) {
        bits + 1
    } else {
        bits - 1
    };
    f32::from_bits(next)
}

pub fn is_finite(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.unary(UnOp::IsFinite)
}

fn map_float_or_complex(
    x: &NdArrayValue,
    real_op: impl Fn(f64) -> f64,
    c32_op: impl Fn(Complex32) -> Complex32,
    c64_op: impl Fn(Complex64) -> Complex64,
) -> Result<NdArrayValue, NdArrayValueError> {
    match x.storage() {
        NdArrayStorage::C64(values) => NdArrayValue::from_storage(
            x.shape().to_vec(),
            NdArrayStorage::C64(values.iter().copied().map(c32_op).collect()),
        ),
        NdArrayStorage::C128(values) => NdArrayValue::from_storage(
            x.shape().to_vec(),
            NdArrayStorage::C128(values.iter().copied().map(c64_op).collect()),
        ),
        _ => x.map_float(real_op),
    }
}

macro_rules! complex_unary_fns {
    ($($name:ident => $real_op:expr, $c32_op:expr, $c64_op:expr);* $(;)?) => {
        $(
            pub fn $name(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
                map_float_or_complex(x, $real_op, $c32_op, $c64_op)
            }
        )*
    };
}

complex_unary_fns!(
    exp => f64::exp, Complex32::exp, Complex64::exp;
    exp2 => f64::exp2,
        |z: Complex32| (z * std::f32::consts::LN_2).exp(),
        |z: Complex64| (z * std::f64::consts::LN_2).exp();
    expm1 => f64::exp_m1,
        |z: Complex32| z.exp() - Complex32::new(1.0, 0.0),
        |z: Complex64| z.exp() - Complex64::new(1.0, 0.0);
    log => f64::ln, Complex32::ln, Complex64::ln;
    log2 => f64::log2,
        |z: Complex32| z.ln() / std::f32::consts::LN_2,
        |z: Complex64| z.ln() / std::f64::consts::LN_2;
    log1p => f64::ln_1p,
        |z: Complex32| (z + Complex32::new(1.0, 0.0)).ln(),
        |z: Complex64| (z + Complex64::new(1.0, 0.0)).ln();
);

/// Source `exp2m1` (float64 split for accuracy near zero).
pub fn exp2m1(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let x64 = as_f64(x)?;
    let small = x64
        .unary(UnOp::Abs)?
        .binary(&scalar_f64(0.5)?, BinOp::LessEqual)?;
    let zero = fill_like(&x64, NdArrayScalar::F64(0.0))?;
    let x_small = where_select(&small, &x64, &zero)?;
    let x_large = where_select(&small, &zero, &x64)?;
    let log2 = std::f64::consts::LN_2;
    let small_result = x_small
        .binary(&scalar_f64(log2)?, BinOp::Multiply)?
        .map_float(f64::exp_m1)?;
    let large_result = x_large
        .map_float(f64::exp2)?
        .binary(&scalar_f64(1.0)?, BinOp::Subtract)?;
    let result = where_select(&small, &small_result, &large_result)?;
    cast_like(&result, dtype)
}

/// Source `log2p1`.
pub fn log2p1(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let x64 = as_f64(x)?;
    let small = x64
        .unary(UnOp::Abs)?
        .binary(&scalar_f64(0.5)?, BinOp::LessEqual)?;
    let zero = fill_like(&x64, NdArrayScalar::F64(0.0))?;
    let x_small = where_select(&small, &x64, &zero)?;
    let x_large = where_select(&small, &zero, &x64)?;
    let log2 = std::f64::consts::LN_2;
    let small_result = x_small
        .map_float(f64::ln_1p)?
        .binary(&scalar_f64(log2)?, BinOp::TrueDivide)?;
    let large_result = x_large
        .binary(&scalar_f64(1.0)?, BinOp::Add)?
        .map_float(f64::log2)?;
    let result = where_select(&small, &small_result, &large_result)?;
    cast_like(&result, dtype)
}

complex_unary_fns!(
    tanh => f64::tanh, Complex32::tanh, Complex64::tanh;
    sin => f64::sin, Complex32::sin, Complex64::sin;
    cos => f64::cos, Complex32::cos, Complex64::cos;
    tan => f64::tan, Complex32::tan, Complex64::tan;
    asin => f64::asin, Complex32::asin, Complex64::asin;
    acos => f64::acos, Complex32::acos, Complex64::acos;
    atan => f64::atan, Complex32::atan, Complex64::atan;
    sinh => f64::sinh, Complex32::sinh, Complex64::sinh;
    cosh => f64::cosh, Complex32::cosh, Complex64::cosh;
    asinh => f64::asinh, Complex32::asinh, Complex64::asinh;
    acosh => f64::acosh, Complex32::acosh, Complex64::acosh;
    atanh => f64::atanh, Complex32::atanh, Complex64::atanh;
    sqrt => f64::sqrt, Complex32::sqrt, Complex64::sqrt;
    rsqrt => |value| 1.0 / value.sqrt(),
        |z: Complex32| Complex32::new(1.0, 0.0) / z.sqrt(),
        |z: Complex64| Complex64::new(1.0, 0.0) / z.sqrt();
);

fn zip_complex(
    x: &NdArrayValue,
    y: &NdArrayValue,
    c32_op: impl Fn(Complex32, Complex32) -> Complex32,
    c64_op: impl Fn(Complex64, Complex64) -> Complex64,
) -> Result<NdArrayValue, NdArrayValueError> {
    let shape = broadcast_shapes(x.shape(), y.shape())?;
    let dtype = super::ndarray_host::numpy_promote(x.dtype(), y.dtype())?;
    let left = x.broadcast_to(&shape)?.cast(dtype)?;
    let right = y.broadcast_to(&shape)?.cast(dtype)?;
    let storage = match (left.storage(), right.storage()) {
        (NdArrayStorage::C64(lv), NdArrayStorage::C64(rv)) => NdArrayStorage::C64(
            lv.iter()
                .zip(rv.iter())
                .map(|(&a, &b)| c32_op(a, b))
                .collect(),
        ),
        (NdArrayStorage::C128(lv), NdArrayStorage::C128(rv)) => NdArrayStorage::C128(
            lv.iter()
                .zip(rv.iter())
                .map(|(&a, &b)| c64_op(a, b))
                .collect(),
        ),
        _ => unreachable!("cast to Complex64/Complex128 yields C64/C128 storage"),
    };
    NdArrayValue::from_storage(shape, storage)
}

pub fn atan2(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    if matches!(x.dtype(), DType::Complex64 | DType::Complex128)
        || matches!(y.dtype(), DType::Complex64 | DType::Complex128)
    {
        return zip_complex(
            x,
            y,
            |lhs, rhs| {
                let i = Complex32::i();
                -i * ((rhs + i * lhs) / (rhs * rhs + lhs * lhs).sqrt()).ln()
            },
            |lhs, rhs| {
                let i = Complex64::i();
                -i * ((rhs + i * lhs) / (rhs * rhs + lhs * lhs).sqrt()).ln()
            },
        );
    }
    x.zip_float(y, |left, right| left.atan2(right))
}

pub fn cbrt(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.map_float(f64::cbrt)
}

pub fn square(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    match x.storage() {
        NdArrayStorage::C64(values) => NdArrayValue::from_storage(
            x.shape().to_vec(),
            NdArrayStorage::C64(values.iter().map(|&z| z * z).collect()),
        ),
        NdArrayStorage::C128(values) => NdArrayValue::from_storage(
            x.shape().to_vec(),
            NdArrayStorage::C128(values.iter().map(|&z| z * z).collect()),
        ),
        _ => x.unary(UnOp::Square),
    }
}

pub fn reciprocal(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.unary(UnOp::Reciprocal)
}

/// Source `absolute`/`np.abs`.
pub fn abs(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    match x.storage() {
        NdArrayStorage::C64(values) => NdArrayValue::from_storage(
            x.shape().to_vec(),
            NdArrayStorage::F32(values.iter().map(|z| z.norm()).collect()),
        ),
        NdArrayStorage::C128(values) => NdArrayValue::from_storage(
            x.shape().to_vec(),
            NdArrayStorage::F64(values.iter().map(|z| z.norm()).collect()),
        ),
        _ => x.unary(UnOp::Abs),
    }
}

/// Source `_pi_trig_reduce`.
fn pi_trig_reduce(x: &NdArrayValue) -> Result<(NdArrayValue, NdArrayValue, NdArrayValue), NdArrayValueError> {
    let x64 = as_f64(x)?;
    let two = scalar_f64(2.0)?;
    let t = x64.map_float(|value| value % 2.0)?;
    let k = t.binary(&two, BinOp::Multiply)?.map_float(f64::round)?;
    let half_k = k.binary(&scalar_f64(0.5)?, BinOp::Multiply)?;
    let t_minus_half = t.binary(&half_k, BinOp::Subtract)?;
    let zero = fill_like(&k, NdArrayScalar::F64(0.0))?;
    let k_is_zero = k.binary(&zero, BinOp::Equal)?;
    let r = where_select(&k_is_zero, &t, &t_minus_half)?;
    let k_finite = k.unary(UnOp::IsFinite)?;
    let k_zeroed = where_select(&k_finite, &k, &zero)?;
    let q = k_zeroed
        .cast(DType::Int64)?
        .binary(&scalar_i64(3)?, BinOp::BitwiseAnd)?;
    Ok((t, r, q))
}

fn pi_factor() -> Result<NdArrayValue, NdArrayValueError> {
    scalar_f64(std::f64::consts::PI)
}

/// Source `sinpi`.
pub fn sinpi(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let (t, r, q) = pi_trig_reduce(x)?;
    let theta = r.binary(&pi_factor()?, BinOp::Multiply)?;
    let odd = q
        .binary(&scalar_i64(1)?, BinOp::BitwiseAnd)?
        .binary(&scalar_i64(0)?, BinOp::NotEqual)?;
    let res = where_select(
        &odd,
        &theta.map_float(f64::cos)?,
        &theta.map_float(f64::sin)?,
    )?;
    let bit = q
        .binary(&scalar_i64(2)?, BinOp::BitwiseAnd)?
        .binary(&scalar_i64(0)?, BinOp::NotEqual)?;
    let res = where_select(
        &bit,
        &res.binary(&scalar_f64(-1.0)?, BinOp::Multiply)?,
        &res,
    )?;
    let one = scalar_f64(1.0)?;
    let t_is_one = t.unary(UnOp::Abs)?.binary(&one, BinOp::Equal)?;
    let signed_zero = t.zip_float(&fill_like(&t, NdArrayScalar::F64(0.0))?, |t_value, _| {
        0.0f64.copysign(t_value)
    })?;
    let res = where_select(&t_is_one, &signed_zero, &res)?;
    cast_like(&res, dtype)
}

/// Source `cospi`.
pub fn cospi(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let (t, r, q) = pi_trig_reduce(x)?;
    let theta = r.binary(&pi_factor()?, BinOp::Multiply)?;
    let odd = q
        .binary(&scalar_i64(1)?, BinOp::BitwiseAnd)?
        .binary(&scalar_i64(0)?, BinOp::NotEqual)?;
    let res = where_select(
        &odd,
        &theta.map_float(f64::sin)?,
        &theta.map_float(f64::cos)?,
    )?;
    let one_or_two = q
        .binary(&scalar_i64(1)?, BinOp::Equal)?
        .binary(&q.binary(&scalar_i64(2)?, BinOp::Equal)?, BinOp::LogicalOr)?;
    let res = where_select(
        &one_or_two,
        &res.binary(&scalar_f64(-1.0)?, BinOp::Multiply)?,
        &res,
    )?;
    let abs_t = t.unary(UnOp::Abs)?;
    let at_half = abs_t.binary(&scalar_f64(0.5)?, BinOp::Equal)?.binary(
        &abs_t.binary(&scalar_f64(1.5)?, BinOp::Equal)?,
        BinOp::LogicalOr,
    )?;
    let res = where_select(&at_half, &fill_like(&res, NdArrayScalar::F64(0.0))?, &res)?;
    cast_like(&res, dtype)
}

/// Source `tanpi`.
pub fn tanpi(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let (t, r, q) = pi_trig_reduce(x)?;
    let at = t.unary(UnOp::Abs)?;
    let tan_r = r
        .binary(&pi_factor()?, BinOp::Multiply)?
        .map_float(f64::tan)?;
    let odd = q
        .binary(&scalar_i64(1)?, BinOp::BitwiseAnd)?
        .binary(&scalar_i64(0)?, BinOp::NotEqual)?;
    let reciprocal = fill_like(&tan_r, NdArrayScalar::F64(1.0))?
        .binary(&tan_r, BinOp::TrueDivide)?
        .binary(&scalar_f64(-1.0)?, BinOp::Multiply)?;
    let mut res = where_select(&odd, &reciprocal, &tan_r)?;
    let copysign_like = |values: &NdArrayValue, factor: f64| -> Result<NdArrayValue, NdArrayValueError> {
        values.zip_float(&fill_like(values, NdArrayScalar::F64(0.0))?, |value, _| {
            factor.copysign(value)
        })
    };
    res = where_select(
        &at.binary(&scalar_f64(1.0)?, BinOp::Equal)?,
        &copysign_like(&t, 0.0)?.map_float(|value| -value)?,
        &res,
    )?;
    res = where_select(
        &at.binary(&scalar_f64(0.5)?, BinOp::Equal)?,
        &copysign_like(&t, f64::INFINITY)?,
        &res,
    )?;
    res = where_select(
        &at.binary(&scalar_f64(1.5)?, BinOp::Equal)?,
        &copysign_like(&t, f64::INFINITY)?.map_float(|value| -value)?,
        &res,
    )?;
    let one_quarter = at.binary(&scalar_f64(0.25)?, BinOp::Equal)?.binary(
        &at.binary(&scalar_f64(1.25)?, BinOp::Equal)?,
        BinOp::LogicalOr,
    )?;
    res = where_select(&one_quarter, &copysign_like(&t, 1.0)?, &res)?;
    let three_quarters = at.binary(&scalar_f64(0.75)?, BinOp::Equal)?.binary(
        &at.binary(&scalar_f64(1.75)?, BinOp::Equal)?,
        BinOp::LogicalOr,
    )?;
    res = where_select(
        &three_quarters,
        &copysign_like(&t, 1.0)?.map_float(|value| -value)?,
        &res,
    )?;
    cast_like(&res, dtype)
}

/// Source `asinpi`.
pub fn asinpi(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = asin(x)?.binary(&pi_factor()?, BinOp::TrueDivide)?;
    cast_like(&result, dtype)
}

/// Source `acospi`.
pub fn acospi(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = acos(x)?.binary(&pi_factor()?, BinOp::TrueDivide)?;
    cast_like(&result, dtype)
}

/// Source `atanpi`.
pub fn atanpi(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = atan(x)?.binary(&pi_factor()?, BinOp::TrueDivide)?;
    cast_like(&result, dtype)
}

/// Source `atan2pi(x, y)`.
pub fn atan2pi(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = atan2(x, y)?.binary(&pi_factor()?, BinOp::TrueDivide)?;
    cast_like(&result, dtype)
}

/// Source `logistic`.
pub fn logistic(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    if matches!(x.dtype(), DType::Complex64 | DType::Complex128) {
        return map_float_or_complex(
            x,
            |v| 1.0 / (1.0 + (-v).exp()),
            |z| Complex32::new(1.0, 0.0) / (Complex32::new(1.0, 0.0) + (-z).exp()),
            |z| Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) + (-z).exp()),
        );
    }
    let dtype = x.dtype();
    let denom = neg(x)?
        .map_float(f64::exp)?
        .binary(&scalar_f64(1.0)?, BinOp::Add)?;
    let result = fill_like(&denom, NdArrayScalar::F64(1.0))?.binary(&denom, BinOp::TrueDivide)?;
    cast_like(&result, dtype)
}

// ---------------------------------------------------------------------------
// Complex, integer multiply, fma, division/remainder, bit counting
// ---------------------------------------------------------------------------

/// Source `conj`: conjugate plus a `complex64` zero (keeps complex dtype).
pub fn conj(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let conjugated = x.unary(UnOp::Conjugate)?;
    let zero = NdArrayValue::scalar(NdArrayScalar::C64(Complex32::new(0.0, 0.0)))?;
    conjugated.binary(&zero, BinOp::Add)
}

/// Source `np.real` for complex host arrays.
pub fn real(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let storage = match x.storage() {
        NdArrayStorage::C64(values) => NdArrayStorage::F32(values.iter().map(|value| value.re).collect()),
        NdArrayStorage::C128(values) => {
            NdArrayStorage::F64(values.iter().map(|value| value.re).collect())
        }
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "real",
                dtype: other.dtype(),
            });
        }
    };
    NdArrayValue::from_storage(x.shape().to_vec(), storage)
}

/// Source `np.imag` for complex host arrays.
pub fn imag(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let storage = match x.storage() {
        NdArrayStorage::C64(values) => NdArrayStorage::F32(values.iter().map(|value| value.im).collect()),
        NdArrayStorage::C128(values) => {
            NdArrayStorage::F64(values.iter().map(|value| value.im).collect())
        }
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "imag",
                dtype: other.dtype(),
            });
        }
    };
    NdArrayValue::from_storage(x.shape().to_vec(), storage)
}

/// Source `complex(x, y)`: `x + 1j * y`.
pub fn complex(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let shape = broadcast_shapes(x.shape(), y.shape())?;
    let re_dt = if x.dtype() == DType::Float64 || y.dtype() == DType::Float64 {
        DType::Float64
    } else {
        DType::Float32
    };
    let x = x.cast(re_dt)?.broadcast_to(&shape)?;
    let y = y.cast(re_dt)?.broadcast_to(&shape)?;
    let storage = match (x.storage(), y.storage()) {
        (NdArrayStorage::F32(re), NdArrayStorage::F32(im)) => NdArrayStorage::C64(
            re.iter()
                .zip(im.iter())
                .map(|(&r, &i)| Complex32::new(r, i))
                .collect(),
        ),
        (NdArrayStorage::F64(re), NdArrayStorage::F64(im)) => NdArrayStorage::C128(
            re.iter()
                .zip(im.iter())
                .map(|(&r, &i)| num_complex::Complex64::new(r, i))
                .collect(),
        ),
        _ => unreachable!("cast to float32/float64 yields F32/F64 storage"),
    };
    NdArrayValue::from_storage(shape, storage)
}

/// Source `mul`.
pub fn mul(
    x: &NdArrayValue,
    y: &NdArrayValue,
    out_dtype: Option<DType>,
) -> Result<NdArrayValue, NdArrayValueError> {
    match out_dtype {
        Some(dtype) => x.cast(dtype)?.binary(&y.cast(dtype)?, BinOp::Multiply),
        None => x.binary(y, BinOp::Multiply),
    }
}

/// Source `mulhi`: high half of the integer product.
pub fn mulhi(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    if !matches!(
        dtype,
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    ) {
        return Err(NdArrayValueError::Message(format!(
            "mulhi requires integer inputs, got {dtype}"
        )));
    }
    if dtype != y.dtype() {
        return Err(NdArrayValueError::Message(format!(
            "mulhi operands must have the same dtype, got {dtype} and {}",
            y.dtype()
        )));
    }
    let right = y.broadcast_to(x.shape())?;
    let bits = integer_bits(dtype);
    let mut values: Vec<num_bigint::BigInt> = Vec::with_capacity(x.size());
    let left_storage = x.storage();
    let right_storage = right.storage();
    for index in 0..x.size() {
        let (left, right) = (
            integer_at(left_storage, index),
            integer_at(right_storage, index),
        );
        let product = num_bigint::BigInt::from(left) * num_bigint::BigInt::from(right);
        values.push(product >> bits);
    }
    let shape = x.shape().to_vec();
    let mut out = NdArrayValue::zeros(shape, dtype)?;
    {
        let values_nums: Vec<num_bigint::BigInt> = values;
        out = host_from_bigints(&values_nums, &out, dtype)?;
    }
    Ok(out)
}

fn integer_bits(dtype: DType) -> u32 {
    match dtype {
        DType::Int8 | DType::Uint8 => 8,
        DType::Int16 | DType::Uint16 => 16,
        DType::Int32 | DType::Uint32 => 32,
        DType::Int64 | DType::Uint64 => 64,
        _ => 0,
    }
}

fn integer_at(storage: &NdArrayStorage, index: usize) -> i128 {
    match storage {
        NdArrayStorage::I8(values) => i128::from(values[index]),
        NdArrayStorage::I16(values) => i128::from(values[index]),
        NdArrayStorage::I32(values) => i128::from(values[index]),
        NdArrayStorage::I64(values) => i128::from(values[index]),
        NdArrayStorage::U8(values) => i128::from(values[index]),
        NdArrayStorage::U16(values) => i128::from(values[index]),
        NdArrayStorage::U32(values) => i128::from(values[index]),
        NdArrayStorage::U64(values) => i128::from(values[index]),
        other => unreachable!("expected integer storage, found {}", other.dtype()),
    }
}

fn host_from_bigints(
    values: &[num_bigint::BigInt],
    template: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let shape = template.shape().to_vec();
    match dtype {
        DType::Int8 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::I8(to_signed(values, 8)?.into_iter().map(|v| v as i8).collect()),
        )?),
        DType::Int16 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::I16(
                to_signed(values, 16)?
                    .into_iter()
                    .map(|v| v as i16)
                    .collect(),
            ),
        )?),
        DType::Int32 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::I32(
                to_signed(values, 32)?
                    .into_iter()
                    .map(|v| v as i32)
                    .collect(),
            ),
        )?),
        DType::Int64 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::I64(
                to_signed(values, 64)?
                    .into_iter()
                    .map(|v| v as i64)
                    .collect(),
            ),
        )?),
        DType::Uint8 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::U8(
                to_unsigned(values, 8)?
                    .into_iter()
                    .map(|v| v as u8)
                    .collect(),
            ),
        )?),
        DType::Uint16 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::U16(
                to_unsigned(values, 16)?
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
            ),
        )?),
        DType::Uint32 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::U32(
                to_unsigned(values, 32)?
                    .into_iter()
                    .map(|v| v as u32)
                    .collect(),
            ),
        )?),
        DType::Uint64 => Ok(NdArrayValue::from_storage(
            shape,
            NdArrayStorage::U64(
                to_unsigned(values, 64)?
                    .into_iter()
                    .map(|v| v as u64)
                    .collect(),
            ),
        )?),
        other => Err(NdArrayValueError::UnsupportedDtype(other)),
    }
}

fn to_signed(values: &[num_bigint::BigInt], bits: u32) -> Result<Vec<i128>, NdArrayValueError> {
    let modulus = BigInt::from(1) << bits;
    let half = BigInt::from(1) << (bits - 1);
    values
        .iter()
        .map(|value| {
            let mut wrapped = value % &modulus;
            if wrapped < BigInt::from(0) {
                wrapped += &modulus;
            }
            let signed = if wrapped >= half {
                wrapped - &modulus
            } else {
                wrapped
            };
            i128::try_from(signed).map_err(|_| {
                NdArrayValueError::Message("mulhi result does not fit the output dtype".to_owned())
            })
        })
        .collect()
}

fn to_unsigned(values: &[num_bigint::BigInt], bits: u32) -> Result<Vec<u128>, NdArrayValueError> {
    let modulus = BigInt::from(1) << bits;
    values
        .iter()
        .map(|value| {
            let mut wrapped = value % &modulus;
            if wrapped < BigInt::from(0) {
                wrapped += &modulus;
            }
            u128::try_from(wrapped).map_err(|_| {
                NdArrayValueError::Message("mulhi result does not fit the output dtype".to_owned())
            })
        })
        .collect()
}

/// Source `fma`/`fmuladd`: a single-rounding fused multiply-add.
///
/// NumPy emulates the fused rounding with 2Sum/Round-To-Odd in `float64`; the
/// port uses the hardware fused operation of the target dtype, which is also
/// correctly rounded, so results agree for the supported dtypes.
pub fn fma(a: &NdArrayValue, b: &NdArrayValue, c: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = super::ndarray_host::numpy_result_type(&[a.dtype(), b.dtype(), c.dtype()])?;
    let a = a.cast(dtype)?;
    let b = b.cast(dtype)?;
    let c = c.cast(dtype)?;
    let shape = broadcast_shapes(&broadcast_shapes(a.shape(), b.shape())?, c.shape())?;
    let a = a.broadcast_to(&shape)?.cast(dtype)?;
    let b = b.broadcast_to(&shape)?.cast(dtype)?;
    let c = c.broadcast_to(&shape)?.cast(dtype)?;
    let apply =
        |a: &NdArrayValue, b: &NdArrayValue, c: &NdArrayValue| -> Result<NdArrayValue, NdArrayValueError> {
            match dtype {
                DType::Float32 => {
                    let a = f32_values(a)?;
                    let b = f32_values(b)?;
                    let c = f32_values(c)?;
                    let values: Vec<f32> = a
                        .iter()
                        .zip(b.iter())
                        .zip(c.iter())
                        .map(|((a, b), c)| a.mul_add(*b, *c))
                        .collect();
                    NdArrayValue::from_storage(shape.clone(), NdArrayStorage::F32(values))
                }
                DType::Float64 => {
                    let a = f64_values(a)?;
                    let b = f64_values(b)?;
                    let c = f64_values(c)?;
                    let values: Vec<f64> = a
                        .iter()
                        .zip(b.iter())
                        .zip(c.iter())
                        .map(|((a, b), c)| a.mul_add(*b, *c))
                        .collect();
                    NdArrayValue::from_storage(shape.clone(), NdArrayStorage::F64(values))
                }
                other => Err(NdArrayValueError::UnsupportedOperation {
                    operation: "fma",
                    dtype: other,
                }),
            }
        };
    apply(&a, &b, &c)
}

fn f32_values(array: &NdArrayValue) -> Result<Vec<f32>, NdArrayValueError> {
    match array.storage() {
        NdArrayStorage::F32(values) => Ok(values.clone()),
        other => Err(NdArrayValueError::UnsupportedOperation {
            operation: "fma",
            dtype: other.dtype(),
        }),
    }
}

fn f64_values(array: &NdArrayValue) -> Result<Vec<f64>, NdArrayValueError> {
    match array.storage() {
        NdArrayStorage::F64(values) => Ok(values.clone()),
        other => Err(NdArrayValueError::UnsupportedOperation {
            operation: "fma",
            dtype: other.dtype(),
        }),
    }
}

/// Source `div`: integer division truncating toward zero.
pub fn div(lhs: &NdArrayValue, rhs: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    if is_integer_dtype(lhs.dtype()) {
        // XLA `divide` is truncating; a zero divisor yields all-ones (-1 signed, max unsigned).
        let zero = NdArrayValue::zeros(Vec::new(), rhs.dtype())?;
        let divisor_zero = rhs.binary(&zero, BinOp::Equal)?;
        let quotient = lhs.binary(rhs, BinOp::FloorDivide)?;
        let signs_differ = sign(lhs)?.binary(&sign(rhs)?, BinOp::NotEqual)?;
        let remainder = lhs.binary(rhs, BinOp::Remainder)?;
        let remainder_zero = NdArrayValue::zeros(Vec::new(), remainder.dtype())?;
        let has_remainder = remainder.binary(&remainder_zero, BinOp::NotEqual)?;
        let adjust = signs_differ.binary(&has_remainder, BinOp::LogicalAnd)?;
        let one = NdArrayValue::ones(Vec::new(), quotient.dtype())?.cast(quotient.dtype())?;
        let toward_zero = quotient.binary(&one, BinOp::Add)?;
        let truncated = NdArrayValue::where_select(&adjust, &toward_zero, &quotient)?;
        let minus_one = NdArrayValue::zeros(Vec::new(), quotient.dtype())?
            .binary(&one, BinOp::Subtract)?;
        return NdArrayValue::where_select(&divisor_zero, &minus_one, &truncated);
    }
    let dtype = super::ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    lhs.binary(rhs, BinOp::TrueDivide)?.cast(dtype)
}

/// Source `rem`: `sign(lhs) * remainder(abs(lhs), abs(rhs))`.
pub fn rem(lhs: &NdArrayValue, rhs: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    if is_integer_dtype(lhs.dtype()) {
        // XLA `remainder` with a zero divisor is the dividend itself.
        let zero = NdArrayValue::zeros(Vec::new(), rhs.dtype())?;
        let divisor_zero = rhs.binary(&zero, BinOp::Equal)?;
        let signs = lhs.unary(UnOp::Sign)?;
        let left = lhs.unary(UnOp::Abs)?;
        let right = rhs.unary(UnOp::Abs)?;
        let usual = signs.binary(&left.binary(&right, BinOp::Remainder)?, BinOp::Multiply)?;
        return NdArrayValue::where_select(&divisor_zero, lhs, &usual);
    }
    let signs = lhs.unary(UnOp::Sign)?;
    let left = lhs.unary(UnOp::Abs)?;
    let right = rhs.unary(UnOp::Abs)?;
    signs.binary(&left.binary(&right, BinOp::Remainder)?, BinOp::Multiply)
}

fn is_integer_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Bool
            | DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    )
}

pub fn max(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::Maximum)
}

pub fn min(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::Minimum)
}

pub fn add(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::Add)
}

pub fn sub(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::Subtract)
}

pub fn bitwise_not(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    x.unary(UnOp::BitwiseNot)
}

pub fn bitwise_and(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::BitwiseAnd)
}

pub fn bitwise_or(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::BitwiseOr)
}

pub fn bitwise_xor(a: &NdArrayValue, b: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    a.binary(b, BinOp::BitwiseXor)
}

/// Source `population_count`.
pub fn population_count(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    if !is_integer_dtype(dtype) {
        return Err(NdArrayValueError::Message(
            "population_count requires integer inputs".to_owned(),
        ));
    }
    let bits = integer_bits(dtype);
    let signed_narrow = matches!(dtype, DType::Int8 | DType::Int16);
    let mut out = Vec::with_capacity(x.size());
    for index in 0..x.size() {
        let raw = integer_at(x.storage(), index);
        let count = if signed_narrow {
            // Reference promotes signed inputs narrower than 32 bits to int32 before counting.
            (raw as i32 as u32).count_ones()
        } else {
            let value = raw as u128;
            let value = if bits == 128 {
                value
            } else {
                value % (1u128 << bits)
            };
            value.count_ones()
        };
        out.push(count);
    }
    integers_from_u128(&out, x.shape(), dtype)
}

/// Source `clz`.
pub fn clz(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    if !is_integer_dtype(dtype) {
        return Err(NdArrayValueError::Message(
            "clz requires integer inputs".to_owned(),
        ));
    }
    let bits = integer_bits(dtype);
    let mut out = Vec::with_capacity(x.size());
    for index in 0..x.size() {
        let value = integer_at(x.storage(), index) as u128;
        let value = if bits == 128 {
            value
        } else {
            value % (1u128 << bits)
        };
        out.push(value.leading_zeros() - (128 - bits));
    }
    integers_from_u128(&out, x.shape(), dtype)
}

fn integers_from_u128(
    values: &[u32],
    shape: &[usize],
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let bigints: Vec<num_bigint::BigInt> = values
        .iter()
        .map(|value| num_bigint::BigInt::from(*value))
        .collect();
    match dtype {
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => {
            let converted: Vec<u128> = bigints
                .iter()
                .map(|value| u128::try_from(value.clone()).unwrap_or(u128::MAX))
                .collect();
            let storage = match dtype {
                DType::Uint8 => {
                    NdArrayStorage::U8(converted.into_iter().map(|value| value as u8).collect())
                }
                DType::Uint16 => {
                    NdArrayStorage::U16(converted.into_iter().map(|value| value as u16).collect())
                }
                DType::Uint32 => {
                    NdArrayStorage::U32(converted.into_iter().map(|value| value as u32).collect())
                }
                _ => NdArrayStorage::U64(converted.into_iter().map(|value| value as u64).collect()),
            };
            NdArrayValue::from_storage(shape.to_vec(), storage)
        }
        _ => {
            let signed = to_signed(&bigints, 64)?;
            let storage = match dtype {
                DType::Int8 => NdArrayStorage::I8(signed.iter().map(|value| *value as i8).collect()),
                DType::Int16 => {
                    NdArrayStorage::I16(signed.iter().map(|value| *value as i16).collect())
                }
                DType::Int32 => {
                    NdArrayStorage::I32(signed.iter().map(|value| *value as i32).collect())
                }
                _ => NdArrayStorage::I64(signed.iter().map(|value| *value as i64).collect()),
            };
            NdArrayValue::from_storage(shape.to_vec(), storage)
        }
    }
}

/// Source `convert_element_type`.
pub fn convert_element_type(
    operand: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    operand.cast(dtype)
}

/// Source `bitcast_convert_type` for equal total bit widths.
pub fn bitcast_convert_type(
    operand: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let from_bits = dtype_bits(operand.dtype())?;
    let to_bits = dtype_bits(dtype)?;
    let total_bits = from_bits * operand.size() as u32;
    if !total_bits.is_multiple_of(to_bits) {
        return Err(NdArrayValueError::Message(format!(
            "bitcast_convert_type: cannot cast {} bytes of {} into {}",
            operand.size(),
            operand.dtype(),
            dtype
        )));
    }
    let mut shape = operand.shape().to_vec();
    if let Some(last) = shape.last_mut() {
        let last_bits = from_bits * (*last as u32);
        if last_bits.is_multiple_of(to_bits) {
            *last = (last_bits / to_bits) as usize;
        }
    }
    NdArrayValue::from_bytes(shape, dtype, &operand.to_bytes())
}

fn dtype_bits(dtype: DType) -> Result<u32, NdArrayValueError> {
    Ok(match dtype {
        DType::Bool => 1,
        DType::Int8 | DType::Uint8 => 8,
        DType::Int16 | DType::Uint16 => 16,
        DType::Int32 | DType::Uint32 => 32,
        DType::Int64 | DType::Uint64 => 64,
        DType::Float32 => 32,
        DType::Float64 => 64,
        DType::Complex64 => 64,
        DType::Complex128 => 128,
        other => return Err(NdArrayValueError::UnsupportedDtype(other)),
    })
}

/// Source `clamp`.
pub fn clamp(
    minimum: &NdArrayValue,
    operand: &NdArrayValue,
    maximum: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    operand
        .binary(minimum, BinOp::Maximum)?
        .binary(maximum, BinOp::Minimum)
}

// ---------------------------------------------------------------------------
// Shape, slicing and reduction references
// ---------------------------------------------------------------------------

/// Source `broadcast` (leading replication dimensions).
pub fn broadcast(operand: &NdArrayValue, sizes: &[usize]) -> Result<NdArrayValue, NdArrayValueError> {
    let mut reshape: Vec<isize> = vec![1; sizes.len()];
    reshape.extend(operand.shape().iter().map(|size| *size as isize));
    let expanded = operand.reshape(&reshape)?;
    let mut target: Vec<usize> = sizes.to_vec();
    target.extend(operand.shape());
    expanded.broadcast_to(&target)
}

/// Source `broadcast_in_dim`.
pub fn broadcast_in_dim(
    operand: &NdArrayValue,
    shape: &[usize],
    broadcast_dimensions: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    if broadcast_dimensions.len() != operand.ndim() {
        return Err(NdArrayValueError::Message(
            "broadcast_in_dim: broadcast_dimensions must match the operand rank".to_owned(),
        ));
    }
    let mut in_reshape = vec![1usize; shape.len()];
    for (index, dim) in broadcast_dimensions.iter().enumerate() {
        if *dim >= shape.len() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis: *dim,
                ndim: shape.len(),
            });
        }
        in_reshape[*dim] = operand.shape()[index];
    }
    let reshaped = operand.reshape(
        &in_reshape
            .iter()
            .map(|size| *size as isize)
            .collect::<Vec<_>>(),
    )?;
    reshaped.broadcast_to(shape)
}

/// Source `np.sum`.
pub fn sum(
    operand: &NdArrayValue,
    axes: Option<&[isize]>,
    keepdims: bool,
) -> Result<NdArrayValue, NdArrayValueError> {
    operand.sum(axes, keepdims)
}

/// Source `np.squeeze`.
pub fn squeeze(operand: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let shape: Vec<usize> = operand
        .shape()
        .iter()
        .copied()
        .filter(|size| *size != 1)
        .collect();
    operand.reshape(&shape.iter().map(|size| *size as isize).collect::<Vec<_>>())
}

/// Source `reshape` with optional dimension permutation first.
pub fn reshape(
    operand: &NdArrayValue,
    new_sizes: &[usize],
    dimensions: Option<&[usize]>,
) -> Result<NdArrayValue, NdArrayValueError> {
    let permuted = match dimensions {
        None => operand.clone(),
        Some(dimensions) => operand.transpose(Some(dimensions))?,
    };
    permuted.reshape(
        &new_sizes
            .iter()
            .map(|size| *size as isize)
            .collect::<Vec<_>>(),
    )
}

/// Source `pad` (edge padding plus interior dilation).
pub fn pad(
    operand: &NdArrayValue,
    padding_value: NdArrayScalar,
    padding_config: &[(i64, i64, i64)],
) -> Result<NdArrayValue, NdArrayValueError> {
    if padding_config.len() != operand.ndim() {
        return Err(NdArrayValueError::Message(
            "pad: padding_config must match the operand rank".to_owned(),
        ));
    }
    let mut out_shape = Vec::with_capacity(operand.ndim());
    for (dim, (lo, hi, interior)) in padding_config.iter().enumerate() {
        let lo_pos = (*lo).max(0) as usize;
        let hi_pos = (*hi).max(0) as usize;
        let interior = usize::try_from(*interior).unwrap_or(0);
        let size = operand.shape()[dim];
        out_shape.push(lo_pos + hi_pos + size + interior * size.saturating_sub(1));
    }
    let dtype = operand.dtype();
    let mut buffer = NdArrayValue::full(out_shape.clone(), padding_value)?.cast(dtype)?;
    let out_strides = row_major_strides(&out_shape);
    let in_strides = row_major_strides(operand.shape());
    // Place the operand at `lo_pos + coordinate * (1 + interior)`.
    let mut values = storage_nums(buffer.storage());
    let source_values = storage_nums(operand.storage());
    for (flat, source_value) in source_values.iter().enumerate() {
        let mut remainder = flat;
        let mut offset = 0usize;
        for dim in (0..operand.ndim()).rev() {
            let size = operand.shape()[dim];
            let coordinate = if size == 0 { 0 } else { remainder % size };
            remainder /= size.max(1);
            let (lo, _, interior) = padding_config[dim];
            let position =
                if lo > 0 { lo as usize } else { 0 } + coordinate * (1 + interior as usize);
            offset += position * out_strides[dim];
        }
        values[offset] = *source_value;
    }
    buffer = NdArrayValue::from_storage(out_shape.clone(), numeric_storage(&values, dtype))?;
    let _ = in_strides;
    // Trim negative edge padding.
    let mut ranges = Vec::with_capacity(operand.ndim());
    for (dim, (lo, hi, _)) in padding_config.iter().enumerate() {
        let start = if *lo < 0 { (-*lo) as usize } else { 0 };
        let stop = out_shape[dim] - if *hi < 0 { (-*hi) as usize } else { 0 };
        ranges.push((start, stop.min(out_shape[dim])));
    }
    buffer.slice_ranges(&ranges)
}

fn storage_nums(storage: &NdArrayStorage) -> Vec<super::ndarray_host::Num> {
    super::ndarray_host::storage_to_nums(storage)
}

fn numeric_storage(values: &[super::ndarray_host::Num], dtype: DType) -> NdArrayStorage {
    super::ndarray_host::nums_to_storage(values, dtype)
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    super::ndarray_host::row_major_strides(shape)
}

/// Source `rev`.
pub fn rev(operand: &NdArrayValue, dimensions: &[usize]) -> Result<NdArrayValue, NdArrayValueError> {
    operand.flip(dimensions)
}

/// Source `select`/`np.where`.
pub fn select(
    pred: &NdArrayValue,
    on_true: &NdArrayValue,
    on_false: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    where_select(pred, on_true, on_false)
}

/// Source `slice` with optional strides.
pub fn slice(
    operand: &NdArrayValue,
    start_indices: &[i64],
    limit_indices: &[i64],
    strides: Option<&[i64]>,
) -> Result<NdArrayValue, NdArrayValueError> {
    let strides: Vec<i64> = strides
        .map(|values| values.to_vec())
        .unwrap_or_else(|| vec![1; start_indices.len()]);
    if start_indices.len() != operand.ndim() || limit_indices.len() != operand.ndim() {
        return Err(NdArrayValueError::Message(
            "slice: index lists must match the operand rank".to_owned(),
        ));
    }
    if strides.iter().all(|stride| *stride == 1) {
        let ranges: Vec<(usize, usize)> = start_indices
            .iter()
            .zip(limit_indices.iter())
            .map(|(start, limit)| {
                Ok::<_, NdArrayValueError>((
                    usize::try_from(*start).map_err(|_| {
                        NdArrayValueError::Message("slice: negative start index".to_owned())
                    })?,
                    usize::try_from(*limit).map_err(|_| {
                        NdArrayValueError::Message("slice: negative limit index".to_owned())
                    })?,
                ))
            })
            .collect::<Result<_, _>>()?;
        return operand.slice_ranges(&ranges);
    }
    let mut out_shape = Vec::with_capacity(operand.ndim());
    for store in 0..operand.ndim() {
        let start = start_indices[store];
        let limit = limit_indices[store];
        let stride = strides[store];
        if stride <= 0 {
            return Err(NdArrayValueError::Message(
                "slice: only positive strides are supported".to_owned(),
            ));
        }
        let start = usize::try_from(start)
            .map_err(|_| NdArrayValueError::Message("slice: negative start index".to_owned()))?;
        let limit = usize::try_from(limit)
            .map_err(|_| NdArrayValueError::Message("slice: negative limit index".to_owned()))?;
        let stride = stride as usize;
        out_shape.push(limit.saturating_sub(start).div_ceil(stride));
    }
    let out_size: usize = out_shape.iter().product();
    let in_strides = row_major_strides(operand.shape());
    let mut indices = Vec::with_capacity(out_size);
    for flat in 0..out_size {
        let mut remainder = flat;
        let mut offset = 0usize;
        for dim in (0..out_shape.len()).rev() {
            let size = out_shape[dim];
            let coordinate = if size == 0 { 0 } else { remainder % size };
            remainder /= size.max(1);
            let start = start_indices[dim] as usize;
            let stride = strides[dim] as usize;
            offset += (start + coordinate * stride) * in_strides[dim];
        }
        indices.push(offset);
    }
    let storage = super::ndarray_host::gather_storage(operand.storage(), &indices);
    NdArrayValue::from_storage(out_shape, storage)
}

/// Source `dynamic_slice`.
pub fn dynamic_slice(
    operand: &NdArrayValue,
    start_indices: &[i64],
    slice_sizes: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let mut ranges = Vec::with_capacity(operand.ndim());
    for (dim, (start, size)) in start_indices.iter().zip(slice_sizes.iter()).enumerate() {
        let dim_len = operand.shape()[dim];
        let adjusted = if *start < 0 {
            start + dim_len as i64
        } else {
            *start
        };
        let start = usize::try_from(adjusted).map_err(|_| {
            NdArrayValueError::Message("dynamic_slice: negative start index".to_owned())
        })?;
        let stop = (start + size).min(dim_len);
        let start = start.min(dim_len);
        ranges.push((start, stop));
    }
    let section = operand.slice_ranges(&ranges)?;
    let mut pads = Vec::with_capacity(section.ndim());
    for (size, section_size) in slice_sizes.iter().zip(section.shape().iter()) {
        pads.push((0usize, size - section_size));
    }
    section.pad(&pads, &NdArrayScalar::F64(0.0))
}

/// Source `dynamic_update_slice`.
pub fn dynamic_update_slice(
    operand: &NdArrayValue,
    update: &NdArrayValue,
    start_indices: &[i64],
) -> Result<NdArrayValue, NdArrayValueError> {
    let starts: Vec<usize> = start_indices
        .iter()
        .enumerate()
        .map(|(dim, start)| {
            let adjusted = if *start < 0 {
                start + operand.shape()[dim] as i64
            } else {
                *start
            };
            usize::try_from(adjusted).map_err(|_| {
                NdArrayValueError::Message("dynamic_update_slice: negative start index".to_owned())
            })
        })
        .collect::<Result<_, _>>()?;
    operand.dynamic_update_slice(update, &starts)
}

/// Source `np.transpose`.
pub fn transpose(operand: &NdArrayValue, axes: Option<&[usize]>) -> Result<NdArrayValue, NdArrayValueError> {
    operand.transpose(axes)
}

/// The reduction computations used by `lax.reduce`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReduceComputation {
    Add,
    Mul,
    Max,
    Min,
    And,
    Or,
    Xor,
}

/// Source `reduce`.
pub fn reduce(
    operand: &NdArrayValue,
    init_value: NdArrayScalar,
    computation: ReduceComputation,
    dimensions: &[isize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let reduced = match computation {
        ReduceComputation::Add => operand.sum(Some(dimensions), false)?,
        ReduceComputation::Mul => operand.prod(Some(dimensions), false)?,
        ReduceComputation::Max => operand.max(Some(dimensions), false)?,
        ReduceComputation::Min => operand.min(Some(dimensions), false)?,
        ReduceComputation::And => operand.all(Some(dimensions), false)?,
        ReduceComputation::Or => operand.any(Some(dimensions), false)?,
        ReduceComputation::Xor => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "reduce:xor",
                dtype: operand.dtype(),
            });
        }
    };
    let init = NdArrayValue::scalar(init_value)?;
    let combined = match computation {
        ReduceComputation::Add => reduced.binary(&init, BinOp::Add)?,
        ReduceComputation::Mul => reduced.binary(&init, BinOp::Multiply)?,
        ReduceComputation::Max => reduced.binary(&init, BinOp::Maximum)?,
        ReduceComputation::Min => reduced.binary(&init, BinOp::Minimum)?,
        ReduceComputation::And => reduced.binary(&init, BinOp::LogicalAnd)?,
        ReduceComputation::Or => reduced.binary(&init, BinOp::LogicalOr)?,
        ReduceComputation::Xor => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "reduce:xor",
                dtype: operand.dtype(),
            });
        }
    };
    combined.cast(operand.dtype())
}

/// Source `sort`.
pub fn sort(operand: &NdArrayValue, axis: isize) -> Result<NdArrayValue, NdArrayValueError> {
    let keys = argsort(operand, axis)?;
    gather_along_axis(operand, &keys, axis)
}

/// Source `np.argsort` along one axis (ascending, stable).
pub fn argsort(operand: &NdArrayValue, axis: isize) -> Result<NdArrayValue, NdArrayValueError> {
    let rank = operand.ndim() as isize;
    let axis = if axis < 0 { rank + axis } else { axis };
    if axis < 0 || axis >= rank {
        return Err(NdArrayValueError::AxisOutOfBounds {
            axis: axis as usize,
            ndim: operand.ndim(),
        });
    }
    let axis = axis as usize;
    let axis_size = operand.shape()[axis];
    let inner: usize = operand.shape()[axis + 1..].iter().product();
    let outer: usize = operand.shape()[..axis].iter().product();
    let values = storage_nums(operand.storage());
    let mut indices = vec![0i64; values.len()];
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * axis_size * inner + inner_index;
            let mut order: Vec<usize> = (0..axis_size).collect();
            order.sort_by(|left, right| {
                let left_value = values[base + left * inner];
                let right_value = values[base + right * inner];
                compare_nums(left_value, right_value, operand.dtype())
            });
            for (position, value) in order.into_iter().enumerate() {
                indices[base + position * inner] = value as i64;
            }
        }
    }
    let shape = operand.shape().to_vec();
    NdArrayValue::from_storage(
        shape,
        numeric_storage(
            &indices
                .into_iter()
                .map(|value| num_i(value as i128))
                .collect::<Vec<_>>(),
            DType::Int64,
        ),
    )
}

fn num_i(value: i128) -> super::ndarray_host::Num {
    super::ndarray_host::Num::I(value)
}

fn compare_nums(left: Num, right: Num, dtype: DType) -> std::cmp::Ordering {
    match (left, right) {
        (Num::F(a), Num::F(b)) => match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => a.total_cmp(&b),
        },
        _ => super::ndarray_host::num_ordering(left, right, dtype)
            .unwrap_or(std::cmp::Ordering::Equal),
    }
}

fn gather_along_axis(
    operand: &NdArrayValue,
    indices: &NdArrayValue,
    axis: isize,
) -> Result<NdArrayValue, NdArrayValueError> {
    let rank = operand.ndim() as isize;
    let axis = if axis < 0 { rank + axis } else { axis } as usize;
    let axis_size = indices.shape()[axis];
    let source_axis_size = operand.shape()[axis];
    let inner: usize = operand.shape()[axis + 1..].iter().product();
    let outer: usize = operand.shape()[..axis].iter().product();
    let values = storage_nums(operand.storage());
    let index_values = match indices.storage() {
        NdArrayStorage::I64(values) => values.clone(),
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "gather_along_axis",
                dtype: other.dtype(),
            });
        }
    };
    let mut out = Vec::with_capacity(values.len());
    for outer_index in 0..outer {
        for position in 0..axis_size {
            for inner_index in 0..inner {
                let base = outer_index * axis_size * inner + position * inner + inner_index;
                let taken = index_values[base];
                if taken < 0 || taken as usize >= source_axis_size {
                    return Err(NdArrayValueError::Message(format!(
                        "gather index {taken} is out of bounds for axis of size {source_axis_size}"
                    )));
                }
                let source =
                    outer_index * source_axis_size * inner + taken as usize * inner + inner_index;
                out.push(values[source]);
            }
        }
    }
    let shape = indices.shape().to_vec();
    NdArrayValue::from_storage(shape, numeric_storage(&out, operand.dtype()))
}

/// Source `sort_key_val`.
pub fn sort_key_val(
    keys: &NdArrayValue,
    values: &NdArrayValue,
    dimension: isize,
) -> Result<(NdArrayValue, NdArrayValue), NdArrayValueError> {
    let order = argsort(keys, dimension)?;
    Ok((
        gather_along_axis(keys, &order, dimension)?,
        gather_along_axis(values, &order, dimension)?,
    ))
}

// ---------------------------------------------------------------------------
// Contraction (`opt_einsum` -> `ndarray-einsum`)
// ---------------------------------------------------------------------------

/// Source `dot_general` for float32/float64/complex64/complex128 operands.
///
/// Integer operands are computed in `float64` and cast back, matching the
/// reference layer's accuracy goals; complex 2D and batched matmuls use `faer`
/// directly and general complex contractions fall back to `ndarray-einsum`.
/// `((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch))`.
pub type DotDimensionNumbers = ((Vec<usize>, Vec<usize>), (Vec<usize>, Vec<usize>));

fn matmul_c32(a: &[Complex32], m: usize, k: usize, b: &[Complex32], n: usize) -> Vec<Complex32> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![Complex32::new(0.0, 0.0); m * n];
    }
    let ma = faer::Mat::<Complex32>::from_fn(m, k, |i, j| a[i * k + j]);
    let mb = faer::Mat::<Complex32>::from_fn(k, n, |i, j| b[i * n + j]);
    let mc = &ma * &mb;
    let mut out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            out.push(mc[(i, j)]);
        }
    }
    out
}

fn matmul_c64(a: &[Complex64], m: usize, k: usize, b: &[Complex64], n: usize) -> Vec<Complex64> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![Complex64::new(0.0, 0.0); m * n];
    }
    let ma = faer::Mat::<Complex64>::from_fn(m, k, |i, j| a[i * k + j]);
    let mb = faer::Mat::<Complex64>::from_fn(k, n, |i, j| b[i * n + j]);
    let mc = &ma * &mb;
    let mut out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            out.push(mc[(i, j)]);
        }
    }
    out
}

fn dot_general_complex(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = super::ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    let lhs_cast = if lhs.dtype() == dtype {
        None
    } else {
        Some(lhs.cast(dtype)?)
    };
    let rhs_cast = if rhs.dtype() == dtype {
        None
    } else {
        Some(rhs.cast(dtype)?)
    };
    let lhs = lhs_cast.as_ref().unwrap_or(lhs);
    let rhs = rhs_cast.as_ref().unwrap_or(rhs);

    let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers;
    // Fast-path standard 2D matmul via faer.
    if lhs_batch.is_empty()
        && rhs_batch.is_empty()
        && lhs.ndim() == 2
        && rhs.ndim() == 2
        && lhs_contract.as_slice() == [1]
        && rhs_contract.as_slice() == [0]
        && lhs.shape()[1] == rhs.shape()[0]
    {
        let (m, k) = (lhs.shape()[0], lhs.shape()[1]);
        let n = rhs.shape()[1];
        let storage = match (lhs.storage(), rhs.storage()) {
            (NdArrayStorage::C64(la), NdArrayStorage::C64(rb)) => {
                NdArrayStorage::C64(matmul_c32(la, m, k, rb, n))
            }
            (NdArrayStorage::C128(la), NdArrayStorage::C128(rb)) => {
                NdArrayStorage::C128(matmul_c64(la, m, k, rb, n))
            }
            _ => unreachable!("operands promoted to matching complex dtype"),
        };
        return NdArrayValue::from_storage(vec![m, n], storage);
    }

    // Fast-path 3D and general N-D batched matmul via faer.
    let b_rank = lhs_batch.len();
    if b_rank >= 1
        && b_rank == rhs_batch.len()
        && lhs.ndim() == b_rank + 2
        && rhs.ndim() == b_rank + 2
        && lhs_contract.as_slice() == [b_rank + 1]
        && rhs_contract.as_slice() == [b_rank]
        && (0..b_rank).all(|i| {
            lhs_batch[i] == i && rhs_batch[i] == i && lhs.shape()[i] == rhs.shape()[i]
        })
        && lhs.shape()[b_rank + 1] == rhs.shape()[b_rank]
    {
        let batch_count: usize = lhs.shape()[..b_rank].iter().product();
        let (m, k) = (lhs.shape()[b_rank], lhs.shape()[b_rank + 1]);
        let n = rhs.shape()[b_rank + 1];
        let mut out_shape = lhs.shape()[..b_rank].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let storage = match (lhs.storage(), rhs.storage()) {
            (NdArrayStorage::C64(la), NdArrayStorage::C64(rb)) => {
                let mut out = Vec::with_capacity(batch_count * m * n);
                for bi in 0..batch_count {
                    out.extend_from_slice(&matmul_c32(
                        &la[bi * m * k..(bi + 1) * m * k],
                        m,
                        k,
                        &rb[bi * k * n..(bi + 1) * k * n],
                        n,
                    ));
                }
                NdArrayStorage::C64(out)
            }
            (NdArrayStorage::C128(la), NdArrayStorage::C128(rb)) => {
                let mut out = Vec::with_capacity(batch_count * m * n);
                for bi in 0..batch_count {
                    out.extend_from_slice(&matmul_c64(
                        &la[bi * m * k..(bi + 1) * m * k],
                        m,
                        k,
                        &rb[bi * k * n..(bi + 1) * k * n],
                        n,
                    ));
                }
                NdArrayStorage::C128(out)
            }
            _ => unreachable!("operands promoted to matching complex dtype"),
        };
        return NdArrayValue::from_storage(out_shape, storage);
    }

    // General complex contraction via ndarray-einsum.
    let subscripts = build_dot_general_subscripts(lhs.ndim(), rhs.ndim(), dimension_numbers)?;
    match (lhs.storage(), rhs.storage()) {
        (NdArrayStorage::C64(la), NdArrayStorage::C64(rb)) => {
            let l_arr = ArrayD::from_shape_vec(ndarray::IxDyn(lhs.shape()), la.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let r_arr = ArrayD::from_shape_vec(ndarray::IxDyn(rhs.shape()), rb.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let result = einsum(&subscripts, &[&l_arr, &r_arr]).map_err(|error| {
                NdArrayValueError::Message(format!("dot_general einsum failed: {error:?}"))
            })?;
            let shape = result.shape().to_vec();
            let values: Vec<Complex32> = result.iter().copied().collect();
            NdArrayValue::from_storage(shape, NdArrayStorage::C64(values))
        }
        (NdArrayStorage::C128(la), NdArrayStorage::C128(rb)) => {
            let l_arr = ArrayD::from_shape_vec(ndarray::IxDyn(lhs.shape()), la.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let r_arr = ArrayD::from_shape_vec(ndarray::IxDyn(rhs.shape()), rb.clone())
                .map_err(|e| NdArrayValueError::Message(format!("array conversion failed: {e}")))?;
            let result = einsum(&subscripts, &[&l_arr, &r_arr]).map_err(|error| {
                NdArrayValueError::Message(format!("dot_general einsum failed: {error:?}"))
            })?;
            let shape = result.shape().to_vec();
            let values: Vec<Complex64> = result.iter().copied().collect();
            NdArrayValue::from_storage(shape, NdArrayStorage::C128(values))
        }
        _ => unreachable!("operands promoted to matching complex dtype"),
    }
}

fn build_dot_general_subscripts(
    lhs_ndim: usize,
    rhs_ndim: usize,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<String, NdArrayValueError> {
    let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers;
    let mut labels: Vec<char> = ('a'..='z').collect();
    labels.extend('A'..='Z');
    if labels.len() < lhs_ndim + rhs_ndim {
        return Err(NdArrayValueError::Message(
            "dot_general: too many dimensions for einsum labels".to_owned(),
        ));
    }
    let mut counter = 0usize;
    let mut next = || {
        let label = labels[counter];
        counter += 1;
        label
    };
    let mut lhs_labels: Vec<char> = vec![' '; lhs_ndim];
    let mut rhs_labels: Vec<char> = vec![' '; rhs_ndim];
    let mut batch_labels = Vec::with_capacity(lhs_batch.len());
    for (left_dim, right_dim) in lhs_batch.iter().zip(rhs_batch.iter()) {
        let label = next();
        batch_labels.push(label);
        lhs_labels[*left_dim] = label;
        rhs_labels[*right_dim] = label;
    }
    for (left_dim, right_dim) in lhs_contract.iter().zip(rhs_contract.iter()) {
        let label = next();
        lhs_labels[*left_dim] = label;
        rhs_labels[*right_dim] = label;
    }
    let mut lhs_free = Vec::new();
    for label in lhs_labels.iter_mut() {
        if *label == ' ' {
            let fresh = next();
            *label = fresh;
            lhs_free.push(fresh);
        }
    }
    let mut rhs_free = Vec::new();
    for label in rhs_labels.iter_mut() {
        if *label == ' ' {
            let fresh = next();
            *label = fresh;
            rhs_free.push(fresh);
        }
    }
    let output: Vec<char> = batch_labels
        .iter()
        .chain(lhs_free.iter())
        .chain(rhs_free.iter())
        .copied()
        .collect();
    let lhs_index = lhs_labels.iter().collect::<String>();
    let rhs_index = rhs_labels.iter().collect::<String>();
    let out_index: String = output.iter().collect();
    Ok(format!("{lhs_index},{rhs_index}->{out_index}"))
}

pub fn dot_general(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<NdArrayValue, NdArrayValueError> {
    if matches!(lhs.dtype(), DType::Complex64 | DType::Complex128)
        || matches!(rhs.dtype(), DType::Complex64 | DType::Complex128)
    {
        return dot_general_complex(lhs, rhs, dimension_numbers);
    }
    let (contract, batch) = dimension_numbers;
    let (lhs_contract, rhs_contract) = contract;
    let (lhs_batch, rhs_batch) = batch;
    // Fast-path standard 2D matmul and 3D batched matmul via faer/gemm.
    let to_f64_slice = |arr: &NdArrayValue| -> Vec<f64> {
        match arr.storage() {
            NdArrayStorage::F64(v) => v.clone(),
            NdArrayStorage::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            _ => storage_nums(arr.storage())
                .into_iter()
                .map(super::ndarray_host::num_to_f64)
                .collect(),
        }
    };
    let finish_f64 = |out: Vec<f64>, shape: Vec<usize>| -> Result<NdArrayValue, NdArrayValueError> {
        let dtype = super::ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
        let storage = match dtype {
            DType::Float64 => NdArrayStorage::F64(out),
            DType::Float32 => NdArrayStorage::F32(out.into_iter().map(|v| v as f32).collect()),
            other => {
                let nums: Vec<Num> = out.into_iter().map(Num::F).collect();
                numeric_storage(&nums, other)
            }
        };
        NdArrayValue::from_storage(shape, storage)
    };
    if lhs_batch.is_empty()
        && rhs_batch.is_empty()
        && lhs.ndim() == 2
        && rhs.ndim() == 2
        && lhs_contract.as_slice() == [1]
        && rhs_contract.as_slice() == [0]
    {
        let (m, k) = (lhs.shape()[0], lhs.shape()[1]);
        let n = rhs.shape()[1];
        if let (NdArrayStorage::F32(la), NdArrayStorage::F32(rb)) = (lhs.storage(), rhs.storage()) {
            let out = super::linalg_adapter::matmul_f32(la, m, k, rb, n);
            return NdArrayValue::from_storage(vec![m, n], NdArrayStorage::F32(out));
        }
        let a = to_f64_slice(lhs);
        let b = to_f64_slice(rhs);
        let out = super::linalg_adapter::matmul(&a, m, k, &b, n);
        return finish_f64(out, vec![m, n]);
    }
    if lhs.ndim() == 3
        && rhs.ndim() == 3
        && lhs_batch.as_slice() == [0]
        && rhs_batch.as_slice() == [0]
        && lhs_contract.as_slice() == [2]
        && rhs_contract.as_slice() == [1]
        && lhs.shape()[0] == rhs.shape()[0]
    {
        let (bs, m, k) = (lhs.shape()[0], lhs.shape()[1], lhs.shape()[2]);
        let n = rhs.shape()[2];
        if let (NdArrayStorage::F32(la), NdArrayStorage::F32(rb)) = (lhs.storage(), rhs.storage()) {
            let mut out = Vec::with_capacity(bs * m * n);
            for bi in 0..bs {
                out.extend_from_slice(&super::linalg_adapter::matmul_f32(
                    &la[bi * m * k..(bi + 1) * m * k],
                    m,
                    k,
                    &rb[bi * k * n..(bi + 1) * k * n],
                    n,
                ));
            }
            return NdArrayValue::from_storage(vec![bs, m, n], NdArrayStorage::F32(out));
        }
        let a = to_f64_slice(lhs);
        let b = to_f64_slice(rhs);
        let mut out = Vec::with_capacity(bs * m * n);
        for bi in 0..bs {
            let la = &a[bi * m * k..(bi + 1) * m * k];
            let rb = &b[bi * k * n..(bi + 1) * k * n];
            out.extend_from_slice(&super::linalg_adapter::matmul(la, m, k, rb, n));
        }
        return finish_f64(out, vec![bs, m, n]);
    }
    let subscripts = build_dot_general_subscripts(lhs.ndim(), rhs.ndim(), dimension_numbers)?;
    let lhs_array = host_to_arrayd(lhs)?;
    let rhs_array = host_to_arrayd(rhs)?;
    let result = einsum(&subscripts, &[&lhs_array, &rhs_array]).map_err(|error| {
        NdArrayValueError::Message(format!("dot_general einsum failed: {error:?}"))
    })?;
    let dtype = super::ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    arrayd_to_host(&result, dtype)
}

fn host_to_arrayd(value: &NdArrayValue) -> Result<ArrayD<f64>, NdArrayValueError> {
    let values: Vec<f64> = storage_nums(value.storage())
        .into_iter()
        .map(super::ndarray_host::num_to_f64)
        .collect();
    ArrayD::from_shape_vec(ndarray::IxDyn(value.shape()), values)
        .map_err(|error| NdArrayValueError::Message(format!("array conversion failed: {error}")))
}

fn arrayd_to_host(value: &ArrayD<f64>, dtype: DType) -> Result<NdArrayValue, NdArrayValueError> {
    let shape: Vec<usize> = value.shape().to_vec();
    let values: Vec<super::ndarray_host::Num> = value.iter().map(|item| num_f(*item)).collect();
    NdArrayValue::from_storage(shape, numeric_storage(&values, dtype))
}

fn num_f(value: f64) -> super::ndarray_host::Num {
    super::ndarray_host::Num::F(value)
}
// ---------------------------------------------------------------------------
// Convolution, window reductions and top-k
// ---------------------------------------------------------------------------

/// Source `_conv_general_permutations` for `NCHW`-style specs.
/// The `(lhs_perm, rhs_perm, out_perm)` axis permutations.
pub type ConvPermutations = (Vec<usize>, Vec<usize>, Vec<usize>);

pub fn conv_general_permutations(
    lhs_spec: &str,
    rhs_spec: &str,
    out_spec: &str,
) -> Result<ConvPermutations, NdArrayValueError> {
    let index_of = |spec: &str, needle: char| -> Result<usize, NdArrayValueError> {
        spec.chars()
            .position(|value| value == needle)
            .ok_or_else(|| {
                NdArrayValueError::Message(format!(
                    "conv dimension numbers: {spec} is missing {needle}"
                ))
            })
    };
    let rhs_o = index_of(rhs_spec, 'O')?;
    let rhs_i = index_of(rhs_spec, 'I')?;
    let mut rhs_perm = vec![rhs_o, rhs_i];
    rhs_perm.extend(
        rhs_spec
            .chars()
            .enumerate()
            .filter(|(_, value)| *value != 'O' && *value != 'I')
            .map(|(index, _)| index),
    );
    let spatial_order = |name: &str| -> Result<Vec<usize>, NdArrayValueError> {
        let mut spatial: Vec<usize> = name
            .chars()
            .enumerate()
            .filter(|(_, value)| *value != 'N' && *value != 'C')
            .map(|(index, _)| index)
            .collect();
        let mut keyed: Vec<(usize, usize)> = Vec::with_capacity(spatial.len());
        for index in spatial.drain(..) {
            let label = name
                .chars()
                .nth(index)
                .ok_or_else(|| NdArrayValueError::Message("invalid conv spec".to_owned()))?;
            keyed.push((rhs_spec.find(label).unwrap_or(usize::MAX), index));
        }
        keyed.sort_by_key(|(key, _)| *key);
        Ok(keyed.into_iter().map(|(_, index)| index).collect())
    };
    let mut lhs_perm = vec![index_of(lhs_spec, 'N')?, index_of(lhs_spec, 'C')?];
    lhs_perm.extend(spatial_order(lhs_spec)?);
    let mut out_perm = vec![index_of(out_spec, 'N')?, index_of(out_spec, 'C')?];
    out_perm.extend(spatial_order(out_spec)?);
    Ok((lhs_perm, rhs_perm, out_perm))
}

/// Source `padtype_to_pads`.
pub fn padtype_to_pads(
    in_shape: &[usize],
    filter_shape: &[usize],
    window_strides: &[usize],
    padding: &str,
) -> Result<Vec<(usize, usize)>, NdArrayValueError> {
    let upper = padding.to_ascii_uppercase();
    if upper == "SAME" || upper == "SAME_LOWER" {
        let mut out = Vec::with_capacity(in_shape.len());
        for dim in 0..in_shape.len() {
            let stride = window_strides[dim];
            let in_size = in_shape[dim];
            let filter = filter_shape[dim];
            let out_size = in_size.div_ceil(stride);
            let pad_size = (out_size.saturating_sub(1) * stride + filter).saturating_sub(in_size);
            out.push((pad_size / 2, pad_size - pad_size / 2));
        }
        if upper == "SAME" {
            return Ok(out);
        }
        return Ok(out.into_iter().map(|(low, high)| (high, low)).collect());
    }
    Ok(vec![(0, 0); in_shape.len()])
}

/// Source `_dilate` (two leading non-spatial dimensions).
pub fn dilate(
    operand: &NdArrayValue,
    factors: &[usize],
    fill_value: f64,
) -> Result<NdArrayValue, NdArrayValueError> {
    if operand.ndim() < 2 || factors.len() != operand.ndim() - 2 {
        return Err(NdArrayValueError::Message(
            "dilate: factors must match the spatial rank".to_owned(),
        ));
    }
    let mut config = vec![(0i64, 0i64, 0i64); operand.ndim()];
    for (dim, factor) in factors.iter().enumerate() {
        config[dim + 2] = (0, 0, *factor as i64 - 1);
    }
    pad(operand, NdArrayScalar::F64(fill_value), &config)
}

/// Materialized convolution view.
pub struct ConvView {
    pub view: NdArrayValue,
    pub out_shape: Vec<usize>,
    pub filter_shape: Vec<usize>,
}

/// Source `_conv_view` (materialized instead of `as_strided`).
pub fn conv_view(
    lhs: &NdArrayValue,
    rhs_shape: &[usize],
    window_strides: &[usize],
    pads: &[(usize, usize)],
    pad_value: f64,
) -> Result<ConvView, NdArrayValueError> {
    if lhs.ndim() < 2 || lhs.ndim() != rhs_shape.len() || lhs.shape()[1] != rhs_shape[1] {
        return Err(NdArrayValueError::Message("Dimension mismatch".to_owned()));
    }
    if window_strides.len() != rhs_shape.len() - 2 {
        return Err(NdArrayValueError::Message(
            "Wrong number of strides for spatial dimensions".to_owned(),
        ));
    }
    if pads.len() != rhs_shape.len() - 2 {
        return Err(NdArrayValueError::Message(
            "Wrong number of pads for spatial dimensions".to_owned(),
        ));
    }
    let mut config = vec![(0i64, 0i64, 0i64); lhs.ndim()];
    for (dim, (low, high)) in pads.iter().enumerate() {
        config[dim + 2] = (*low as i64, *high as i64, 0);
    }
    let padded = pad(lhs, NdArrayScalar::F64(pad_value), &config)?;
    let spatial_rank = rhs_shape.len() - 2;
    let mut out_shape = Vec::with_capacity(spatial_rank);
    for dim in 0..spatial_rank {
        let in_size = padded.shape()[dim + 2];
        let filter = rhs_shape[dim + 2];
        out_shape.push((in_size - filter) / window_strides[dim] + 1);
    }
    let batch = lhs.shape()[0];
    let channels = lhs.shape()[1];
    let mut view_shape = vec![batch];
    view_shape.extend(out_shape.iter().copied());
    view_shape.push(channels);
    view_shape.extend(rhs_shape[2..].iter().copied());
    let view_size: usize = view_shape.iter().product();
    let padded_values = storage_nums(padded.storage());
    let padded_strides = super::ndarray_host::row_major_strides(padded.shape());
    let mut values = Vec::with_capacity(view_size);
    // Iterate [batch, out_spatial..., channel, filter_spatial...].
    let out_count: usize = out_shape.iter().product();
    let filter_count: usize = rhs_shape[2..].iter().product();
    let mut out_index = vec![0usize; spatial_rank];
    let mut filter_index = vec![0usize; spatial_rank];
    for n in 0..batch {
        for out_flat in 0..out_count {
            let mut remainder = out_flat;
            for dim in (0..spatial_rank).rev() {
                out_index[dim] = remainder % out_shape[dim];
                remainder /= out_shape[dim];
            }
            for c in 0..channels {
                for filter_flat in 0..filter_count {
                    let mut remainder = filter_flat;
                    for dim in (0..spatial_rank).rev() {
                        filter_index[dim] = remainder % rhs_shape[dim + 2];
                        remainder /= rhs_shape[dim + 2];
                    }
                    let mut offset = n * padded_strides[0] + c * padded_strides[1];
                    for dim in 0..spatial_rank {
                        offset += (out_index[dim] * window_strides[dim] + filter_index[dim])
                            * padded_strides[dim + 2];
                    }
                    values.push(padded_values[offset]);
                }
            }
        }
    }
    let view = NdArrayValue::from_storage(
        view_shape,
        super::ndarray_host::nums_to_storage(&values, padded.dtype()),
    )?;
    Ok(ConvView {
        view,
        out_shape,
        filter_shape: rhs_shape[2..].to_vec(),
    })
}

/// Source `_conv` as an explicit contraction over the materialized view.
pub fn conv_from_view(
    view: &ConvView,
    rhs: &NdArrayValue,
    dtype: DType,
) -> Result<NdArrayValue, NdArrayValueError> {
    let batch = view.view.shape()[0];
    let out_count: usize = view.out_shape.iter().product();
    let channels = rhs.shape()[1];
    let out_channels = rhs.shape()[0];
    let filter_count: usize = view.filter_shape.iter().product();
    let view_values = storage_nums(view.view.storage());
    let rhs_values = storage_nums(rhs.storage());
    let rhs_f64: Vec<f64> = rhs_values
        .iter()
        .map(|value| super::ndarray_host::num_to_f64(*value))
        .collect();
    let out_size = batch * out_channels * out_count;
    let mut out = vec![0.0f64; out_size];
    for n in 0..batch {
        for spatial in 0..out_count {
            for o in 0..out_channels {
                let mut accumulator = 0.0f64;
                for c in 0..channels {
                    for k in 0..filter_count {
                        let view_offset =
                            ((n * out_count + spatial) * channels + c) * filter_count + k;
                        let rhs_offset = (o * channels + c) * filter_count + k;
                        accumulator += super::ndarray_host::num_to_f64(view_values[view_offset])
                            * rhs_f64[rhs_offset];
                    }
                }
                out[(n * out_channels + o) * out_count + spatial] = accumulator;
            }
        }
    }
    let mut shape = vec![batch, out_channels];
    shape.extend(view.out_shape.iter().copied());
    let values: Vec<Num> = out.into_iter().map(Num::F).collect();
    NdArrayValue::from_storage(shape, super::ndarray_host::nums_to_storage(&values, dtype))
}

/// Source `_conv`.
pub fn conv(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    window_strides: &[usize],
    pads: &[(usize, usize)],
) -> Result<NdArrayValue, NdArrayValueError> {
    let view = conv_view(lhs, rhs.shape(), window_strides, pads, 0.0)?;
    let dtype = super::ndarray_host::numpy_promote(lhs.dtype(), rhs.dtype())?;
    conv_from_view(&view, rhs, dtype)
}

/// Source `conv_with_general_padding`.
pub fn conv_with_general_padding(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    window_strides: &[usize],
    pads: &[(usize, usize)],
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let lhs = if lhs_dilation.iter().any(|factor| *factor > 1) {
        dilate(lhs, lhs_dilation, 0.0)?
    } else {
        lhs.clone()
    };
    let rhs = if rhs_dilation.iter().any(|factor| *factor > 1) {
        dilate(rhs, rhs_dilation, 0.0)?
    } else {
        rhs.clone()
    };
    conv(&lhs, &rhs, window_strides, pads)
}

/// Source `conv_general_dilated`.
pub fn conv_general_dilated(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    window_strides: &[usize],
    padding: &str,
    lhs_dilation: &[usize],
    rhs_dilation: &[usize],
    dimension_numbers: &(String, String, String),
) -> Result<NdArrayValue, NdArrayValueError> {
    let (lhs_spec, rhs_spec, out_spec) = dimension_numbers;
    let (lhs_perm, rhs_perm, out_perm) = conv_general_permutations(lhs_spec, rhs_spec, out_spec)?;
    let trans_lhs = transpose(lhs, Some(&lhs_perm))?;
    let trans_rhs = transpose(rhs, Some(&rhs_perm))?;
    let pads = padtype_to_pads(
        &trans_lhs.shape()[2..],
        &trans_rhs.shape()[2..],
        window_strides,
        padding,
    )?;
    let out = conv_with_general_padding(
        &trans_lhs,
        &trans_rhs,
        window_strides,
        &pads,
        lhs_dilation,
        rhs_dilation,
    )?;
    // `np.argsort(out_perm)` restores the source output layout.
    let mut inverse = vec![0usize; out_perm.len()];
    for (position, dim) in out_perm.iter().enumerate() {
        inverse[*dim] = position;
    }
    transpose(&out, Some(&inverse))
}

/// Source `reduce_window`.
pub fn reduce_window(
    operand: &NdArrayValue,
    init_value: NdArrayScalar,
    computation: ReduceComputation,
    window_dimensions: &[usize],
    window_strides: &[usize],
    padding: &str,
    base_dilation: &[usize],
) -> Result<NdArrayValue, NdArrayValueError> {
    let pads = padtype_to_pads(operand.shape(), window_dimensions, window_strides, padding)?;
    let mut wrapped_shape: Vec<isize> = vec![1, 1];
    wrapped_shape.extend(operand.shape().iter().map(|size| *size as isize));
    let mut wrapped = operand.reshape(&wrapped_shape)?;
    let init_f64 = host_scalar_to_f64(init_value);
    if base_dilation.iter().any(|factor| *factor > 1) {
        wrapped = dilate(&wrapped, base_dilation, init_f64)?;
    }
    let mut rhs_shape = wrapped.shape()[..2].to_vec();
    rhs_shape.extend(window_dimensions.iter().copied());
    let view = conv_view(&wrapped, &rhs_shape, window_strides, &pads, init_f64)?;
    let window_rank = window_dimensions.len();
    // The last axes of the view are the channel axis plus the window axes.
    let axes: Vec<isize> = ((view.view.ndim() - window_rank - 1)..view.view.ndim())
        .map(|axis| axis as isize)
        .collect();
    let reduced = reduce(&view.view, init_value, computation, &axes)?;
    // Drop the leading batch placeholder dimension.
    let mut out_shape: Vec<isize> = reduced.shape()[1..]
        .iter()
        .map(|size| *size as isize)
        .collect();
    if out_shape.is_empty() {
        out_shape.push(1);
    }
    let reshaped = reduced.reshape(&out_shape)?;
    Ok(reshaped)
}

fn host_scalar_to_f64(value: NdArrayScalar) -> f64 {
    match value {
        NdArrayScalar::Bool(flag) => {
            if flag {
                1.0
            } else {
                0.0
            }
        }
        NdArrayScalar::I64(value) => value as f64,
        NdArrayScalar::U64(value) => value as f64,
        NdArrayScalar::F32(value) => f64::from(value),
        NdArrayScalar::F64(value) => value,
        NdArrayScalar::C64(value) => f64::from(value.re),
        NdArrayScalar::C128(value) => value.re,
    }
}

/// Source `top_k`.
pub fn top_k(
    operand: &NdArrayValue,
    k: usize,
    axis: isize,
    is_stable: bool,
) -> Result<(NdArrayValue, NdArrayValue), NdArrayValueError> {
    let rank = operand.ndim() as isize;
    let axis = if axis < 0 { rank + axis } else { axis };
    if axis < 0 || axis >= rank {
        return Err(NdArrayValueError::AxisOutOfBounds {
            axis: axis as usize,
            ndim: operand.ndim(),
        });
    }
    let axis = axis as usize;
    let flipped = rev(operand, &[axis])?;
    let mut indices = argsort(&flipped, axis as isize)?;
    indices = do_flip_indices(&indices, operand.shape()[axis], axis)?;
    let mut ranges: Vec<(usize, usize)> =
        operand.shape().iter().map(|size| (0usize, *size)).collect();
    ranges[axis] = (0, k.min(operand.shape()[axis]));
    let sliced = indices.slice_ranges(&ranges)?;
    let values = gather_along_axis(operand, &sliced, axis as isize)?;
    let _ = is_stable;
    Ok((values, sliced.cast(DType::Int32)?))
}

fn do_flip_indices(
    indices: &NdArrayValue,
    axis_size: usize,
    axis: usize,
) -> Result<NdArrayValue, NdArrayValueError> {
    let flipped = rev(indices, &[axis])?;
    let size = axis_size as i64 - 1;
    let flipped_values = match flipped.storage() {
        NdArrayStorage::I64(values) => values.clone(),
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "top_k",
                dtype: other.dtype(),
            });
        }
    };
    let values: Vec<Num> = flipped_values
        .into_iter()
        .map(|value| Num::I(i128::from(size - value)))
        .collect();
    NdArrayValue::from_storage(
        indices.shape().to_vec(),
        super::ndarray_host::nums_to_storage(&values, DType::Int64),
    )
}

// ---------------------------------------------------------------------------
// Special functions (`scipy.special` -> `so-special`)
// ---------------------------------------------------------------------------

fn special_unary(
    x: &NdArrayValue,
    operation: impl Fn(f64) -> f64,
) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let result = as_f64(x)?.map_float(operation)?;
    cast_like(&result, dtype)
}

fn special_binary(
    dtype: DType,
    left: &NdArrayValue,
    right: &NdArrayValue,
    operation: impl Fn(f64, f64) -> f64,
) -> Result<NdArrayValue, NdArrayValueError> {
    let shape = broadcast_shapes(left.shape(), right.shape())?;
    let left = left.broadcast_to(&shape)?.cast(DType::Float64)?;
    let right = right.broadcast_to(&shape)?.cast(DType::Float64)?;
    let left_values = f64_values(&left)?;
    let right_values = f64_values(&right)?;
    let values: Vec<f64> = left_values
        .iter()
        .zip(right_values.iter())
        .map(|(left, right)| operation(*left, *right))
        .collect();
    cast_like(
        &NdArrayValue::from_storage(shape, NdArrayStorage::F64(values))?,
        dtype,
    )
}

fn scalar_betainc(a: f64, b: f64, x: f64) -> f64 {
    let a_is_zero = a == 0.0 || b == f64::INFINITY;
    let b_is_zero = b == 0.0 || a == f64::INFINITY;
    let x_is_zero = x == 0.0;
    let x_is_one = x == 1.0;

    if a.is_nan()
        || b.is_nan()
        || x.is_nan()
        || a < 0.0
        || b < 0.0
        || x < 0.0
        || x > 1.0
        || (a_is_zero && b_is_zero)
    {
        return f64::NAN;
    }
    if (a_is_zero && !x_is_zero) || (b_is_zero && x_is_one) {
        return 1.0;
    }
    if (b_is_zero && !x_is_one) || (a_is_zero && x_is_zero) {
        return 0.0;
    }
    if x_is_zero {
        return 0.0;
    }
    if x_is_one {
        return 1.0;
    }
    so_special::betainc(a, b, x)
}

fn scalar_igamma(a: f64, x: f64) -> f64 {
    let a_is_zero = a == 0.0;
    let x_is_zero = x == 0.0;
    let a_is_inf = a == f64::INFINITY;
    let x_is_inf = x == f64::INFINITY;

    if a.is_nan()
        || x.is_nan()
        || a < 0.0
        || x < 0.0
        || (a_is_zero && x_is_zero)
        || (a_is_inf && x_is_inf)
    {
        return f64::NAN;
    }
    if x_is_inf {
        return 1.0;
    }
    if x_is_zero || a_is_inf {
        return 0.0;
    }
    if a_is_zero {
        return if x >= 1.0 { 1.0 } else { f64::NAN };
    }
    so_special::gammainc(a, x)
}

fn scalar_igammac(a: f64, x: f64) -> f64 {
    let a_is_zero = a == 0.0;
    let x_is_zero = x == 0.0;
    let a_is_inf = a == f64::INFINITY;
    let x_is_inf = x == f64::INFINITY;

    if a.is_nan()
        || x.is_nan()
        || a < 0.0
        || x < 0.0
        || (a_is_zero && x_is_zero)
        || (a_is_inf && x_is_inf)
    {
        return f64::NAN;
    }
    if x_is_inf || a_is_zero {
        return 0.0;
    }
    if a_is_inf || x_is_zero {
        return 1.0;
    }
    so_special::gammaincc(a, x)
}

/// Source `betainc`.
pub fn betainc(a: &NdArrayValue, b: &NdArrayValue, x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = x.dtype();
    let shape = broadcast_shapes(&broadcast_shapes(a.shape(), b.shape())?, x.shape())?;
    let a = a.broadcast_to(&shape)?.cast(DType::Float64)?;
    let b = b.broadcast_to(&shape)?.cast(DType::Float64)?;
    let x = x.broadcast_to(&shape)?.cast(DType::Float64)?;
    let a_values = f64_values(&a)?;
    let b_values = f64_values(&b)?;
    let x_values = f64_values(&x)?;
    let values: Vec<f64> = a_values
        .iter()
        .zip(b_values.iter())
        .zip(x_values.iter())
        .map(|((a, b), x)| scalar_betainc(*a, *b, *x))
        .collect();
    cast_like(
        &NdArrayValue::from_storage(shape, NdArrayStorage::F64(values))?,
        dtype,
    )
}

/// Source `lgamma`.
pub fn lgamma(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::lgamma)
}

/// Source `digamma`.
pub fn digamma(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::digamma)
}

/// Source `igamma` (`scipy.special.gammainc`).
pub fn igamma(a: &NdArrayValue, x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_binary(x.dtype(), a, x, scalar_igamma)
}

/// Source `igammac` (`scipy.special.gammaincc`).
pub fn igammac(a: &NdArrayValue, x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_binary(x.dtype(), a, x, scalar_igammac)
}

/// Source `erf`.
pub fn erf(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::erf)
}

/// Source `erfc`.
pub fn erfc(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::erfc)
}

/// Source `erf_inv`.
pub fn erf_inv(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::erfinv)
}

/// Source `bessel_i0e`.
pub fn bessel_i0e(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::bessel_i0e)
}

/// Source `bessel_i1e`.
pub fn bessel_i1e(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::bessel_i1e)
}

/// Source `ragged_dot`: grouped matrix products selected by row ranges.
pub fn ragged_dot(
    lhs: &NdArrayValue,
    rhs: &NdArrayValue,
    group_sizes: &NdArrayValue,
) -> Result<NdArrayValue, NdArrayValueError> {
    if lhs.ndim() != 2 || rhs.ndim() != 3 || group_sizes.ndim() != 1 {
        return Err(NdArrayValueError::Message(
            "ragged_dot expects lhs [m, k], rhs [groups, k, n] and group_sizes [groups]".to_owned(),
        ));
    }
    let (m, lhs_k) = (lhs.shape()[0], lhs.shape()[1]);
    let (groups, rhs_k, n) = (rhs.shape()[0], rhs.shape()[1], rhs.shape()[2]);
    if lhs_k != rhs_k || groups != group_sizes.shape()[0] {
        return Err(NdArrayValueError::Message(
            "ragged_dot dimension mismatch".to_owned(),
        ));
    }
    if lhs.dtype() != rhs.dtype() {
        return Err(NdArrayValueError::Message(
            "ragged_dot requires matching operand dtypes".to_owned(),
        ));
    }
    let sizes = match group_sizes.storage() {
        NdArrayStorage::I32(values) => values.iter().map(|value| i64::from(*value)).collect(),
        NdArrayStorage::I64(values) => values.clone(),
        other => {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "ragged_dot:group_sizes",
                dtype: other.dtype(),
            });
        }
    };
    let zero = NdArrayValue::zeros(vec![m, n], lhs.dtype())?;
    let mut out = zero.clone();
    let mut start = 0_i64;
    for (group, size) in sizes.iter().enumerate() {
        let stop = start + *size;
        if stop > m as i64 {
            return Err(NdArrayValueError::Message(
                "ragged_dot group sizes exceed the row count".to_owned(),
            ));
        }
        let rows: Vec<i64> = (0..m as i64)
            .filter(|row| *row >= start && *row < stop)
            .collect();
        if rows.is_empty() {
            start = stop;
            continue;
        }
        let slice = rhs.slice_ranges(&[(group, group + 1), (0, rhs_k), (0, n)])?;
        let matrix = slice.reshape(&[rhs_k as isize, n as isize])?;
        let product = dot_general(lhs, &matrix, &((vec![1], vec![0]), (vec![], vec![])))?;
        let mut mask_values = Vec::with_capacity(m * n);
        for row in 0..m {
            let selected = (row as i64) >= start && (row as i64) < stop;
            for _ in 0..n {
                mask_values.push(selected);
            }
        }
        let mask = NdArrayValue::from_storage(vec![m, n], NdArrayStorage::Bool(mask_values))?;
        out = out.binary(&where_select(&mask, &product, &zero)?, BinOp::Add)?;
        start = stop;
    }
    Ok(out)
}

/// Source `ndtr` (standard normal CDF).
pub fn ndtr(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::norm_cdf)
}

/// Source `log_ndtr`.
pub fn log_ndtr(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::log_ndtr)
}

/// Source `ndtri` (inverse standard normal CDF).
pub fn ndtri(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::norm_ppf)
}

fn wrap_imag_f32(im: f32) -> f32 {
    if !im.is_finite() {
        return im;
    }
    let pi = std::f32::consts::PI;
    let tau = std::f32::consts::TAU;
    let mut m = (im + pi) % tau;
    if m < 0.0 {
        m += tau;
    }
    m - pi
}

fn wrap_imag_f64(im: f64) -> f64 {
    if !im.is_finite() {
        return im;
    }
    let pi = std::f64::consts::PI;
    let tau = std::f64::consts::TAU;
    let mut m = (im + pi) % tau;
    if m < 0.0 {
        m += tau;
    }
    m - pi
}

fn complex_logaddexp_f32(a: Complex32, b: Complex32) -> Complex32 {
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex32::new(f32::NAN, f32::NAN);
    }
    let c = if (a.re, a.im) >= (b.re, b.im) { a } else { b };
    let delta = (a + b) - c * Complex32::new(2.0, 0.0);
    let res = c + (Complex32::new(1.0, 0.0) + delta.exp()).ln();
    Complex32::new(res.re, wrap_imag_f32(res.im))
}

fn complex_logaddexp_f64(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let c = if (a.re, a.im) >= (b.re, b.im) { a } else { b };
    let delta = (a + b) - c * Complex64::new(2.0, 0.0);
    let res = c + (Complex64::new(1.0, 0.0) + delta.exp()).ln();
    Complex64::new(res.re, wrap_imag_f64(res.im))
}

/// Source `logaddexp`.
pub fn logaddexp(x: &NdArrayValue, y: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    let dtype = crate::_src::ndarray_host::numpy_result_type(&[x.dtype(), y.dtype()])?;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        return zip_complex(x, y, complex_logaddexp_f32, complex_logaddexp_f64);
    }
    let shape = broadcast_shapes(x.shape(), y.shape())?;
    let x_values = f64_values(&x.broadcast_to(&shape)?.cast(DType::Float64)?)?;
    let y_values = f64_values(&y.broadcast_to(&shape)?.cast(DType::Float64)?)?;
    let values: Vec<f64> = x_values
        .iter()
        .zip(y_values.iter())
        .map(|(x, y)| so_special::logaddexp(*x, *y))
        .collect();
    cast_like(
        &NdArrayValue::from_storage(shape, NdArrayStorage::F64(values))?,
        dtype,
    )
}

/// Source `expit`.
pub fn expit(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::expit)
}

/// Source `logit`.
pub fn logit(x: &NdArrayValue) -> Result<NdArrayValue, NdArrayValueError> {
    special_unary(x, so_special::logit)
}
