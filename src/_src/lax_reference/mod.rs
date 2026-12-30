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


mod dot_conv_special;
mod shape_slice_sort;

pub use self::dot_conv_special::*;
pub use self::shape_slice_sort::*;
use self::shape_slice_sort::{gather_along_axis, integers_from_u128, numeric_storage, storage_nums};
