//! Port of `jax/_src/lax/trig.py` (trigonometric helpers over `f64`).
//!
//! The array path mirrors the pinned lowering: `_xor_signbit`,
//! `_reduce_half_turns`, `_sinpi_poly`, `_cospi_poly` and the quarter-turn
//! selection are shared by `sinpi_core` (`_sinpi_impl`) and `cospi_core`
//! (`_cospi_impl`), so both reduce the same way and differ only in the
//! selected quarter turns and the sign handling.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax::{
    self, add, bitcast_convert_type_p, convert_element_type, host_params, mul, neg,
    round_with_method, select, sub, RoundingMethod,
};
use crate::_src::lax::other::scalar_of_dtype;
use crate::_src::numpy::lax_numpy as jnp;

pub fn sin(x: f64) -> f64 {
    x.sin()
}

pub fn cos(x: f64) -> f64 {
    x.cos()
}

pub fn tan(x: f64) -> f64 {
    x.tan()
}

pub fn asin(x: f64) -> f64 {
    x.asin()
}

pub fn acos(x: f64) -> f64 {
    x.acos()
}

pub fn atan(x: f64) -> f64 {
    x.atan()
}

pub fn atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

pub fn sinh(x: f64) -> f64 {
    x.sinh()
}

pub fn cosh(x: f64) -> f64 {
    x.cosh()
}

pub fn tanh(x: f64) -> f64 {
    x.tanh()
}

pub fn asinh(x: f64) -> f64 {
    x.asinh()
}

pub fn acosh(x: f64) -> f64 {
    x.acosh()
}

pub fn atanh(x: f64) -> f64 {
    x.atanh()
}

/// Accurate `sin(pi * x)` reducing `x` modulo 2 before evaluating.
pub fn sinpi(x: f64) -> f64 {
    let r = x.rem_euclid(2.0);
    if r == 0.0 || r == 1.0 {
        0.0
    } else if r == 0.5 {
        1.0
    } else if r == 1.5 {
        -1.0
    } else {
        (PI * r).sin()
    }
}

/// Accurate `cos(pi * x)` reducing `x` modulo 2 before evaluating.
pub fn cospi(x: f64) -> f64 {
    let r = x.rem_euclid(2.0);
    if r == 0.5 || r == 1.5 {
        0.0
    } else if r == 0.0 {
        1.0
    } else if r == 1.0 {
        -1.0
    } else {
        (PI * r).cos()
    }
}

// `_PI_HI_*` and the `sin(pi * r)` / `cos(pi * r)` coefficients for `r` in
// [-0.25, 0.25], in ascending degree order (`_SINPI_*` / `_COSPI_*`).
// `_PI_HI_32` is single-precision pi widened to `f64`.
const PI_HI_32: f64 = 3.1415927410125732;
const SINPI_32: [f64; 5] = [
    -8.742277657347586e-8,
    -5.167712688446045,
    2.5501561164855957,
    -0.5990419387817383,
    0.07977344840765,
];
const COSPI_32: [f64; 5] = [
    1.0,
    -4.934802055358887,
    4.058698654174805,
    -1.3348358869552612,
    0.22974522411823273,
];
const PI_HI_64: f64 = PI;
const SINPI_64: [f64; 8] = [
    1.2246467991473532e-16,
    -5.16771278004997,
    2.5501640398773993,
    -0.5992645293253609,
    0.08214588679407021,
    -0.007370434591056571,
    0.0004663346244871942,
    -0.000021944185755024618,
];
const COSPI_64: [f64; 8] = [
    1.0,
    -4.934802200544679,
    4.058712126416686,
    -1.3352627688465395,
    0.23533062996476511,
    -0.025806880706983455,
    0.0019294114787397313,
    -0.00010333140030745306,
];

/// Source `lax.polynomial`: unrolled Horner evaluation of ascending-degree
/// coefficients.
fn polynomial(coeffs: &[f64], u: &CoreIrValue, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let (last, rest) = coeffs
        .split_last()
        .ok_or_else(|| value_error("polynomial requires coefficients"))?;
    rest.iter()
        .rev()
        .try_fold(scalar_of_dtype(*last, dtype)?, |acc, &c| {
            add(&mul(&acc, u)?, &scalar_of_dtype(c, dtype)?)
        })
}

/// Source `full_like(x, value)`: `value` in the dtype of `x`, broadcast to its
/// shape.
fn full_like(x: &CoreIrValue, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let filled = scalar_of_dtype(value, jnp::value_dtype(x)?)?;
    jnp::broadcast_to(&filled, &jnp::shape(x)?)
}

/// Source `_xor_signbit`: flips the sign bit of `y` wherever `x` has its sign
/// bit set, so `sinpi` of a negative input keeps the sign of signed zeros.
///
/// The source bitcasts to the unsigned dtype and masks with `1 << (bits - 1)`;
/// the signed dtypes below carry the identical bit pattern (`Int32::MIN` /
/// `Int64::MIN`), and `and`/`xor`/`bitcast_convert_type` are bit operations, so
/// the result is bit-for-bit the same.
fn xor_signbit(y: &CoreIrValue, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = jnp::value_dtype(y)?;
    let wide = dtype == DType::Float64;
    let bit_dtype = if wide { DType::Int64 } else { DType::Int32 };
    let bitcast = |value: &CoreIrValue, target: DType| {
        jnp::apply(
            bitcast_convert_type_p(),
            std::slice::from_ref(value),
            host_params(vec![("new_dtype", Arc::new(target) as CoreIrValue)]),
        )
    };
    let sign_mask = if wide {
        jnp::asarray(i64::MIN)?
    } else {
        jnp::asarray(i32::MIN)?
    };
    let flipped = lax::bitwise_xor(
        &bitcast(y, bit_dtype)?,
        &lax::bitwise_and(&bitcast(x, bit_dtype)?, &sign_mask)?,
    )?;
    bitcast(&flipped, dtype)
}

/// Source `_reduce_half_turns`: reduces `|x|` into a quarter-turn index `q` in
/// `{0, 1, 2, 3}`, a remainder `r` in [-0.25, 0.25] and the finiteness mask.
fn reduce_half_turns(
    x: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let dtype = jnp::value_dtype(x)?;
    let f = |value: f64| scalar_of_dtype(value, dtype);
    // Every finite float with |x| >= 2^24 (float32) or 2^53 (float64) is
    // already an even integer.
    let even_int_threshold = f(2.0_f64.powi(if dtype == DType::Float64 { 53 } else { 24 }))?;

    let ax = lax::abs(x)?;
    let is_fin = lax::lt(&ax, &f(f64::INFINITY)?)?;

    // Replace non-finite inputs with 0.0, then subtract the nearest multiple of
    // 2 so ax_mod2 is in [-1, 1] with no rounding error.
    let clamped = lax::bitwise_and(&is_fin, &lax::lt(&ax, &even_int_threshold)?)?;
    let ax_clamped = select(&clamped, &ax, &full_like(x, 0.0)?)?;
    let round = |value: &CoreIrValue| round_with_method(value, RoundingMethod::ToNearestEven);
    let two_turns = round(&mul(&f(0.5)?, &ax_clamped)?)?;
    let ax_mod2 = sub(&ax_clamped, &mul(&f(2.0)?, &two_turns)?)?;

    // `ax_mod2 = 0.5 * k + r` with `k` in {-2, -1, 0, 1, 2}; subtracting the
    // exact half-integer `0.5 * k` is error free.
    let k = round(&mul(&f(2.0)?, &ax_mod2)?)?;
    let r = sub(&ax_mod2, &mul(&f(0.5)?, &k)?)?;
    let q = lax::bitwise_and(
        &convert_element_type(&k, DType::Int32)?,
        &jnp::asarray(3_i32)?,
    )?;
    Ok((r, q, is_fin))
}

/// Source `_sinpi_poly`: `pi * r` evaluated as `pi_hi * r + r * polynomial(u)`.
fn sinpi_poly(r: &CoreIrValue, u: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = jnp::value_dtype(r)?;
    let (pi_hi, coeffs): (f64, &[f64]) = if dtype == DType::Float64 {
        (PI_HI_64, &SINPI_64)
    } else {
        (PI_HI_32, &SINPI_32)
    };
    add(
        &mul(&scalar_of_dtype(pi_hi, dtype)?, r)?,
        &mul(r, &polynomial(coeffs, u, dtype)?)?,
    )
}

/// Source `_cospi_poly`.
fn cospi_poly(u: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = jnp::value_dtype(u)?;
    let coeffs: &[f64] = if dtype == DType::Float64 {
        &COSPI_64
    } else {
        &COSPI_32
    };
    polynomial(coeffs, u, dtype)
}

/// `_sinpi_impl`: quarter turns on |x| >= 0 select `+s`, `+c`, `-s`, `-c`.
pub(crate) fn sinpi_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (r, q, is_fin) = reduce_half_turns(x)?;
    let u = mul(&r, &r)?;
    let s = sinpi_poly(&r, &u)?;
    let c = cospi_poly(&u)?;
    let quarter = |index: i32| lax::eq(&q, &jnp::asarray(index)?);
    let res = select(
        &quarter(0)?,
        &s,
        &select(
            &quarter(1)?,
            &c,
            &select(&quarter(2)?, &neg(&s)?, &neg(&c)?)?,
        )?,
    )?;
    // Normalize zeros on |x| >= 0 to +0.0 (at odd integers `-s` is -0.0), then
    // apply the sign of `x` so `sinpi(n)` has the same sign as `n`.
    let zero = full_like(x, 0.0)?;
    let res = select(&lax::eq(&res, &zero)?, &zero, &res)?;
    let res = xor_signbit(&res, x)?;
    select(&is_fin, &res, &full_like(x, f64::NAN)?)
}

/// `_cospi_impl`: quarter turns on |x| >= 0 select `+c`, `-s`, `-c`, `+s`.
pub(crate) fn cospi_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (r, q, is_fin) = reduce_half_turns(x)?;
    let u = mul(&r, &r)?;
    let s = sinpi_poly(&r, &u)?;
    let c = cospi_poly(&u)?;
    let quarter = |index: i32| lax::eq(&q, &jnp::asarray(index)?);
    let res = select(
        &quarter(0)?,
        &c,
        &select(
            &quarter(1)?,
            &neg(&s)?,
            &select(&quarter(2)?, &neg(&c)?, &s)?,
        )?,
    )?;
    // At half-integers with q == 1, `-s` is -0.0; IEEE 754 requires +0.0 there.
    let zero = full_like(x, 0.0)?;
    let res = select(&lax::eq(&res, &zero)?, &zero, &res)?;
    select(&is_fin, &res, &full_like(x, f64::NAN)?)
}
