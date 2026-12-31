//! Port of `jax/_src/lax/trig.py` (trigonometric helpers over `f64`).

use crate::_src::core::{CoreIrError, CoreIrValue};
use std::f64::consts::PI;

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

/// _cospi_impl on real arrays, using the coefficients from lax/trig.py.
pub(crate) fn cospi_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax::{self, RoundingMethod, add, mul, neg, select, sub};
    use crate::_src::numpy::lax_numpy as jnp;
    let dtype = jnp::value_dtype(x)?;
    let f = |v| crate::_src::lax::other::scalar_of_dtype(v, dtype);
    let wide = dtype == crate::_src::dtypes::DType::Float64;
    let (sin, cos): (&[f64], &[f64]) = if wide {
        (
            &[
                1.2246467991473532e-16,
                -5.16771278004997,
                2.5501640398773993,
                -0.5992645293253609,
                0.08214588679407021,
                -0.007370434591056571,
                0.0004663346244871942,
                -0.000021944185755024618,
            ],
            &[
                1.0,
                -4.934802200544679,
                4.058712126416686,
                -1.3352627688465395,
                0.23533062996476511,
                -0.025806880706983455,
                0.0019294114787397313,
                -0.00010333140030745306,
            ],
        )
    } else {
        (
            &[
                -8.742277657347586e-8,
                -5.167712688446045,
                2.5501561164855957,
                -0.5990419387817383,
                0.07977344840765,
            ],
            &[
                1.0,
                -4.934802055358887,
                4.058698654174805,
                -1.3348358869552612,
                0.22974522411823273,
            ],
        )
    };
    let shape = jnp::shape(x)?;
    let zero = jnp::broadcast_to(&f(0.0)?, &shape)?;
    let ax = lax::abs(x)?;
    let finite = lax::lt(&ax, &f(f64::INFINITY)?)?;
    let threshold = f(2.0_f64.powi(if wide { 53 } else { 24 }))?;
    let ax = select(&lax::lt(&ax, &threshold)?, &ax, &zero)?;
    let round = |v: &CoreIrValue| lax::round_with_method(v, RoundingMethod::ToNearestEven);
    let half = f(0.5)?;
    let two = f(2.0)?;
    let turns = round(&mul(&half, &ax)?)?;
    let reduced = sub(&ax, &mul(&two, &turns)?)?;
    let k = round(&mul(&two, &reduced)?)?;
    let r = sub(&reduced, &mul(&half, &k)?)?;
    let q = lax::convert_element_type(&k, crate::_src::dtypes::DType::Int32)?;
    let q = lax::bitwise_and(&q, &jnp::asarray(3_i32)?)?;
    let u = mul(&r, &r)?;
    let polynomial = |coeff: &[f64]| {
        let (last, rest) = coeff.split_last().expect("non-empty coefficients");
        rest.iter()
            .rev()
            .try_fold(f(*last)?, |acc, &c| add(&mul(&acc, &u)?, &f(c)?))
    };
    let s = add(&mul(&f(PI)?, &r)?, &mul(&r, &polynomial(sin)?)?)?;
    let c = polynomial(cos)?;
    let quadrant = |i: i32| lax::eq(&q, &jnp::asarray(i)?);
    let y = select(&quadrant(2)?, &neg(&c)?, &s)?;
    let y = select(&quadrant(1)?, &neg(&s)?, &y)?;
    let y = select(&quadrant(0)?, &c, &y)?;
    let y = select(&lax::eq(&y, &zero)?, &zero, &y)?;
    select(&finite, &y, &jnp::broadcast_to(&f(f64::NAN)?, &shape)?)
}
