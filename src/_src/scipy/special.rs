//! Special functions from `jax/_src/scipy/special.py`, composed over `lax` primitives.
//!
//! Numerical cores live at their upstream `src/_src/lax/{bessel,erf,special}.rs` paths.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::numpy::NumpyOperand;

/// `jax.scipy.special.gammaln` (`chlo.lgamma`, `jax/_src/scipy/special.py:61`).
fn gammaln_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary_prim(x, crate::_src::lax::lax::lgamma_p())
}
pub fn gammaln<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| gammaln_core(&v)))
}

/// `jax.scipy.special.digamma` (`chlo.digamma`, `jax/_src/scipy/special.py:487`).
pub fn digamma<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::digamma_p())),
    )
}

fn promote_inexact_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    let dt = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let target = match dt {
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => dt,
        DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    if dt == target {
        Ok(Arc::clone(x))
    } else {
        crate::_src::numpy::lax_numpy::astype(x, target)
    }
}

fn scalar_like_dtype(
    dtype: crate::_src::dtypes::DType,
    value: f64,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    match dtype {
        DType::Float64 => jnp::scalar_f64(value),
        DType::Complex64 => {
            lax::complex(&jnp::scalar_f32(value as f32)?, &jnp::scalar_f32(0.0)?)
        }
        DType::Complex128 => lax::complex(&jnp::scalar_f64(value)?, &jnp::scalar_f64(0.0)?),
        _ => jnp::scalar_f32(value as f32),
    }
}

fn unary_prim(
    x: &CoreIrValue,
    prim: &crate::_src::core::PrimitiveRef,
) -> Result<CoreIrValue, CoreIrError> {
    let x = promote_inexact_core(x)?;
    crate::_src::numpy::lax_numpy::unary(prim, &x)
}

/// `jax.scipy.special.expit` (matching `jax/_src/scipy/special.py:1589-1604`).
pub fn expit<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::logistic_p())),
    )
}

/// `jax.scipy.special.logit` (matching `jax/_src/scipy/special.py:1539-1586`).
fn logit_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::{lax_numpy as jnp, ufuncs};
    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let shape = jnp::shape(&x)?;
    let scalar_bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let half = scalar_bcast(0.5)?;
    let one = scalar_bcast(1.0)?;
    let two = scalar_bcast(2.0)?;
    let quarter = scalar_bcast(0.25)?;
    let lt_half = ufuncs::less(&x, &half)?;
    let one_minus_x = lax::sub(&one, &x)?;
    let p = lax::select(&lt_half, &x, &one_minus_x)?;
    let half_minus_x = lax::sub(&half, &x)?;
    let x_minus_half = lax::sub(&x, &half)?;
    let d = lax::select(&lt_half, &half_minus_x, &x_minus_half)?;
    let near_half = ufuncs::less_equal(&d, &quarter)?;
    let two_d_over_p = lax::div(&lax::mul(&two, &d)?, &p)?;
    let neg_p = lax::neg(&p)?;
    let l1p = lax::log1p(&lax::select(&near_half, &two_d_over_p, &neg_p)?)?;
    let neg_l1p = lax::neg(&l1p)?;
    let far_branch = lax::sub(&lax::log(&p)?, &l1p)?;
    let res = lax::select(&near_half, &neg_l1p, &far_branch)?;
    let neg_res = lax::neg(&res)?;
    lax::select(&lt_half, &res, &neg_res)
}
pub fn logit<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| logit_core(&v)))
}

/// `jax.scipy.special.ndtr` (`jax/_src/lax/erf.rs`).
pub fn ndtr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| crate::_src::lax::erf::ndtr_core(&v)))
}

/// `jax.scipy.special.log_ndtr` (`jax/_src/lax/erf.rs`).
pub fn log_ndtr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| crate::_src::lax::erf::log_ndtr_core(&v)))
}

/// `jax.scipy.special.ndtri` (`jax/_src/lax/erf.rs`).
pub fn ndtri<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| crate::_src::lax::erf::ndtri_core(&v)))
}

/// `jax.scipy.special.erf` (`chlo.erf`).
pub fn erf<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::erf_p())),
    )
}

/// `jax.scipy.special.erfc` (`chlo.erfc`).
pub fn erfc<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::erfc_p())),
    )
}

/// `jax.scipy.special.erfinv` (`chlo.erf_inv`).
pub fn erfinv<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::erf_inv_p())),
    )
}

/// `jax.scipy.special.betainc` (`jax/_src/lax/special.rs`).
pub fn betainc<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    x: &X,
) -> A::Output {
    A::finish((|| {
        crate::_src::lax::special::betainc_core(&a.core_value()?, &b.core_value()?, &x.core_value()?)
    })())
}

/// `jax.scipy.special.gammainc` (`jax/_src/lax/special.rs`).
pub fn gammainc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| crate::_src::lax::special::gammainc_core(&a.core_value()?, &x.core_value()?, false))())
}

/// `jax.scipy.special.gammaincc` (`jax/_src/lax/special.rs`).
pub fn gammaincc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| crate::_src::lax::special::gammainc_core(&a.core_value()?, &x.core_value()?, true))())
}

/// `jax.scipy.special.gamma` for real and complex operands.
fn gamma_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::scipy::gamma::gamma(x)
}
pub fn gamma<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| gamma_core(&v)))
}

/// `jax.scipy.special.betaln`.
pub fn betaln<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish((|| crate::_src::scipy::betaln::betaln(&a.core_value()?, &b.core_value()?))())
}

fn is_complex_dtype(dtype: crate::_src::dtypes::DType) -> bool {
    crate::_src::dtypes::issubdtype(dtype, crate::_src::dtypes::DTypeKind::ComplexFloating)
}

/// `jax.scipy.special.gammasgn` via `lax` primitives (`jax/_src/scipy/special.py:91-133`).
pub(crate) fn gammasgn_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let dt = jnp::value_dtype(x)?;
    if is_complex_dtype(dt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "gammasgn does not support complex-valued inputs.",
        )));
    }
    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let shape = jnp::shape(&x)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let int_dt = match dt {
        DType::Float64 => DType::Int64,
        _ => DType::Int32,
    };
    let zero = bcast(0.0)?;
    let one = bcast(1.0)?;
    let neg_one = bcast(-1.0)?;
    let two = bcast(2.0)?;
    let nan = bcast(f64::NAN)?;
    let zero_i = {
        let s = match int_dt {
            DType::Int64 => jnp::scalar_i64(0)?,
            _ => jnp::scalar_i32_val(0)?,
        };
        if shape.is_empty() {
            s
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])?
        }
    };

    let floor_x = jnp::unary(lax::floor_p(), &x)?;
    let x_neg = lax::lt(&x, &zero)?;
    let is_nan = jnp::binary(lax::ne_p(), &x, &x)?;
    let neg_int_or_nan = jnp::binary(
        lax::or_p(),
        &jnp::binary(lax::and_p(), &x_neg, &jnp::binary(lax::eq_p(), &x, &floor_x)?)?,
        &is_nan,
    )?;
    let rem2 = jnp::binary(lax::rem_p(), &floor_x, &two)?;
    let odd_neg = jnp::binary(lax::and_p(), &x_neg, &jnp::binary(lax::ne_p(), &rem2, &zero)?)?;
    let bits = jnp::apply(
        lax::bitcast_convert_type_p(),
        std::slice::from_ref(&x),
        crate::_src::lax::lax::host_params(vec![("new_dtype", Arc::new(int_dt) as CoreIrValue)]),
    )?;
    let signbit = lax::lt(&bits, &zero_i)?;
    let neg_zero = jnp::binary(lax::and_p(), &jnp::binary(lax::eq_p(), &x, &zero)?, &signbit)?;
    let is_neg = jnp::binary(lax::or_p(), &odd_neg, &neg_zero)?;
    let signed = lax::select(&is_neg, &neg_one, &one)?;
    lax::select(&neg_int_or_nan, &nan, &signed)
}

/// `jax.scipy.special.beta` for real operands (`gammasgn(a)*gammasgn(b)*gammasgn(a+b)*exp(betaln(a, b))`).
fn beta_core(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let dt_a = jnp::value_dtype(a)?;
    let dt_b = jnp::value_dtype(b)?;
    if is_complex_dtype(dt_a) || is_complex_dtype(dt_b) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "beta does not support complex-valued inputs.",
        )));
    }
    let dtype = crate::_src::dtypes::to_inexact_dtype(dt_a.max(dt_b));
    let a = if dt_a == dtype { Arc::clone(a) } else { jnp::astype(a, dtype)? };
    let b = if dt_b == dtype { Arc::clone(b) } else { jnp::astype(b, dtype)? };
    let sa = jnp::shape(&a)?;
    let sb = jnp::shape(&b)?;
    let target = jnp::broadcast_shapes(&[&sa, &sb])?;
    let bcast_to = |v: &CoreIrValue, s: &[usize]| -> Result<CoreIrValue, CoreIrError> {
        if s == target {
            Ok(Arc::clone(v))
        } else {
            let dims: Vec<usize> = (target.len() - s.len()..target.len()).collect();
            lax::broadcast_in_dim(v, &target, &dims)
        }
    };
    let a = bcast_to(&a, &sa)?;
    let b = bcast_to(&b, &sb)?;
    let sign = lax::mul(
        &lax::mul(&gammasgn_core(&a)?, &gammasgn_core(&b)?)?,
        &gammasgn_core(&lax::add(&a, &b)?)?,
    )?;
    let bl = crate::_src::scipy::betaln::betaln(&a, &b)?;
    lax::mul(&sign, &lax::exp(&bl)?)
}
pub fn beta<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish((|| beta_core(&a.core_value()?, &b.core_value()?))())
}

/// `jax.scipy.special.bessel_i0e` (`jax/_src/lax/bessel.rs`).
pub fn bessel_i0e<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| crate::_src::lax::bessel::bessel_i0e_core(&v)))
}

/// `jax.scipy.special.bessel_i1e` (`chlo.bessel_i1e`, `jax/_src/scipy/special.py:2626`).
pub fn bessel_i1e<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::bessel_i1e_p())),
    )
}

// ---------------------------------------------------------------------------
// xlogy / xlog1py / factorial / comb / entr
// ---------------------------------------------------------------------------

use crate::numpy::lax_numpy as jnp;

fn const_like(x: &CoreIrValue, value: f32) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    jnp::astype(&crate::_src::numpy::lax_numpy::scalar_f32(value)?, dtype)
}

fn nan_like(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    const_like(x, f32::NAN)
}

fn inf_like(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    const_like(x, f32::INFINITY)
}

/// `jax.scipy.special.xlogy`: `x * log(y)` with `xlogy(0, y) = 0`, except that
/// a NaN `y` still propagates.
fn xlogy_core(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x, y])?;
    let (x, y) = (&promoted[0], &promoted[1]);
    let product = jnp::multiply(x, &jnp::log(y)?)?;
    let zero_x = jnp::equal(x, &const_like(x, 0.0)?)?;
    let nan_y = jnp::isnan(y)?;
    let nan_case = jnp::where_(&nan_y, &nan_like(x)?, &const_like(x, 0.0)?)?;
    jnp::where_(&zero_x, &nan_case, &product)
}
pub fn xlogy<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(x: &A, y: &B) -> A::Output {
    A::finish((|| xlogy_core(&x.core_value()?, &y.core_value()?))())
}

/// `jax.scipy.special.xlog1py`: `x * log1p(y)` with `xlog1py(0, y) = 0`.
fn xlog1py_core(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x, y])?;
    let (x, y) = (&promoted[0], &promoted[1]);
    let product = jnp::multiply(x, &jnp::log1p(y)?)?;
    let zero_x = jnp::equal(x, &const_like(x, 0.0)?)?;
    let nan_y = jnp::isnan(y)?;
    let nan_case = jnp::where_(&nan_y, &nan_like(x)?, &const_like(x, 0.0)?)?;
    jnp::where_(&zero_x, &nan_case, &product)
}
pub fn xlog1py<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(x: &A, y: &B) -> A::Output {
    A::finish((|| xlog1py_core(&x.core_value()?, &y.core_value()?))())
}

/// `jax.scipy.special.factorial` (`exact=True` is a `NotImplementedError`).
fn factorial_core(n: &CoreIrValue, exact: bool) -> Result<CoreIrValue, CoreIrError> {
    if exact {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "factorial with exact=True",
        )));
    }
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[n])?;
    let n = &promoted[0];
    let negative = jnp::less(n, &const_like(n, 0.0)?)?;
    let zero = const_like(n, 0.0)?;
    let one = const_like(n, 1.0)?;
    let safe = jnp::where_(&negative, &zero, n)?;
    let shifted = jnp::add(&safe, &one)?;
    let result = gamma_core(&shifted)?;
    jnp::where_(&negative, &zero, &result)
}
pub fn factorial<X: NumpyOperand + ?Sized>(n: &X, exact: bool) -> X::Output {
    X::finish(n.core_value().and_then(|v| factorial_core(&v, exact)))
}

/// `jax.scipy.special.comb` (`exact` is not a JAX parameter).
fn comb_core(
    n: &CoreIrValue,
    k: &CoreIrValue,
    repetition: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[n, k])?;
    let (n, k) = (&promoted[0], &promoted[1]);
    if repetition {
        let k_zero = jnp::equal(k, &const_like(k, 0.0)?)?;
        let n_nonneg = jnp::greater_equal(n, &const_like(n, 0.0)?)?;
        let cond = jnp::logical_and(&k_zero, &n_nonneg)?;
        let shifted = jnp::subtract(&jnp::add(n, k)?, &const_like(n, 1.0)?)?;
        let result = comb_core(&shifted, k, false)?;
        return jnp::where_(&cond, &const_like(n, 1.0)?, &result);
    }
    let zero = const_like(n, 0.0)?;
    let one = const_like(n, 1.0)?;
    let k_le_n = jnp::less_equal(k, n)?;
    let n_nonneg = jnp::greater_equal(n, &zero)?;
    let k_nonneg = jnp::greater_equal(k, &zero)?;
    let cond = jnp::logical_and(&jnp::logical_and(&k_le_n, &n_nonneg)?, &k_nonneg)?;
    let safe_n = jnp::where_(&cond, n, &zero)?;
    let safe_k = jnp::where_(&cond, k, &zero)?;
    let log_result = jnp::subtract(
        &jnp::subtract(
            &gammaln_core(&jnp::add(&safe_n, &one)?)?,
            &gammaln_core(&jnp::add(&safe_k, &one)?)?,
        )?,
        &gammaln_core(&jnp::add(&jnp::subtract(&safe_n, &safe_k)?, &one)?)?,
    )?;
    let result = jnp::exp(&log_result)?;
    jnp::where_(&cond, &result, &zero)
}
pub fn comb<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    n: &A,
    k: &B,
    repetition: bool,
) -> A::Output {
    A::finish((|| comb_core(&n.core_value()?, &k.core_value()?, repetition))())
}

/// `jax.scipy.special.entr`.
fn entr_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(crate::_src::numpy::lax_numpy::value_dtype(x)?) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "entr does not support complex-valued inputs.",
        )));
    }
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x])?;
    let x = &promoted[0];
    let is_nan = jnp::isnan(x)?;
    let zero = const_like(x, 0.0)?;
    let negative = jnp::less(x, &zero)?;
    let positive = jnp::greater(x, &zero)?;
    let neg_inf = jnp::negative(&inf_like(x)?)?;
    let entropy = jnp::negative(&jnp::multiply(x, &jnp::log(x)?)?)?;
    let zero_case = jnp::where_(&negative, &neg_inf, &zero)?;
    let res = jnp::where_(&positive, &entropy, &zero_case)?;
    jnp::where_(&is_nan, &nan_like(x)?, &res)
}
pub fn entr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| entr_core(&v)))
}

/// Elementwise `x * ln(y)` returning `0.0` when `x == 0.0`, propagating NaN `y`
/// (`scipy.special.xlogy`).
pub fn xlogy_f64(x: f64, y: f64) -> f64 {
    if y.is_nan() {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else {
        x * y.ln()
    }
}

/// Elementwise `x * ln(1 + y)` returning `0.0` when `x == 0.0` (`scipy.special.xlog1py`).
pub fn xlog1py_f64(x: f64, y: f64) -> f64 {
    if y.is_nan() {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else {
        x * y.ln_1p()
    }
}

/// Relative entropy `x * ln(x / y) - x + y` (`scipy.special.kl_div`).
pub fn kl_div_f64(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else if x > 0.0 && y > 0.0 {
        let d = x - y;
        let u = d / y;
        if u.abs() < 0.5 {
            x * u.ln_1p() - d
        } else {
            x * (x / y).ln() - d
        }
    } else if x == 0.0 && y >= 0.0 {
        y
    } else {
        f64::INFINITY
    }
}

/// Huber loss function `scipy.special.huber(delta, r)`.
pub fn huber_f64(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    let abs_r = r.abs();
    if abs_r <= delta {
        0.5 * r * r
    } else {
        delta * (abs_r - 0.5 * delta)
    }
}

/// Pseudo-Huber loss `delta^2 * (sqrt(1 + (r/delta)^2) - 1)`.
pub fn pseudo_huber_f64(delta: f64, r: f64) -> f64 {
    if delta <= 0.0 {
        return f64::INFINITY;
    }
    let d2 = delta * delta;
    d2 * ((1.0 + (r / delta).powi(2)).sqrt() - 1.0)
}

/// Names exported by the pinned `jax.scipy.special` facade.
pub const SCIPY_SPECIAL_PUBLIC_EXPORTS: &[&str] = &[
    "bernoulli",
    "bessel_jn",
    "beta",
    "betainc",
    "betaln",
    "boxcox",
    "boxcox1p",
    "comb",
    "dawsn",
    "digamma",
    "entr",
    "erf",
    "erfc",
    "erfcinv",
    "erfcx",
    "erfinv",
    "exp1",
    "expi",
    "expit",
    "expn",
    "factorial",
    "fresnel",
    "gamma",
    "gammainc",
    "gammaincc",
    "gammainccinv",
    "gammaincinv",
    "gammaln",
    "gammasgn",
    "hyp1f1",
    "hyp2f1",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "iv",
    "jn",
    "kl_div",
    "kn",
    "log_ndtr",
    "log_softmax",
    "loggamma",
    "logit",
    "logsumexp",
    "lpmn",
    "lpmn_values",
    "multigammaln",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "owens_t",
    "poch",
    "polygamma",
    "rel_entr",
    "sici",
    "softmax",
    "spence",
    "sph_harm_y",
    "wofz",
    "xlog1py",
    "xlogy",
    "yn",
    "zeta",
];

pub fn has_special_export(name: &str) -> bool {
    SCIPY_SPECIAL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy::{array_from_f32, array_from_f64, array_from_i64};
    use crate::Array;
    use ndarray::ArrayView1;

    fn f32_arr(v: &[f32]) -> CoreIrValue {
        array_from_f32(ArrayView1::from(v).into_dyn(), &[v.len()]).unwrap()
    }

    fn f64_arr(v: &[f64]) -> CoreIrValue {
        array_from_f64(ArrayView1::from(v).into_dyn(), &[v.len()]).unwrap()
    }

    fn i64_arr(v: &[i64]) -> CoreIrValue {
        array_from_i64(ArrayView1::from(v).into_dyn(), &[v.len()]).unwrap()
    }

    #[test]
    fn entr_and_xlogy_f64_propagate_nan() {
        let x = f64_arr(&[f64::NAN, 0.0]);
        let out = entr(&x).unwrap();
        // With default x64 disabled, JAX 0.12.1 canonicalizes float64 input to float32.
        let vals = Array::from_core(out).unwrap().as_f32_vec().unwrap();
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 0.0);
        assert!(xlogy_f64(0.0, f64::NAN).is_nan());
        assert_eq!(xlogy_f64(0.0, 2.0), 0.0);
    }

    #[test]
    fn betainc_gammainc_gammaincc_domain_boundaries_match_jax() {
        let a = f64_arr(&[0.0, 0.0, 1.0, 1.0, 0.0, -1.0]);
        let b = f64_arr(&[0.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
        let x = f64_arr(&[0.0, 0.0, 0.0, 1.0, 0.5, 0.5]);
        let out = betainc(&a, &b, &x).unwrap();
        let vals = Array::from_core(out).unwrap().as_f64_vec().unwrap();
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 0.0);
        assert_eq!(vals[2], 0.0);
        assert_eq!(vals[3], 1.0);
        assert_eq!(vals[4], 1.0);
        assert!(vals[5].is_nan());

        let ga = f64_arr(&[0.0, 0.0, 0.0, 1.0, f64::INFINITY, -1.0]);
        let gx = f64_arr(&[0.0, 0.5, 1.0, 0.0, 1.0, 1.0]);
        let inc = gammainc(&ga, &gx).unwrap();
        let incc = gammaincc(&ga, &gx).unwrap();
        let inc_v = Array::from_core(inc).unwrap().as_f64_vec().unwrap();
        let incc_v = Array::from_core(incc).unwrap().as_f64_vec().unwrap();
        assert!(inc_v[0].is_nan());
        assert!(inc_v[1].is_nan());
        assert_eq!(inc_v[2], 1.0);
        assert_eq!(inc_v[3], 0.0);
        assert_eq!(inc_v[4], 0.0);
        assert!(inc_v[5].is_nan());

        assert!(incc_v[0].is_nan());
        assert_eq!(incc_v[1], 0.0);
        assert_eq!(incc_v[2], 0.0);
        assert_eq!(incc_v[3], 1.0);
        assert_eq!(incc_v[4], 1.0);
        assert!(incc_v[5].is_nan());
    }

    #[test]
    fn gamma_supports_complex_and_int64_promotion() {
        let c128_re = f64_arr(&[0.0, -2.0, 0.25, 0.5, -1.5]);
        let c128_im = f64_arr(&[0.0, 0.0, 0.0, 1.0, 2.0]);
        let c128 = lax::complex(&c128_re, &c128_im).unwrap();
        let out = gamma(&c128).unwrap();
        assert_eq!(Array::from_core(out.clone()).unwrap().dtype(), DType::Complex128);
        let vals_re = Array::from_core(lax::real(&out).unwrap()).unwrap().as_f64_vec().unwrap();
        let vals_im = Array::from_core(lax::imag(&out).unwrap()).unwrap().as_f64_vec().unwrap();
        assert!(vals_re[0].is_nan() && vals_im[0].is_nan());
        assert!(vals_re[1].is_nan() && vals_im[1].is_nan());
        assert!((vals_re[2] - 3.6256099082219064).abs() < 1e-12 && vals_im[2].abs() < 1e-12);
        assert!(
            (vals_re[3] - 0.30069461726065616).abs() < 1e-12
                && (vals_im[3] - (-0.42496787943312353)).abs() < 1e-12
        );
        assert!(
            (vals_re[4] - (-0.0018843965411520854)).abs() < 1e-12
                && (vals_im[4] - 0.02093272198692182).abs() < 1e-12
        );

        let c64_re = f32_arr(&[0.5, 0.0]);
        let c64_im = f32_arr(&[1.0, 0.0]);
        let c64 = lax::complex(&c64_re, &c64_im).unwrap();
        let out64 = gamma(&c64).unwrap();
        assert_eq!(Array::from_core(out64.clone()).unwrap().dtype(), DType::Complex64);
        let vals64_re = Array::from_core(lax::real(&out64).unwrap()).unwrap().as_f32_vec().unwrap();
        let vals64_im = Array::from_core(lax::imag(&out64).unwrap()).unwrap().as_f32_vec().unwrap();
        assert!(
            (vals64_re[0] - 0.3006947).abs() < 1e-6 && (vals64_im[0] - (-0.42496786)).abs() < 1e-6
        );
        assert!(vals64_re[1].is_nan() && vals64_im[1].is_nan());

        let i64_in = i64_arr(&[0, 5]);
        let i64_out = gamma(&i64_in).unwrap();
        let i64_vals = Array::from_core(i64_out).unwrap().as_f64_vec().unwrap();
        assert!(i64_vals[0].is_infinite() && i64_vals[0].is_sign_positive());
        assert!((i64_vals[1] - 24.0).abs() < 1e-12);
    }
}

/// Public definitions in the pinned upstream internal special module.
pub const SRC_SPECIAL_PUBLIC_EXPORTS: &[&str] = &[
    "gammaln",
    "gammasgn",
    "loggamma",
    "gamma",
    "betaln",
    "factorial",
    "comb",
    "beta",
    "betainc",
    "digamma",
    "gammainc",
    "gammaincc",
    "gammaincinv",
    "gammainccinv",
    "erf",
    "erfc",
    "erfinv",
    "erfcinv",
    "erfcx",
    "dawsn",
    "logit",
    "expit",
    "xlogy",
    "xlog1py",
    "entr",
    "boxcox",
    "boxcox1p",
    "multigammaln",
    "kl_div",
    "rel_entr",
    "wofz",
    "zeta",
    "polygamma",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "log_ndtr",
    "i0e",
    "i0",
    "i1e",
    "i1",
    "bessel_jn",
    "lpmn",
    "lpmn_values",
    "sph_harm_y",
    "expi",
    "expi_jvp",
    "sici",
    "sici_jvp",
    "expn",
    "exp1",
    "spence",
    "bernoulli",
    "poch",
    "hyp1f1",
    "hyp2f1",
    "owens_t",
    "softmax",
    "log_softmax",
];

pub fn has_src_special_export(name: &str) -> bool {
    SRC_SPECIAL_PUBLIC_EXPORTS.contains(&name)
}
