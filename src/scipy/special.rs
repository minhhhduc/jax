//! Special functions from `jax/_src/scipy/special.py`.
//!
//! The numerical kernels are the translated `lax_reference` implementations
//! (backed by `so-special`); these functions apply them to host-array values.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::host_array::{HostArray, HostArrayError};
use crate::_src::lax::eval::value_as_host_array;
use crate::_src::lax_reference as reference;

fn host_error(error: HostArrayError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

fn wrap(array: HostArray) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

fn unary(
    x: &CoreIrValue,
    apply: fn(&HostArray) -> Result<HostArray, HostArrayError>,
) -> Result<CoreIrValue, CoreIrError> {
    Ok(wrap(apply(&value_as_host_array(x)?).map_err(host_error)?))
}

fn binary(
    a: &CoreIrValue,
    b: &CoreIrValue,
    apply: fn(&HostArray, &HostArray) -> Result<HostArray, HostArrayError>,
) -> Result<CoreIrValue, CoreIrError> {
    Ok(wrap(
        apply(&value_as_host_array(a)?, &value_as_host_array(b)?).map_err(host_error)?,
    ))
}

use crate::numpy::NumpyOperand;

/// `jax.scipy.special.gammaln`.
fn gammaln_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(x, reference::lgamma)
}
pub fn gammaln<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| gammaln_core(&v)))
}

/// `jax.scipy.special.digamma`.
pub fn digamma<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::digamma)))
}

/// `jax.scipy.special.expit`.
pub fn expit<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::expit)))
}

/// `jax.scipy.special.logit`.
pub fn logit<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::logit)))
}

/// `jax.scipy.special.ndtr`.
pub fn ndtr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::ndtr)))
}

/// `jax.scipy.special.log_ndtr`.
pub fn log_ndtr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::log_ndtr)))
}

/// `jax.scipy.special.ndtri`.
pub fn ndtri<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::ndtri)))
}

/// `jax.scipy.special.erf`.
pub fn erf<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::erf)))
}

/// `jax.scipy.special.erfc`.
pub fn erfc<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::erfc)))
}

/// `jax.scipy.special.erfinv`.
pub fn erfinv<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::erf_inv)))
}

/// `jax.scipy.special.betainc`.
pub fn betainc<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    x: &X,
) -> A::Output {
    A::finish((|| {
        let av = a.core_value()?;
        let bv = b.core_value()?;
        let xv = x.core_value()?;
        Ok(wrap(
            reference::betainc(
                &value_as_host_array(&av)?,
                &value_as_host_array(&bv)?,
                &value_as_host_array(&xv)?,
            )
            .map_err(host_error)?,
        ))
    })())
}

/// `jax.scipy.special.gammainc`.
pub fn gammainc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| binary(&a.core_value()?, &x.core_value()?, reference::igamma))())
}

/// `jax.scipy.special.gammaincc`.
pub fn gammaincc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| binary(&a.core_value()?, &x.core_value()?, reference::igammac))())
}

/// `jax.scipy.special.gamma` for real operands.
fn gamma_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::scipy::gamma::gamma_real(x)
}
pub fn gamma<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| gamma_core(&v)))
}

/// `jax.scipy.special.betaln`.
pub fn betaln<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish((|| crate::_src::scipy::betaln::betaln(&a.core_value()?, &b.core_value()?))())
}

fn is_complex_dtype(dtype: crate::_src::dtypes::DType) -> bool {
    matches!(
        dtype,
        crate::_src::dtypes::DType::Complex32
            | crate::_src::dtypes::DType::Complex64
            | crate::_src::dtypes::DType::Complex128
    )
}

fn gammasgn_f64(value: f64) -> f64 {
    if value.is_nan() || (value.is_infinite() && value.is_sign_negative()) {
        return f64::NAN;
    }
    if value == 0.0 {
        return if value.is_sign_negative() { -1.0 } else { 1.0 };
    }
    if value < 0.0 && value.fract() == 0.0 {
        return f64::NAN;
    }
    if value < 0.0 && value.floor().rem_euclid(2.0) == 1.0 {
        -1.0
    } else {
        1.0
    }
}

/// `jax.scipy.special.beta` for real operands (`gammasgn(a)*gammasgn(b)*gammasgn(a+b)*exp(betaln(a, b))`).
fn beta_core(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let lhs = value_as_host_array(a)?;
    let rhs = value_as_host_array(b)?;
    if is_complex_dtype(lhs.dtype()) || is_complex_dtype(rhs.dtype()) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "beta does not support complex-valued inputs.",
        )));
    }
    let dtype = if lhs.dtype() == crate::_src::dtypes::DType::Float64
        || rhs.dtype() == crate::_src::dtypes::DType::Float64
    {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    };
    let lhs = lhs.cast(dtype).map_err(host_error)?;
    let rhs = rhs.cast(dtype).map_err(host_error)?;
    let result = lhs
        .zip_float(&rhs, |av, bv| {
            let sign = gammasgn_f64(av) * gammasgn_f64(bv) * gammasgn_f64(av + bv);
            sign * crate::_src::scipy::betaln::scalar_betaln(av, bv).exp()
        })
        .map_err(host_error)?;
    Ok(wrap(result))
}
pub fn beta<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish((|| beta_core(&a.core_value()?, &b.core_value()?))())
}

/// `jax.scipy.special.bessel_i0e`.
pub fn bessel_i0e<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::bessel_i0e)))
}

/// `jax.scipy.special.bessel_i1e`.
pub fn bessel_i1e<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| unary(&v, reference::bessel_i1e)))
}

// ---------------------------------------------------------------------------
// xlogy / xlog1py / factorial / comb / entr
// ---------------------------------------------------------------------------

use crate::_src::host_array::HostScalar as Scalar;
use crate::numpy::lax_numpy as jnp;

fn f32_scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(Arc::new(HostArray::scalar(Scalar::F32(value)).map_err(host_error)?) as CoreIrValue)
}

fn const_like(x: &CoreIrValue, value: f32) -> Result<CoreIrValue, CoreIrError> {
    let dtype = value_as_host_array(x)?.dtype();
    jnp::astype(&f32_scalar(value)?, dtype)
}

fn nan_like(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    const_like(x, f32::NAN)
}

fn xlog_same_shape(
    x: &CoreIrValue,
    y: &CoreIrValue,
    f: fn(f64, f64) -> f64,
) -> Option<Result<CoreIrValue, CoreIrError>> {
    let hx = value_as_host_array(x).ok()?;
    let hy = value_as_host_array(y).ok()?;
    if hx.shape() != hy.shape() {
        return None;
    }
    let storage = match (hx.storage(), hy.storage()) {
        (
            crate::_src::host_array::HostStorage::F64(xs),
            crate::_src::host_array::HostStorage::F64(ys),
        ) => crate::_src::host_array::HostStorage::F64(
            xs.iter().zip(ys.iter()).map(|(&a, &b)| f(a, b)).collect(),
        ),
        (
            crate::_src::host_array::HostStorage::F32(xs),
            crate::_src::host_array::HostStorage::F32(ys),
        ) => crate::_src::host_array::HostStorage::F32(
            xs.iter()
                .zip(ys.iter())
                .map(|(&a, &b)| f(f64::from(a), f64::from(b)) as f32)
                .collect(),
        ),
        _ => return None,
    };
    Some(Ok(wrap(
        HostArray::from_storage(hx.shape().to_vec(), storage).ok()?,
    )))
}

/// `jax.scipy.special.xlogy`: `x * log(y)` with `xlogy(0, y) = 0`, except that
/// a NaN `y` still propagates.
fn xlogy_core(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if let Some(res) = xlog_same_shape(x, y, xlogy_f64) {
        return res;
    }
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
    if let Some(res) = xlog_same_shape(x, y, xlog1py_f64) {
        return res;
    }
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
    let host = value_as_host_array(x)?;
    if is_complex_dtype(host.dtype()) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "entr does not support complex-valued inputs.",
        )));
    }
    let entr_f64 = |v: f64| {
        if v.is_nan() {
            f64::NAN
        } else if v < 0.0 {
            f64::NEG_INFINITY
        } else if v == 0.0 {
            0.0
        } else {
            -v * v.ln()
        }
    };
    let storage = match host.storage() {
        crate::_src::host_array::HostStorage::F64(values) => {
            crate::_src::host_array::HostStorage::F64(values.iter().map(|&v| entr_f64(v)).collect())
        }
        crate::_src::host_array::HostStorage::F32(values) => {
            crate::_src::host_array::HostStorage::F32(
                values.iter().map(|&v| entr_f64(f64::from(v)) as f32).collect(),
            )
        }
        other => {
            let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x])?;
            let ph = value_as_host_array(&promoted[0])?;
            let _ = other;
            match ph.storage() {
                crate::_src::host_array::HostStorage::F64(values) => {
                    crate::_src::host_array::HostStorage::F64(
                        values.iter().map(|&v| entr_f64(v)).collect(),
                    )
                }
                crate::_src::host_array::HostStorage::F32(values) => {
                    crate::_src::host_array::HostStorage::F32(
                        values.iter().map(|&v| entr_f64(f64::from(v)) as f32).collect(),
                    )
                }
                _ => {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::ValueError,
                        "entr expected inexact host array",
                    )));
                }
            }
        }
    };
    Ok(wrap(
        HostArray::from_storage(host.shape().to_vec(), storage).map_err(host_error)?,
    ))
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

    #[test]
    fn entr_and_xlogy_f64_propagate_nan() {
        let x = Arc::new(HostArray::from_vec_f64(vec![f64::NAN, 0.0])) as CoreIrValue;
        let out = entr(&x).unwrap();
        // With default x64 disabled, JAX 0.12.1 canonicalizes float64 input to float32.
        let crate::_src::host_array::HostStorage::F32(vals) =
            value_as_host_array(&out).unwrap().storage().clone()
        else {
            panic!("expected f32");
        };
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 0.0);
        assert!(xlogy_f64(0.0, f64::NAN).is_nan());
        assert_eq!(xlogy_f64(0.0, 2.0), 0.0);
    }
}
