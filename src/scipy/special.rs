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

fn to_inexact_host(host: HostArray) -> Result<HostArray, HostArrayError> {
    use crate::_src::dtypes::DType;
    use crate::_src::host_array::HostStorage;
    let target = match host.dtype() {
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => return Ok(host),
        DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let shape = host.shape().to_vec();
    let storage = match target {
        DType::Float64 => {
            let v: Vec<f64> = crate::_src::host_array::storage_to_nums(host.storage())
                .into_iter()
                .map(crate::_src::host_array::num_to_f64)
                .collect();
            HostStorage::F64(v)
        }
        _ => {
            let v: Vec<f32> = crate::_src::host_array::storage_to_nums(host.storage())
                .into_iter()
                .map(|n| crate::_src::host_array::num_to_f64(n) as f32)
                .collect();
            HostStorage::F32(v)
        }
    };
    HostArray::from_storage(shape, storage)
}

fn unary(
    x: &CoreIrValue,
    apply: fn(&HostArray) -> Result<HostArray, HostArrayError>,
) -> Result<CoreIrValue, CoreIrError> {
    let hx = to_inexact_host(value_as_host_array(x)?).map_err(host_error)?;
    Ok(wrap(apply(&hx).map_err(host_error)?))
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

fn promote_real_inexact_dtype(dtypes: &[crate::_src::dtypes::DType]) -> crate::_src::dtypes::DType {
    if dtypes
        .iter()
        .any(|d| *d == crate::_src::dtypes::DType::Float64)
    {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    }
}

/// `jax.scipy.special.betainc`.
pub fn betainc<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    x: &X,
) -> A::Output {
    A::finish((|| {
        let ha = to_inexact_host(value_as_host_array(&a.core_value()?)?).map_err(host_error)?;
        let hb = to_inexact_host(value_as_host_array(&b.core_value()?)?).map_err(host_error)?;
        let hx = to_inexact_host(value_as_host_array(&x.core_value()?)?).map_err(host_error)?;
        if is_complex_dtype(ha.dtype())
            || is_complex_dtype(hb.dtype())
            || is_complex_dtype(hx.dtype())
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "betainc does not support complex-valued inputs.",
            )));
        }
        let dtype = promote_real_inexact_dtype(&[ha.dtype(), hb.dtype(), hx.dtype()]);
        let ha = ha.cast(dtype).map_err(host_error)?;
        let hb = hb.cast(dtype).map_err(host_error)?;
        let hx = hx.cast(dtype).map_err(host_error)?;
        Ok(wrap(reference::betainc(&ha, &hb, &hx).map_err(host_error)?))
    })())
}

/// `jax.scipy.special.gammainc`.
pub fn gammainc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| {
        let ha = to_inexact_host(value_as_host_array(&a.core_value()?)?).map_err(host_error)?;
        let hx = to_inexact_host(value_as_host_array(&x.core_value()?)?).map_err(host_error)?;
        let dtype = promote_real_inexact_dtype(&[ha.dtype(), hx.dtype()]);
        let ha = ha.cast(dtype).map_err(host_error)?;
        let hx = hx.cast(dtype).map_err(host_error)?;
        Ok(wrap(reference::igamma(&ha, &hx).map_err(host_error)?))
    })())
}

/// `jax.scipy.special.gammaincc`.
pub fn gammaincc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| {
        let ha = to_inexact_host(value_as_host_array(&a.core_value()?)?).map_err(host_error)?;
        let hx = to_inexact_host(value_as_host_array(&x.core_value()?)?).map_err(host_error)?;
        let dtype = promote_real_inexact_dtype(&[ha.dtype(), hx.dtype()]);
        let ha = ha.cast(dtype).map_err(host_error)?;
        let hx = hx.cast(dtype).map_err(host_error)?;
        Ok(wrap(reference::igammac(&ha, &hx).map_err(host_error)?))
    })())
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

/// Broadcast a scalar constant to `x`'s shape: `lax.select` (used by `where_`) requires
/// equal operand shapes, so a bare 0-D scalar is not enough.
fn const_like(x: &CoreIrValue, value: f32) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let scalar = jnp::astype(&f32_scalar(value)?, dtype)?;
    let shape = crate::_src::lax::eval::host_shape(x)?;
    crate::_src::numpy::lax_numpy::broadcast_to(&scalar, &shape)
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
fn xlogy_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    xlogy_core(&args[0], &args[1]).map(|value| vec![value])
}

/// `scipy.special.xlogy`: traced as one program so StableHLO/XLA fuses the whole chain.
pub fn xlogy<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(x: &A, y: &B) -> A::Output {
    A::finish((|| {
        let values = [x.core_value()?, y.core_value()?];
        crate::_src::api::fused_values("xlogy", xlogy_body, &values)
            .map(|mut out| out.remove(0))
    })())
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
fn xlog1py_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    xlog1py_core(&args[0], &args[1]).map(|value| vec![value])
}

/// `scipy.special.xlog1py`: traced as one program so StableHLO/XLA fuses the whole chain.
pub fn xlog1py<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(x: &A, y: &B) -> A::Output {
    A::finish((|| {
        let values = [x.core_value()?, y.core_value()?];
        crate::_src::api::fused_values("xlog1py", xlog1py_body, &values)
            .map(|mut out| out.remove(0))
    })())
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
fn entr_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    entr_core(&args[0]).map(|value| vec![value])
}

/// `scipy.special.entr`: traced as one program so StableHLO/XLA fuses the whole chain.
pub fn entr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| {
        crate::_src::api::fused_values("entr", entr_body, std::slice::from_ref(&v))
            .map(|mut values| values.remove(0))
    }))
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

    #[test]
    fn betainc_gammainc_gammaincc_domain_boundaries_match_jax() {
        let a = Arc::new(HostArray::from_vec_f64(vec![0.0, 0.0, 1.0, 1.0, 0.0, -1.0])) as CoreIrValue;
        let b = Arc::new(HostArray::from_vec_f64(vec![0.0, 1.0, 0.0, 0.0, 1.0, 1.0])) as CoreIrValue;
        let x = Arc::new(HostArray::from_vec_f64(vec![0.0, 0.0, 0.0, 1.0, 0.5, 0.5])) as CoreIrValue;
        let out = betainc(&a, &b, &x).unwrap();
        let crate::_src::host_array::HostStorage::F64(vals) =
            value_as_host_array(&out).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 0.0);
        assert_eq!(vals[2], 0.0);
        assert_eq!(vals[3], 1.0);
        assert_eq!(vals[4], 1.0);
        assert!(vals[5].is_nan());

        let ga = Arc::new(HostArray::from_vec_f64(vec![0.0, 0.0, 0.0, 1.0, f64::INFINITY, -1.0]))
            as CoreIrValue;
        let gx = Arc::new(HostArray::from_vec_f64(vec![0.0, 0.5, 1.0, 0.0, 1.0, 1.0]))
            as CoreIrValue;
        let inc = gammainc(&ga, &gx).unwrap();
        let incc = gammaincc(&ga, &gx).unwrap();
        let crate::_src::host_array::HostStorage::F64(inc_v) =
            value_as_host_array(&inc).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        let crate::_src::host_array::HostStorage::F64(incc_v) =
            value_as_host_array(&incc).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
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
        use num_complex::{Complex32, Complex64};

        let c128 = Arc::new(HostArray::from_vec_c128(vec![
            Complex64::new(0.0, 0.0),
            Complex64::new(-2.0, 0.0),
            Complex64::new(0.25, 0.0),
            Complex64::new(0.5, 1.0),
            Complex64::new(-1.5, 2.0),
        ])) as CoreIrValue;
        let out = gamma(&c128).unwrap();
        let crate::_src::host_array::HostStorage::C128(vals) =
            value_as_host_array(&out).unwrap().storage().clone()
        else {
            panic!("expected c128");
        };
        assert!(vals[0].re.is_nan() && vals[0].im.is_nan());
        assert!(vals[1].re.is_nan() && vals[1].im.is_nan());
        assert!((vals[2].re - 3.6256099082219064).abs() < 1e-12 && vals[2].im.abs() < 1e-12);
        assert!(
            (vals[3].re - 0.30069461726065616).abs() < 1e-12
                && (vals[3].im - (-0.42496787943312353)).abs() < 1e-12
        );
        assert!(
            (vals[4].re - (-0.0018843965411520854)).abs() < 1e-12
                && (vals[4].im - 0.02093272198692182).abs() < 1e-12
        );

        let c64 = Arc::new(HostArray::from_vec_c64(vec![
            Complex32::new(0.5, 1.0),
            Complex32::new(0.0, 0.0),
        ])) as CoreIrValue;
        let out64 = gamma(&c64).unwrap();
        let crate::_src::host_array::HostStorage::C64(vals64) =
            value_as_host_array(&out64).unwrap().storage().clone()
        else {
            panic!("expected c64");
        };
        assert!(
            (vals64[0].re - 0.3006947).abs() < 1e-6 && (vals64[0].im - (-0.42496786)).abs() < 1e-6
        );
        assert!(vals64[1].re.is_nan() && vals64[1].im.is_nan());

        let i64_in = Arc::new(HostArray::from_storage(
            vec![2],
            crate::_src::host_array::HostStorage::I64(vec![0, 5]),
        ).unwrap()) as CoreIrValue;
        let i64_out = gamma(&i64_in).unwrap();
        let crate::_src::host_array::HostStorage::F64(i64_vals) =
            value_as_host_array(&i64_out).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        assert!(i64_vals[0].is_infinite() && i64_vals[0].is_sign_positive());
        assert!((i64_vals[1] - 24.0).abs() < 1e-12);
    }
}
