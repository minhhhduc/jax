//! Port of `jax/_src/scipy/gamma.py`.
//!
//! The upstream module owns the real-valued gamma contract.  The numerical
//! approximation stays in `so-special`; this layer performs JAX's inexact
//! promotion and restores the sign/reflection behavior that `lgamma` alone
//! cannot provide.

use std::sync::Arc;

use num_complex::{Complex32, Complex64};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayValueError, NdArrayStorage};
use crate::_src::lax::eval::value_as_ndarray_host;

pub use crate::scipy::special::{beta, betainc, betaln, gammainc, gammaincc, gammaln};

const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.9999999999998099,
    676.5203681218851,
    -1259.1392167224028,
    771.3234287776531,
    -176.6150291621406,
    12.507343278686905,
    -0.13857109526572012,
    9.984369578019572e-6,
    1.5056327351493116e-7,
];

fn host_error(error: NdArrayValueError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

fn real_gamma(value: f64) -> f64 {
    if value.is_nan() || (value.is_infinite() && value.is_sign_negative()) {
        return f64::NAN;
    }
    if value.is_infinite() {
        return f64::INFINITY;
    }
    if value == 0.0 {
        return 1.0 / value;
    }
    if value < 0.0 && value.fract() == 0.0 {
        return f64::NAN;
    }

    let magnitude = so_special::lgamma(value).exp();
    if value < 0.0 && value.floor().rem_euclid(2.0) == 1.0 {
        -magnitude
    } else {
        magnitude
    }
}

fn complex_loggamma_c128(z: Complex64) -> Complex64 {
    let needs_reflection = z.re < 0.5;
    let z_lanczos = if needs_reflection {
        Complex64::new(1.0, 0.0) - z
    } else {
        z
    };
    let zz = z_lanczos - Complex64::new(1.0, 0.0);
    let mut ag = Complex64::new(LANCZOS_COEFFS[0], 0.0);
    for (idx, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        ag += Complex64::new(coeff, 0.0) / (zz + Complex64::new(idx as f64, 0.0));
    }
    let t = zz + Complex64::new(LANCZOS_G + 0.5, 0.0);
    let half_log2pi = Complex64::new(0.5 * (2.0 * std::f64::consts::PI).ln(), 0.0);
    let log_gamma_lanczos =
        half_log2pi + (zz + Complex64::new(0.5, 0.0)) * t.ln() - t + ag.ln();
    if needs_reflection {
        let pi = Complex64::new(std::f64::consts::PI, 0.0);
        pi.ln() - (pi * z).sin().ln() - log_gamma_lanczos
    } else {
        log_gamma_lanczos
    }
}

fn complex_gamma_c128(z: Complex64) -> Complex64 {
    let is_nan = z.re.is_nan() || z.im.is_nan();
    let is_pole = z.im == 0.0 && z.re == z.re.floor() && z.re <= 0.0;
    if is_nan || is_pole {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    complex_loggamma_c128(z).exp()
}

/// Source `gamma_real`: real gamma with integer promotion and signed poles.
pub fn gamma_real(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let input = value_as_ndarray_host(x)?;
    if matches!(
        input.dtype(),
        DType::Complex32 | DType::Complex64 | DType::Complex128
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "gamma_real does not support complex-valued inputs.",
        )));
    }
    let dtype = match input.dtype() {
        DType::Float64 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let result = input
        .cast(dtype)
        .map_err(host_error)?
        .map_float(real_gamma)
        .map_err(host_error)?;
    Ok(Arc::new(result) as CoreIrValue)
}

/// Compatibility entry point matching `jax.scipy.special.gamma` (real and complex).
pub fn gamma(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let input = value_as_ndarray_host(x)?;
    match input.storage() {
        NdArrayStorage::C64(values) => {
            let out: Vec<Complex32> = values
                .iter()
                .map(|&z| {
                    let res = complex_gamma_c128(Complex64::new(f64::from(z.re), f64::from(z.im)));
                    Complex32::new(res.re as f32, res.im as f32)
                })
                .collect();
            let arr = NdArrayValue::from_storage(input.shape().to_vec(), NdArrayStorage::C64(out))
                .map_err(host_error)?;
            Ok(Arc::new(arr) as CoreIrValue)
        }
        NdArrayStorage::C128(values) => {
            let out: Vec<Complex64> = values.iter().map(|&z| complex_gamma_c128(z)).collect();
            let arr = NdArrayValue::from_storage(input.shape().to_vec(), NdArrayStorage::C128(out))
                .map_err(host_error)?;
            Ok(Arc::new(arr) as CoreIrValue)
        }
        _ => gamma_real(x),
    }
}
