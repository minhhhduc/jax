//! Port of `jax/_src/scipy/betaln.py`.
//!
//! The upstream implementation is a high-precision real contract.  Numerical
//! evaluation is delegated to `so-special`; this facade owns promotion,
//! broadcasting, and the real-valued error boundary.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::HostArrayError;
use crate::_src::lax::eval::value_as_host_array;

fn host_error(error: HostArrayError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

pub(crate) fn scalar_betaln(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || (a.is_infinite() && b.is_infinite()) {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 {
        return f64::INFINITY;
    }
    if a.is_infinite() || b.is_infinite() {
        return if a.is_sign_negative() || b.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    so_special::lgamma(a) + so_special::lgamma(b) - so_special::lgamma(a + b)
}

/// Source `_betaln` for real host arrays.
pub fn betaln(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let lhs = value_as_host_array(a)?;
    let rhs = value_as_host_array(b)?;
    if matches!(lhs.dtype(), DType::Complex32 | DType::Complex64 | DType::Complex128)
        || matches!(rhs.dtype(), DType::Complex32 | DType::Complex64 | DType::Complex128)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "betaln does not support complex-valued inputs.",
        )));
    }
    let dtype = if lhs.dtype() == DType::Float64 || rhs.dtype() == DType::Float64 {
        DType::Float64
    } else {
        DType::Float32
    };
    let lhs = lhs.cast(dtype).map_err(host_error)?;
    let rhs = rhs.cast(dtype).map_err(host_error)?;
    let result = lhs.zip_float(&rhs, scalar_betaln).map_err(host_error)?;
    Ok(Arc::new(result) as CoreIrValue)
}
