//! Port of `jax/_src/lax/fft.py` (`fft_p` primitive; executes via StableHLO/PJRT).

use crate::_src::core::value_error;
use crate::_src::util::python_tuple;
use std::sync::{Arc, LazyLock};

use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, ShapedArray,
    SourceError, SourceErrorClass,
};
use super::super::dtypes::DType;

/// Describes which FFT operation to perform.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum FftType {
    FFT = 0,
    IFFT = 1,
    RFFT = 2,
    IRFFT = 3,
}

/// Source `fft_p`: primitive for FFT operations (`FFT`, `IFFT`, `RFFT`, `IRFFT`).
pub fn fft_p() -> &'static PrimitiveRef {
    static FFT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("fft");
        super::lax::register_param_abstract_eval(&primitive, |avals, params| {
            if avals.len() != 1 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "fft expects exactly 1 operand",
                ));
            }
            let aval = avals[0];
            let fft_type = params
                .read()
                .ok()
                .and_then(|g| {
                    g.get("fft_type")
                        .and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<String>().cloned())
                })
                .ok_or_else(|| {
                    SourceError::new(SourceErrorClass::ValueError, "fft requires fft_type")
                })?;
            let fft_type = FftType::parse(&fft_type).map_err(|e| match e {
                CoreIrError::Source(s) => s,
                other => SourceError::new(SourceErrorClass::ValueError, other.to_string()),
            })?;
            let fft_lengths: Vec<usize> = params
                .read()
                .ok()
                .and_then(|g| {
                    g.get("fft_length")
                        .and_then(|v| (&**v as &dyn std::any::Any).downcast_ref::<Vec<i64>>().cloned())
                })
                .unwrap_or_default()
                .into_iter()
                .map(|v| v as usize)
                .collect();
            let comparison = aval.comparison().ok_or_else(|| {
                SourceError::new(SourceErrorClass::TypeError, "fft requires a shaped array")
            })?;
            let mut out_shape: Vec<num_bigint::BigInt> = comparison.shape.clone();
            if let Some(&last_len) = fft_lengths.last() {
                let last = out_shape.len().saturating_sub(1);
                if last < out_shape.len() {
                    out_shape[last] = num_bigint::BigInt::from(match fft_type {
                        FftType::RFFT => last_len / 2 + 1,
                        FftType::IRFFT => last_len,
                        FftType::FFT | FftType::IFFT => {
                            out_shape[last].to_string().parse::<usize>().unwrap_or(0)
                        }
                    });
                }
            }
            let out_dtype = match fft_type {
                FftType::IRFFT => real_dtype(comparison.dtype),
                FftType::RFFT | FftType::FFT | FftType::IFFT => complex_dtype(comparison.dtype),
            };
            Ok(AbstractValueRef::new(ShapedArray::new(
                out_shape, out_dtype, false,
            )))
        });
        PrimitiveRef::new(primitive)
    });
    &FFT_P
}

impl FftType {
    /// Parse the source's accepted string spellings.
    pub fn parse(value: &str) -> Result<Self, CoreIrError> {
        match value {
            "fft" | "FFT" => Ok(Self::FFT),
            "ifft" | "IFFT" => Ok(Self::IFFT),
            "rfft" | "RFFT" => Ok(Self::RFFT),
            "irfft" | "IRFFT" => Ok(Self::IRFFT),
            _ => Err(value_error(format!("Unknown FFT type '{value}'"))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::FFT => "FFT",
            Self::IFFT => "IFFT",
            Self::RFFT => "RFFT",
            Self::IRFFT => "IRFFT",
        }
    }
}


/// `jnp.fft.*` promotes its operand with `to_inexact_dtype` first, so int64/uint64 become
/// float64 (and therefore complex128) instead of being narrowed to float32.
fn complex_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex128 => DType::Complex128,
        DType::Complex64 => DType::Complex64,
        other => match crate::_src::dtypes::to_inexact_dtype(other) {
            DType::Float64 => DType::Complex128,
            _ => DType::Complex64,
        },
    }
}

fn real_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex128 => DType::Float64,
        DType::Complex64 => DType::Float32,
        other => crate::_src::dtypes::to_inexact_dtype(other),
    }
}

fn validate_shape(
    input_shape: &[usize],
    fft_type: FftType,
    fft_lengths: &[usize],
) -> Result<(), CoreIrError> {
    if fft_lengths.iter().any(|length| *length == 0) {
        return Err(value_error(format!(
            "FFT lengths must be positive, got {fft_lengths:?}"
        )));
    }
    if fft_lengths.len() > input_shape.len() {
        return Err(value_error(format!(
            "FFT input shape {} must have at least as many input dimensions as fft_lengths {}.",
            python_tuple(input_shape), python_tuple(fft_lengths)
        )));
    }
    let start = input_shape.len() - fft_lengths.len();
    match fft_type {
        FftType::RFFT | FftType::FFT | FftType::IFFT => {
            if input_shape[start..] != fft_lengths[..] {
                return Err(value_error(format!(
                    "{} input shape {} minor dimensions must be equal to fft_lengths {}",
                    if fft_type == FftType::RFFT { "RFFT" } else { "FFT" },
                    python_tuple(input_shape), python_tuple(fft_lengths)
                )));
            }
        }
        FftType::IRFFT => {
            if input_shape[start..input_shape.len() - 1] != fft_lengths[..fft_lengths.len() - 1] {
                return Err(value_error(format!(
                    "IRFFT input shape {} minor dimensions must be equal to all except the last fft_length, got fft_lengths={}",
                    python_tuple(input_shape), python_tuple(fft_lengths)
                )));
            }
        }
    }
    Ok(())
}

/// Source `lax.fft`: bind `fft_p` (lowers to `stablehlo.fft` on PJRT/XLA devices).
pub fn fft(
    x: &CoreIrValue,
    fft_type: FftType,
    fft_lengths: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let input_dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let target_dtype = if fft_type == FftType::RFFT {
        if matches!(input_dtype, DType::Complex64 | DType::Complex128) {
            return Err(value_error("only real valued inputs supported for rfft"));
        }
        crate::_src::dtypes::to_inexact_dtype(input_dtype)
    } else {
        crate::_src::dtypes::to_complex_dtype(input_dtype)
    };
    let x = if input_dtype == target_dtype {
        Arc::clone(x)
    } else {
        crate::_src::numpy::lax_numpy::astype(x, target_dtype)?
    };
    if fft_lengths.is_empty() {
        return Ok(x);
    }
    validate_shape(&crate::_src::numpy::lax_numpy::shape(&x)?, fft_type, fft_lengths)?;
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(indexmap::IndexMap::new()));
    {
        let mut guard = params.write().expect("fft params lock poisoned");
        guard.insert(
            "fft_type".to_owned(),
            Arc::new(fft_type.as_str().to_owned()) as CoreIrValue,
        );
        guard.insert(
            "fft_length".to_owned(),
            Arc::new(fft_lengths.iter().map(|&n| n as i64).collect::<Vec<i64>>()) as CoreIrValue,
        );
    }
    crate::_src::numpy::lax_numpy::apply(fft_p(), std::slice::from_ref(&x), params)
}

/// String convenience form matching the Python API's accepted `fft_type`.
pub fn fft_from_str(
    x: &CoreIrValue,
    fft_type: &str,
    fft_lengths: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    fft(x, FftType::parse(fft_type)?, fft_lengths)
}
