//! Port of `jax/_src/lax/fft.py` over the existing `rustfft` provider.

use crate::_src::core::value_error;
use std::sync::{Arc, LazyLock};

use num_complex::{Complex32, Complex64};
use rustfft::FftPlanner;

use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, ShapedArray,
    SourceError, SourceErrorClass,
};
use super::super::dtypes::DType;
use super::super::ndarray_host::{NdArrayValue, NdArrayValueError, NdArrayStorage};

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


fn host_error(error: NdArrayValueError) -> CoreIrError {
    value_error(error.to_string())
}

fn host(value: &CoreIrValue) -> Result<&NdArrayValue, CoreIrError> {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<NdArrayValue>()
        .ok_or_else(|| value_error("expected a host array"))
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

fn complex_values(array: &NdArrayValue) -> Result<Vec<Complex64>, CoreIrError> {
    Ok(match array.storage() {
        NdArrayStorage::C64(values) => values
            .iter()
            .map(|value| Complex64::new(f64::from(value.re), f64::from(value.im)))
            .collect(),
        NdArrayStorage::C128(values) => values.clone(),
        other => {
            return Err(value_error(format!(
                "expected complex FFT input, got {}",
                other.dtype()
            )));
        }
    })
}

fn real_values(array: &NdArrayValue) -> Result<Vec<Complex64>, CoreIrError> {
    Ok(match array.storage() {
        NdArrayStorage::F32(values) => values
            .iter()
            .map(|value| Complex64::new(f64::from(*value), 0.0))
            .collect(),
        NdArrayStorage::F64(values) => values
            .iter()
            .map(|value| Complex64::new(*value, 0.0))
            .collect(),
        other => {
            return Err(value_error(format!(
                "expected real FFT input, got {}",
                other.dtype()
            )));
        }
    })
}

fn output_complex(
    values: Vec<Complex64>,
    shape: &[usize],
    dtype: DType,
) -> Result<NdArrayValue, CoreIrError> {
    let storage = if dtype == DType::Complex128 {
        NdArrayStorage::C128(values)
    } else {
        NdArrayStorage::C64(
            values
                .into_iter()
                .map(|value| Complex32::new(value.re as f32, value.im as f32))
                .collect(),
        )
    };
    NdArrayValue::from_storage(shape.to_vec(), storage).map_err(host_error)
}

fn output_real(
    values: Vec<Complex64>,
    shape: &[usize],
    dtype: DType,
) -> Result<NdArrayValue, CoreIrError> {
    let storage = if dtype == DType::Float64 {
        NdArrayStorage::F64(values.into_iter().map(|value| value.re).collect())
    } else {
        NdArrayStorage::F32(values.into_iter().map(|value| value.re as f32).collect())
    };
    NdArrayValue::from_storage(shape.to_vec(), storage).map_err(host_error)
}

fn axis_transform_f32(values: &mut [Complex32], shape: &[usize], axis: usize, inverse: bool) {
    let axis_len = shape[axis];
    if axis_len == 0 {
        return;
    }
    let inner: usize = shape[axis + 1..].iter().product();
    let stride = inner.max(1);
    let outer = values.len() / (axis_len * stride);
    thread_local! {
        static PLANNER32: std::cell::RefCell<FftPlanner<f32>> =
            std::cell::RefCell::new(FftPlanner::<f32>::new());
    }
    let transform = PLANNER32.with(|planner| {
        let mut planner = planner.borrow_mut();
        if inverse {
            planner.plan_fft_inverse(axis_len)
        } else {
            planner.plan_fft_forward(axis_len)
        }
    });
    if stride == 1 {
        for block in 0..outer {
            let slice = &mut values[block * axis_len..(block + 1) * axis_len];
            transform.process(slice);
            if inverse {
                let scale = 1.0_f32 / axis_len as f32;
                for value in slice {
                    *value *= scale;
                }
            }
        }
        return;
    }
    let mut line = vec![Complex32::new(0.0, 0.0); axis_len];
    for block in 0..outer {
        for lane in 0..stride {
            for index in 0..axis_len {
                line[index] = values[block * axis_len * stride + index * stride + lane];
            }
            transform.process(&mut line);
            if inverse {
                let scale = 1.0_f32 / axis_len as f32;
                for value in &mut line {
                    *value *= scale;
                }
            }
            for index in 0..axis_len {
                values[block * axis_len * stride + index * stride + lane] = line[index];
            }
        }
    }
}

fn axis_transform(values: &mut [Complex64], shape: &[usize], axis: usize, inverse: bool) {
    let axis_len = shape[axis];
    if axis_len == 0 {
        return;
    }
    let inner: usize = shape[axis + 1..].iter().product();
    let stride = inner.max(1);
    let outer = values.len() / (axis_len * stride);
    thread_local! {
        static PLANNER: std::cell::RefCell<FftPlanner<f64>> =
            std::cell::RefCell::new(FftPlanner::<f64>::new());
    }
    let transform = PLANNER.with(|planner| {
        let mut planner = planner.borrow_mut();
        if inverse {
            planner.plan_fft_inverse(axis_len)
        } else {
            planner.plan_fft_forward(axis_len)
        }
    });
    let mut line = vec![Complex64::new(0.0, 0.0); axis_len];
    for block in 0..outer {
        for lane in 0..stride {
            for index in 0..axis_len {
                line[index] = values[block * axis_len * stride + index * stride + lane];
            }
            transform.process(&mut line);
            if inverse {
                let scale = axis_len as f64;
                for value in &mut line {
                    *value /= scale;
                }
            }
            for index in 0..axis_len {
                values[block * axis_len * stride + index * stride + lane] = line[index];
            }
        }
    }
}

fn copy_rfft_half(
    values: &[Complex64],
    shape: &[usize],
    fft_length: usize,
) -> (Vec<Complex64>, Vec<usize>) {
    let mut output_shape = shape.to_vec();
    let last = output_shape.len() - 1;
    output_shape[last] = fft_length / 2 + 1;
    let half = output_shape[last];
    let lines = values.len() / fft_length.max(1);
    let mut output = vec![Complex64::new(0.0, 0.0); lines * half];
    for line in 0..lines {
        let source = &values[line * fft_length..(line + 1) * fft_length];
        output[line * half..(line + 1) * half].copy_from_slice(&source[..half]);
    }
    (output, output_shape)
}

fn expand_irfft_half(
    values: &[Complex64],
    input_shape: &[usize],
    fft_length: usize,
) -> (Vec<Complex64>, Vec<usize>) {
    let mut shape = input_shape.to_vec();
    let last = shape.len() - 1;
    shape[last] = fft_length;
    let half = input_shape[last];
    let stride = half.max(1);
    let lines = values.len() / stride;
    let mut output = vec![Complex64::new(0.0, 0.0); lines * fft_length];
    for line in 0..lines {
        let source = &values[line * stride..(line + 1) * stride];
        let copy_len = half.min(fft_length);
        output[line * fft_length..line * fft_length + copy_len]
            .copy_from_slice(&source[..copy_len]);
        let mirror_end = if fft_length.is_multiple_of(2) {
            copy_len.saturating_sub(1)
        } else {
            copy_len
        };
        for index in 1..mirror_end {
            output[line * fft_length + fft_length - index] =
                output[line * fft_length + index].conj();
        }
    }
    (output, shape)
}

fn validate_shape(
    input_shape: &[usize],
    fft_type: FftType,
    fft_lengths: &[usize],
) -> Result<(), CoreIrError> {
    if fft_lengths.is_empty() {
        return Ok(());
    }
    if fft_lengths.iter().any(|length| *length == 0) {
        return Err(value_error(format!(
            "FFT lengths must be positive, got {fft_lengths:?}"
        )));
    }
    if fft_lengths.len() > input_shape.len() {
        return Err(value_error(format!(
            "FFT input shape {input_shape:?} must have at least as many input dimensions as fft_lengths {fft_lengths:?}."
        )));
    }
    let start = input_shape.len() - fft_lengths.len();
    match fft_type {
        FftType::RFFT | FftType::FFT | FftType::IFFT => {
            if input_shape[start..] != fft_lengths[..] {
                return Err(value_error(format!(
                    "FFT input shape {input_shape:?} minor dimensions must be equal to fft_lengths {fft_lengths:?}"
                )));
            }
        }
        FftType::IRFFT => {
            if input_shape[start..input_shape.len() - 1] != fft_lengths[..fft_lengths.len() - 1] {
                return Err(value_error(format!(
                    "IRFFT input shape {input_shape:?} minor dimensions must be equal to all except the last fft_length, got {fft_lengths:?}"
                )));
            }
        }
    }
    Ok(())
}

/// Source `lax.fft`: bind `fft_p` when tracing, or execute through the host `rustfft` kernel.
pub fn fft(
    x: &CoreIrValue,
    fft_type: FftType,
    fft_lengths: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let input_dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let target_dtype = if fft_type == FftType::RFFT {
        crate::_src::dtypes::to_inexact_dtype(input_dtype)
    } else {
        crate::_src::dtypes::to_complex_dtype(input_dtype)
    };
    let x = if input_dtype == target_dtype {
        Arc::clone(x)
    } else {
        crate::_src::numpy::lax_numpy::astype(x, target_dtype)?
    };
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
    // `apply` binds into an active trace, compiles through StableHLO on a device, and
    // otherwise runs the host kernel — one entry point for every operand kind.
    crate::_src::numpy::lax_numpy::apply(fft_p(), std::slice::from_ref(&x), params)
}

pub(crate) fn fft_host_eval(
    x: &CoreIrValue,
    fft_type: FftType,
    fft_lengths: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let input = host(x)?;
    validate_shape(input.shape(), fft_type, fft_lengths)?;
    let input_real_dtype = real_dtype(input.dtype());
    if fft_lengths.is_empty() {
        let output = match fft_type {
            FftType::RFFT => input.cast(input_real_dtype).map_err(host_error)?,
            FftType::IRFFT | FftType::FFT | FftType::IFFT => input
                .cast(complex_dtype(input.dtype()))
                .map_err(host_error)?,
        };
        return Ok(Arc::new(output) as CoreIrValue);
    }

    let k = fft_lengths.len();
    let start = input.shape().len() - k;
    let complex_output_dtype = complex_dtype(input.dtype());
    let real_output_dtype = real_dtype(input.dtype());
    if real_output_dtype == DType::Float32 {
        let (mut values, mut shape, complex_output): (Vec<Complex32>, Vec<usize>, bool) =
            match fft_type {
                FftType::FFT | FftType::IFFT => {
                    let converted = input.cast(complex_output_dtype).map_err(host_error)?;
                    let vals = match converted.storage() {
                        NdArrayStorage::C64(v) => v.clone(),
                        _ => return Err(value_error("expected complex64 FFT input")),
                    };
                    (vals, input.shape().to_vec(), true)
                }
                FftType::RFFT => {
                    let converted = input.cast(real_output_dtype).map_err(host_error)?;
                    let vals = match converted.storage() {
                        NdArrayStorage::F32(v) => v.iter().map(|&r| Complex32::new(r, 0.0)).collect(),
                        _ => return Err(value_error("expected float32 RFFT input")),
                    };
                    (vals, input.shape().to_vec(), true)
                }
                FftType::IRFFT => {
                    let converted = input.cast(complex_output_dtype).map_err(host_error)?;
                    let src = match converted.storage() {
                        NdArrayStorage::C64(v) => v,
                        _ => return Err(value_error("expected complex64 IRFFT input")),
                    };
                    let mut shape = input.shape().to_vec();
                    let last = shape.len() - 1;
                    let fft_length = fft_lengths[k - 1];
                    shape[last] = fft_length;
                    let half = input.shape()[last];
                    let stride = half.max(1);
                    let lines = src.len() / stride;
                    let mut expanded = vec![Complex32::new(0.0, 0.0); lines * fft_length];
                    for line in 0..lines {
                        let source = &src[line * stride..(line + 1) * stride];
                        let copy_len = half.min(fft_length);
                        expanded[line * fft_length..line * fft_length + copy_len]
                            .copy_from_slice(&source[..copy_len]);
                        let mirror_end = if fft_length.is_multiple_of(2) {
                            copy_len.saturating_sub(1)
                        } else {
                            copy_len
                        };
                        for index in 1..mirror_end {
                            expanded[line * fft_length + fft_length - index] =
                                expanded[line * fft_length + index].conj();
                        }
                    }
                    (expanded, shape, false)
                }
            };
        let inverse = matches!(fft_type, FftType::IFFT | FftType::IRFFT);
        for axis in start..shape.len() {
            axis_transform_f32(&mut values, &shape, axis, inverse);
        }
        if fft_type == FftType::RFFT {
            let fft_length = fft_lengths[k - 1];
            let last = shape.len() - 1;
            shape[last] = fft_length / 2 + 1;
            let half = shape[last];
            let lines = values.len() / fft_length.max(1);
            let mut out = vec![Complex32::new(0.0, 0.0); lines * half];
            for line in 0..lines {
                out[line * half..(line + 1) * half]
                    .copy_from_slice(&values[line * fft_length..line * fft_length + half]);
            }
            values = out;
        }
        let result = if complex_output {
            NdArrayValue::from_storage(shape, NdArrayStorage::C64(values)).map_err(host_error)?
        } else {
            NdArrayValue::from_storage(
                shape,
                NdArrayStorage::F32(values.into_iter().map(|v| v.re).collect()),
            )
            .map_err(host_error)?
        };
        return Ok(Arc::new(result) as CoreIrValue);
    }
    let (mut values, mut shape, complex_output) = match fft_type {
        FftType::FFT | FftType::IFFT => {
            let converted = input.cast(complex_output_dtype).map_err(host_error)?;
            (complex_values(&converted)?, input.shape().to_vec(), true)
        }
        FftType::RFFT => {
            let converted = input.cast(real_output_dtype).map_err(host_error)?;
            (real_values(&converted)?, input.shape().to_vec(), true)
        }
        FftType::IRFFT => {
            let converted = input.cast(complex_output_dtype).map_err(host_error)?;
            let (expanded, expanded_shape) = expand_irfft_half(
                &complex_values(&converted)?,
                input.shape(),
                fft_lengths[k - 1],
            );
            (expanded, expanded_shape, false)
        }
    };

    let inverse = matches!(fft_type, FftType::IFFT | FftType::IRFFT);
    for axis in start..shape.len() {
        axis_transform(&mut values, &shape, axis, inverse);
    }
    if fft_type == FftType::RFFT {
        let (half, half_shape) = copy_rfft_half(&values, &shape, fft_lengths[k - 1]);
        values = half;
        shape = half_shape;
    }
    let result = if complex_output {
        output_complex(values, &shape, complex_output_dtype)?
    } else {
        output_real(values, &shape, real_output_dtype)?
    };
    Ok(Arc::new(result) as CoreIrValue)
}

/// String convenience form matching the Python API's accepted `fft_type`.
pub fn fft_from_str(
    x: &CoreIrValue,
    fft_type: &str,
    fft_lengths: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    fft(x, FftType::parse(fft_type)?, fft_lengths)
}
