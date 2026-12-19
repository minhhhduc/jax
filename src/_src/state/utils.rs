//! Port of `jax/_src/state/utils.py` (bitcast shape evaluation helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn dtype_bitwidth(dtype: DType) -> usize {
    match dtype {
        DType::Bool | DType::Int8 | DType::Uint8 => 8,
        DType::Int16 | DType::Uint16 | DType::Float16 | DType::Bfloat16 => 16,
        DType::Int32 | DType::Uint32 | DType::Float32 => 32,
        DType::Int64 | DType::Uint64 | DType::Float64 | DType::Complex64 => 64,
        DType::Complex128 => 128,
        DType::Int1 | DType::Uint1 => 1,
        DType::Int2 | DType::Uint2 => 2,
        DType::Int4 | DType::Uint4 => 4,
        _ => 32,
    }
}

/// Compute the output shape of a stateful ref bitcast from `src_dtype` to
/// `dst_dtype` (source `eval_bitcast_shape`).
pub fn eval_bitcast_shape(
    src_shape: &[usize],
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<Vec<usize>, CoreIrError> {
    let x_bits = dtype_bitwidth(src_dtype);
    let y_bits = dtype_bitwidth(dst_dtype);
    let mut shape = src_shape.to_vec();
    if x_bits != y_bits {
        if shape.len() < 2 {
            return Err(not_implemented(
                "Bitcast 1D ref with bitwidth change is not supported.",
            ));
        }
        let idx = shape.len() - 2;
        if (shape[idx] * x_bits) % y_bits != 0 {
            return Err(value_error(
                "Expected input and output shapes are the same after multiplying \
                 the second-minor dimension by the bitwidths.",
            ));
        }
        shape[idx] = shape[idx] * x_bits / y_bits;
    }
    Ok(shape)
}
