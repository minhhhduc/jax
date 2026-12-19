//! Source translation of `jax/experimental/pallas/ops/tpu/matmul.py`
//! (dtype deduction and host execution backed by `faer` via `linalg_adapter`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::linalg_adapter;

pub const KERNEL_NAME: &str = "matmul";

/// Deduces output dtype matching `jax/experimental/pallas/ops/tpu/matmul.py`.
pub fn deduce_out_dtype(
    x_dtype: DType,
    y_dtype: DType,
    out_dtype: Option<DType>,
) -> Result<DType, CoreIrError> {
    if let Some(dt) = out_dtype {
        return Ok(dt);
    }
    if x_dtype != y_dtype {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Cannot deduce output dtype for different input dtypes: {x_dtype:?}, {y_dtype:?}"),
        )));
    }
    Ok(x_dtype)
}

/// Selects accumulator dtype (`int32` for 4/8-bit integer inputs, else `float32`).
pub fn select_acc_dtype(x_dtype: DType) -> DType {
    if matches!(
        x_dtype,
        DType::Int8 | DType::Int4 | DType::Uint8 | DType::Uint4
    ) {
        DType::Int32
    } else {
        DType::Float32
    }
}

/// Host matmul execution backed by `faer` via `linalg_adapter::matmul`.
pub fn matmul_f64(x: &[f64], m: usize, k: usize, y: &[f64], n: usize) -> Vec<f64> {
    linalg_adapter::matmul(x, m, k, y, n)
}
