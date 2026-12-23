//! Source translation of `jax/experimental/pallas/ops/tpu/matmul.py`
//! (dtype deduction and host execution backed by `faer` via `linalg_adapter`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::linalg_adapter;

pub const KERNEL_NAME: &str = "matmul";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulContract {
    pub x_shape: (usize, usize),
    pub y_shape: (usize, usize),
    pub output_shape: (usize, usize),
    pub block_shape: (usize, usize),
    pub block_k: usize,
    pub out_dtype: DType,
    pub acc_dtype: DType,
    pub debug: bool,
}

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
            format!("Cannot deduce output dtype for different input dtypes: {x_dtype}, {y_dtype}"),
        )));
    }
    Ok(x_dtype)
}

/// Validates the public `matmul` arguments and builds its launch descriptor.
pub fn validate_matmul_contract(
    x_shape: &[usize],
    y_shape: &[usize],
    x_dtype: DType,
    y_dtype: DType,
    block_shape: (usize, usize),
    block_k: usize,
    out_dtype: Option<DType>,
    debug: bool,
) -> Result<MatmulContract, CoreIrError> {
    let [x_rows, x_cols] = x_shape else {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Expected rank-2 x shape, got {x_shape:?}"),
        )));
    };
    let [y_rows, y_cols] = y_shape else {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Expected rank-2 y shape, got {y_shape:?}"),
        )));
    };
    if x_cols != y_rows {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("matmul shapes are incompatible: {x_shape:?} and {y_shape:?}"),
        )));
    }
    if block_shape.0 == 0 || block_shape.1 == 0 || block_k == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ZeroDivisionError,
            "integer division or modulo by zero",
        )));
    }
    Ok(MatmulContract {
        x_shape: (*x_rows, *x_cols),
        y_shape: (*y_rows, *y_cols),
        output_shape: (*x_rows, *y_cols),
        block_shape,
        block_k,
        out_dtype: deduce_out_dtype(x_dtype, y_dtype, out_dtype)?,
        acc_dtype: select_acc_dtype(x_dtype),
        debug,
    })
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
