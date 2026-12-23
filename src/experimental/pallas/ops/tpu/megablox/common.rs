//! Exact translation of `jax/experimental/pallas/ops/tpu/megablox/common.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "common";

/// Source `is_tpu` for an already-resolved JAX device kind.
pub fn is_tpu(device_kind: &str) -> bool {
    device_kind.contains("TPU")
}

/// Source `tpu_kind` at the native-boundary representation.
pub fn tpu_kind(device_kind: &str) -> &str {
    device_kind
}

/// Parses TPU generation from device kind (e.g. `"TPU v5p"` -> `5`, `"TPU7x"` -> `7`).
pub fn parse_tpu_generation(device_kind: &str) -> Result<u32, CoreIrError> {
    let rest = device_kind
        .strip_prefix("TPU v")
        .or_else(|| device_kind.strip_prefix("TPU"));
    if let Some(after) = rest {
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(ver) = digits.parse::<u32>() {
            return Ok(ver);
        }
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "only TPU devices are supported",
    )))
}

/// Exact translation of `supports_bfloat16_matmul` for a given device kind.
pub fn supports_bfloat16_matmul_for_device(device_kind: &str) -> bool {
    !is_tpu(device_kind)
        || parse_tpu_generation(device_kind).is_ok_and(|g| g >= 4)
}

/// Source `tpu_generation` for an already-resolved device kind.
pub fn tpu_generation(device_kind: &str) -> Result<u32, CoreIrError> {
    parse_tpu_generation(device_kind)
}

/// Exact translation of `assert_is_supported_dtype`.
pub fn assert_is_supported_dtype(dtype: DType) -> Result<(), CoreIrError> {
    if dtype != DType::Bfloat16 && dtype != DType::Float32 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Expected bfloat16 or float32 array but got {dtype:?}."),
        )));
    }
    Ok(())
}

/// Exact translation of `select_input_dtype`.
pub fn select_input_dtype(lhs: DType, rhs: DType, bf16_supported: bool) -> DType {
    if bf16_supported && lhs == DType::Bfloat16 && rhs == DType::Bfloat16 {
        DType::Bfloat16
    } else {
        DType::Float32
    }
}
