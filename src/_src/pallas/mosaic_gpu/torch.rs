//! Source translation of `jax/_src/pallas/mosaic_gpu/torch.py`
//! (dtype mapping and module validation helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Drops any `"torch."` prefix from a torch dtype string.
pub fn strip_torch_dtype_prefix(dtype: &str) -> &str {
    dtype.rsplit('.').next().unwrap_or(dtype)
}

/// Maps an MLIR element type string to its PyTorch dtype name matching `_mlir_to_torch_dtype`.
pub fn mlir_to_torch_dtype_name(mlir_dtype: &str) -> Result<String, CoreIrError> {
    match mlir_dtype {
        "f32" => Ok("float32".to_owned()),
        "f16" => Ok("float16".to_owned()),
        "bf16" => Ok("bfloat16".to_owned()),
        s if s.starts_with('i') || s.starts_with('s') => {
            let bits = &s[1..];
            if bits.chars().all(|c| c.is_ascii_digit()) && !bits.is_empty() {
                Ok(format!("int{bits}"))
            } else {
                Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    format!("Unsupported MLIR type: {mlir_dtype}"),
                )))
            }
        }
        s if s.starts_with('u') => {
            let bits = &s[1..];
            if bits.chars().all(|c| c.is_ascii_digit()) && !bits.is_empty() {
                Ok(format!("uint{bits}"))
            } else {
                Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    format!("Unsupported MLIR type: {mlir_dtype}"),
                )))
            }
        }
        _ => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported MLIR type: {mlir_dtype}"),
        ))),
    }
}

/// Validates that a kernel module contains exactly one `main` function.
pub fn validate_single_main_func(main_func_count: usize) -> Result<(), CoreIrError> {
    if main_func_count != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Expected a single function in the kernel module",
        )));
    }
    Ok(())
}
