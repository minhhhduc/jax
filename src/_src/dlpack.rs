//! Port of `jax/_src/dlpack.py` (DLPack dtype support metadata).

use crate::_src::dtypes::DType;
use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const DLPACK_VERSION: (u32, u32) = (1, 0);
pub const MIN_DLPACK_VERSION: (u32, u32) = (0, 5);

pub fn validate_max_version(max_version: Option<(u32, u32)>) -> Result<(), CoreIrError> {
    if let Some(version) = max_version
        && version < MIN_DLPACK_VERSION
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::BufferError,
            format!(
                "JAX does not support any version below {:?} but version ({version:?}) was requested.",
                MIN_DLPACK_VERSION
            ),
        )));
    }
    Ok(())
}

/// Returns whether `dtype` is supported by DLPack interchange.
pub fn is_supported_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
            | DType::Float16
            | DType::Bfloat16
            | DType::Float32
            | DType::Float64
            | DType::Complex64
            | DType::Complex128
            | DType::Bool
    )
}
