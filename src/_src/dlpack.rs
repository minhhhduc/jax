//! Port of `jax/_src/dlpack.py` (DLPack dtype support metadata).

use crate::_src::dtypes::DType;

pub const MIN_DLPACK_VERSION: (u32, u32) = (0, 5);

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
