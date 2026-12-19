//! Source translation of `jax/_src/pallas/fuser/fusible_dtype.py`
//! (`pack_dtype` / `unpack_dtype` primitive metadata and diagnostics).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const PACK_DTYPE_PRIMITIVE_NAME: &str = "pack_dtype";
pub const UNPACK_DTYPE_PRIMITIVE_NAME: &str = "unpack_dtype";

pub fn pack_non_fusion_dtype_error(dtype_name: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("Attempted to pack non-fusion dtype: {dtype_name}"),
    ))
}

pub fn unpack_non_fusion_dtype_error(dtype_name: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("Attempted to unpack non-fusion dtype: {dtype_name}"),
    ))
}
