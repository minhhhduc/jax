//! Source translation of `jax/_src/pallas/triton/primitives.py`
//! (`approx_tanh_asm`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

/// Returns `(asm, constraint)` for PTX/ROCm `approx_tanh` matching `approx_tanh`.
pub fn approx_tanh_asm(dtype: DType) -> Result<(&'static str, &'static str), CoreIrError> {
    match dtype {
        DType::Float16 => Ok(("tanh.approx.f16 $0, $1;", "h")),
        DType::Bfloat16 => Ok(("tanh.approx.bf16 $0, $1;", "h")),
        DType::Float32 => Ok(("tanh.approx.f32 $0, $1;", "f")),
        DType::Float64 => Ok(("tanh.approx.f64 $0, $1;", "d")),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("approx_tanh does not accept {other:?} arrays"),
        ))),
    }
}
