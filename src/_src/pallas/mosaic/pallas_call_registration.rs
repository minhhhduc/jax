//! Source translation of `jax/_src/pallas/mosaic/pallas_call_registration.py`
//! (`get_memory_space_for_core`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::mosaic::core::CoreType;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PallasMemorySpace {
    Hbm,
    Vmem,
    Smem,
    Semaphore,
    Host,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TpuCustomCallMemorySpace {
    Hbm,
    Vmem,
    ScVectorVmem,
    Smem,
    ScScalarSmem,
    ScVectorSmem,
    SemaphoreMem,
    ScScalarSemaphoreMem,
    Host,
}

/// Resolves the TPU custom-call memory space for `(ms, kernel_type)` matching
/// `_get_memory_space_from_aval`.
pub fn get_memory_space_for_core(
    ms: PallasMemorySpace,
    kernel_type: CoreType,
) -> Result<TpuCustomCallMemorySpace, CoreIrError> {
    match (ms, kernel_type) {
        (PallasMemorySpace::Hbm, _) => Ok(TpuCustomCallMemorySpace::Hbm),
        (PallasMemorySpace::Host, _) => Ok(TpuCustomCallMemorySpace::Host),
        (PallasMemorySpace::Vmem, CoreType::Tc) => Ok(TpuCustomCallMemorySpace::Vmem),
        (PallasMemorySpace::Vmem, CoreType::ScVectorSubcore) => {
            Ok(TpuCustomCallMemorySpace::ScVectorVmem)
        }
        (PallasMemorySpace::Vmem, other) => Err(value_error(format!(
            "Invalid kernel type for VMEM: {other}"
        ))),
        (PallasMemorySpace::Smem, CoreType::ScScalarSubcore) => {
            Ok(TpuCustomCallMemorySpace::ScScalarSmem)
        }
        (PallasMemorySpace::Smem, CoreType::ScVectorSubcore) => {
            Ok(TpuCustomCallMemorySpace::ScVectorSmem)
        }
        (PallasMemorySpace::Smem, CoreType::Tc) => Ok(TpuCustomCallMemorySpace::Smem),
        (PallasMemorySpace::Semaphore, CoreType::ScScalarSubcore) => {
            Ok(TpuCustomCallMemorySpace::ScScalarSemaphoreMem)
        }
        (PallasMemorySpace::Semaphore, CoreType::Tc) => {
            Ok(TpuCustomCallMemorySpace::SemaphoreMem)
        }
        (PallasMemorySpace::Semaphore, other) => Err(value_error(format!(
            "Invalid kernel type for semaphore: {other}"
        ))),
    }
}
