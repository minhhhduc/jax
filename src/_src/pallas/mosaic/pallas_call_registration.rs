//! Source translation of `jax/_src/pallas/mosaic/pallas_call_registration.py`
//! (`get_memory_space_for_core`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::mosaic::core::{CoreType, HasSideEffects, SideEffectType};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedSideEffectType {
    Bool(bool),
    Type(SideEffectType),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilingContract {
    Compact,
    SparseCore,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemorySpaceResolution {
    pub input: Vec<Option<TpuCustomCallMemorySpace>>,
    pub output: Vec<Option<TpuCustomCallMemorySpace>>,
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
        (PallasMemorySpace::Semaphore, CoreType::Tc) => Ok(TpuCustomCallMemorySpace::SemaphoreMem),
        (PallasMemorySpace::Semaphore, other) => Err(value_error(format!(
            "Invalid kernel type for semaphore: {other}"
        ))),
    }
}

/// Resolves aliased input/output memory spaces before native lowering.
pub fn resolve_memory_spaces(
    input: &[Option<PallasMemorySpace>],
    output: &[Option<PallasMemorySpace>],
    aliases: &[(usize, usize)],
    kernel_type: CoreType,
) -> Result<MemorySpaceResolution, CoreIrError> {
    let resolve = |values: &[Option<PallasMemorySpace>]| {
        values
            .iter()
            .map(|space| {
                space
                    .map(|space| get_memory_space_for_core(space, kernel_type))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let mut input = resolve(input)?;
    let mut output = resolve(output)?;

    for &(input_index, output_index) in aliases {
        let Some(input_space) = input
            .get(input_index)
            .copied()
            .flatten()
            .or_else(|| output.get(output_index).copied().flatten())
        else {
            continue;
        };
        if let Some(existing) = input.get(input_index).copied().flatten()
            && existing != input_space
        {
            return Err(value_error(format!(
                "In/out memory space conflict for alias {input_index}->{output_index}: {existing:?} != {input_space:?}"
            )));
        }
        if let Some(existing) = output.get(output_index).copied().flatten()
            && existing != input_space
        {
            return Err(value_error(format!(
                "In/out memory space conflict for alias {input_index}->{output_index}: {input_space:?} != {existing:?}"
            )));
        }
        if let Some(slot) = input.get_mut(input_index) {
            *slot = Some(input_space);
        }
        if let Some(slot) = output.get_mut(output_index) {
            *slot = Some(input_space);
        }
    }
    Ok(MemorySpaceResolution { input, output })
}

/// Matches `_resolve_side_effect_type` without entering XLA lowering.
pub fn resolve_side_effect_type(
    value: HasSideEffects,
) -> Result<ResolvedSideEffectType, CoreIrError> {
    Ok(match value {
        HasSideEffects::Bool(value) => ResolvedSideEffectType::Bool(value),
        HasSideEffects::SideEffectType(value) => ResolvedSideEffectType::Type(value),
    })
}

/// Matches `_resolve_tiling` for the source compiler-parameter contract.
pub fn resolve_tiling(
    kernel_type: Option<CoreType>,
    use_tc_tiling_on_sc: Option<bool>,
) -> Result<Option<TilingContract>, CoreIrError> {
    if kernel_type == Some(CoreType::Tc) {
        return match use_tc_tiling_on_sc {
            None => Ok(None),
            Some(_) => Err(value_error(
                "use_tc_tiling_on_sc= is not supported for TC kernels",
            )),
        };
    }
    Ok(Some(if use_tc_tiling_on_sc.unwrap_or(true) {
        TilingContract::Compact
    } else {
        TilingContract::SparseCore
    }))
}

/// Native MLIR/custom-call lowering remains outside the Rust frontend port.
pub fn pallas_call_tpu_lowering_rule_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.mosaic.pallas_call_tpu_lowering_rule (native lowering)",
    }
}

pub fn pallas_call_tpu_lowering_rule() -> CoreIrError {
    pallas_call_tpu_lowering_rule_boundary()
}
