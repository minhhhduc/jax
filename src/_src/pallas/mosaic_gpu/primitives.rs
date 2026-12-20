//! Source translation of `jax/_src/pallas/mosaic_gpu/primitives.py`
//! (`WARP_SIZE`, `WARPGROUP_SIZE`, and `check_ref_is_abstract_ref`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const WARP_SIZE: usize = 32;
pub const WARPGROUP_SIZE: usize = 128;

/// Matches `_check_ref` reference-type validation.
pub fn check_ref_is_abstract_ref(is_ref: bool, name: &str, aval_repr: &str) -> Result<(), CoreIrError> {
    if !is_ref {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("{name} must be a reference, got {aval_repr}"),
        )));
    }
    Ok(())
}

use crate::_src::layout::LayoutMode;
use crate::_src::pallas::core::MemorySpace as PallasMemorySpace;
use crate::_src::pallas::mosaic_gpu::core::MemorySpace;

fn type_error(message: impl Into<String>) -> CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::TypeError,
        message,
    ))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::ValueError,
        message,
    ))
}

fn gpu_space_name(space: MemorySpace) -> &'static str {
    match space {
        MemorySpace::Gmem => "GMEM",
        MemorySpace::Smem => "SMEM",
        MemorySpace::Tmem => "TMEM",
        MemorySpace::Regs => "REGS",
    }
}

/// Source `_check_ref`: validates a ref's memory space.
///
/// `memory_space` is the ref's GPU memory space; `None` stands for the
/// source's missing/`DEFAULT` space, which is treated as GMEM.
pub fn check_ref(
    memory_space: Option<MemorySpace>,
    expected: MemorySpace,
    name: &str,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    let effective = memory_space.unwrap_or(MemorySpace::Gmem);
    if effective != expected {
        return Err(value_error(format!(
            "{name} must be a {} reference, got {aval_repr}",
            gpu_space_name(expected)
        )));
    }
    Ok(())
}

/// Source `_check_ref` for the SMEM barrier operands.
pub fn check_barrier_ref(
    memory_space: Option<MemorySpace>,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    check_ref(memory_space, MemorySpace::Smem, "barrier", aval_repr)
}

/// Source `_check_ref`'s non-ref branch.
pub fn check_is_ref(is_ref: bool, name: &str, aval_repr: &str) -> Result<(), CoreIrError> {
    if !is_ref {
        return Err(type_error(format!(
            "{name} must be a reference, got {aval_repr}"
        )));
    }
    Ok(())
}

/// Source `_check_layout_mode`.
pub fn check_layout_mode(layout_mode: LayoutMode) -> Result<(), CoreIrError> {
    if !matches!(layout_mode, LayoutMode::PallasGpu | LayoutMode::Auto) {
        let name = match layout_mode {
            LayoutMode::Auto => "LayoutMode.AUTO",
            LayoutMode::Jax => "LayoutMode.JAX",
            LayoutMode::PallasTpu => "LayoutMode.PALLAS_TPU",
            LayoutMode::PallasGpu => "LayoutMode.PALLAS_GPU",
        };
        return Err(value_error(format!(
            "Layout mode must be PALLAS_GPU or AUTO, when tracing a Pallas/Mosaic GPU kernel, but got {name}"
        )));
    }
    Ok(())
}

/// Source `_wait_gmem_to_smem_abstract_eval` argument check.
pub fn wait_gmem_to_smem_checks(n: i64) -> Result<(), CoreIrError> {
    if n < 0 {
        return Err(value_error(format!(
            "n must be a non-negative integer, got {n}"
        )));
    }
    Ok(())
}

/// Source `_check_ref` accepting the pallas default memory space.
pub fn check_ref_from_pallas(
    memory_space: Option<PallasMemorySpace>,
    expected: MemorySpace,
    name: &str,
    aval_repr: &str,
) -> Result<(), CoreIrError> {
    match memory_space {
        None | Some(PallasMemorySpace::Default) => {
            check_ref(Some(MemorySpace::Gmem), expected, name, aval_repr)
        }
        Some(_) => Err(value_error(format!(
            "{name} must be a {} reference, got {aval_repr}",
            gpu_space_name(expected)
        ))),
    }
}
