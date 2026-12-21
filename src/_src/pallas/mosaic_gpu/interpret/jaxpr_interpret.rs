//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/jaxpr_interpret.py`
//! (`validate_gpu_memory_space`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Matches `_raise_if_unsupported_memory_space`.
pub fn validate_gpu_memory_space(space: Option<&str>) -> Result<(), CoreIrError> {
    match space {
        None | Some("gmem" | "smem" | "tmem" | "regs") => Ok(()),
        Some(other) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported memory space: {other}"),
        ))),
    }
}

/// Matches `_raise_if_unsupported_collective_axes` for scoped allocations.
pub fn validate_collective_allocation(
    has_explicit_thread_axis: bool,
    has_collective_cluster_axis: bool,
    thread_axis_collective: bool,
) -> Result<(), CoreIrError> {
    if !has_explicit_thread_axis {
        if has_collective_cluster_axis || thread_axis_collective {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Requesting collective allocations, but no explicit thread axis specified.",
            )));
        }
        return Ok(());
    }
    if has_collective_cluster_axis {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Collective allocations along cluster axes are not supported.",
        )));
    }
    if !thread_axis_collective {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Scoped allocation must have the thread axis in its collective axes.",
        )));
    }
    Ok(())
}

/// Resolves collective axis names to the boolean tuple consumed by the
/// interpreter contract.
pub fn resolve_collective_axes(
    axis_names: &[String],
    collective_axes: &[String],
) -> Result<Vec<bool>, CoreIrError> {
    for axis in collective_axes {
        if !axis_names.iter().any(|name| name == axis) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Collective axis `{axis}` not found among axes `{axis_names:?}`"),
            )));
        }
    }
    Ok(axis_names
        .iter()
        .map(|axis| collective_axes.iter().any(|name| name == axis))
        .collect())
}
