//! Source translation of `jax/_src/pallas/mosaic_gpu/pipeline.py` block-shape
//! helpers (`_get_block_size`, `_get_block_shape`, `_is_fully_in_bounds`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::core::BlockDim;

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Frontend checks performed by `emit_pipeline` before native lowering.
pub fn validate_emit_pipeline(
    grid: &[Option<usize>],
    max_concurrent_steps: usize,
    delay_release_levels: &[usize],
    has_collective_axes: bool,
) -> Result<(), CoreIrError> {
    if grid.iter().any(|dim| *dim == Some(0)) {
        return Err(value_error(format!(
            "All elements in the grid must be strictly positive, but got grid={grid:?}"
        )));
    }
    if has_collective_axes {
        return Err(not_implemented(
            "pl.BlockSpec with collective_axes= is not supported",
        ));
    }
    if let Some(&delay) = delay_release_levels.iter().min()
        && max_concurrent_steps <= delay
    {
        return Err(value_error(format!(
            "max_concurrent_steps must be greater than all delay_release values, but max_concurrent_steps={max_concurrent_steps} and delay_release_levels={delay_release_levels:?}."
        )));
    }
    Ok(())
}

/// The actual pipeline emitter is provided by the native Mosaic GPU backend.
pub fn emit_pipeline_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.emit_pipeline (native GPU lowering)",
    }
}

/// Source `_get_block_size`.
pub fn get_block_size(dim: BlockDim) -> Result<usize, CoreIrError> {
    match dim {
        BlockDim::Blocked(size) | BlockDim::Element { block_size: size, .. } => Ok(size),
        other => Err(not_implemented(format!(
            "Unsupported block size type: {other:?}"
        ))),
    }
}

/// Source `_get_block_shape`: squeezed axes are dropped.
pub fn get_block_shape(
    block_shape: Option<&[BlockDim]>,
    ref_shape: &[usize],
) -> Result<Vec<usize>, CoreIrError> {
    let Some(block_shape) = block_shape else {
        return Ok(ref_shape.to_vec());
    };
    block_shape
        .iter()
        .filter(|dim| !matches!(dim, BlockDim::Squeezed))
        .map(|dim| get_block_size(*dim))
        .collect()
}

/// Source `_is_fully_in_bounds`: whether all windowed accesses stay in bounds.
pub fn is_fully_in_bounds(
    block_shape: Option<&[BlockDim]>,
    operand_shape: &[usize],
) -> Result<bool, CoreIrError> {
    let Some(block_shape) = block_shape else {
        return Ok(true);
    };
    if block_shape.len() != operand_shape.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "block_shape and operand_shape must have the same length, got {} and {}",
                block_shape.len(),
                operand_shape.len()
            ),
        )));
    }
    for (dim, size) in block_shape.iter().zip(operand_shape) {
        match dim {
            BlockDim::Blocked(block_size) => {
                if *block_size == 0 {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::ZeroDivisionError,
                        "integer modulo by zero",
                    )));
                }
                if !size.is_multiple_of(*block_size) {
                    return Ok(false);
                }
            }
            BlockDim::Element { .. } => return Ok(false),
            BlockDim::Squeezed => continue,
            other => {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("Unsupported block dimension type: {other:?}"),
                )));
            }
        }
    }
    Ok(true)
}

/// Source `_maybe_promise_in_bounds`: needs the GPU block spec's OOB fill mode.
pub fn promise_in_bounds_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.maybe_promise_in_bounds (OOBFillMode block spec)",
    }
}

use crate::_src::pallas::mosaic::pipeline::GridDim;

/// Source `_inc_grid_by_1`: increments the grid indices, wrapping to zero.
pub fn inc_grid_by_1(indices: &[GridDim], grid: &[GridDim]) -> Vec<GridDim> {
    fn inc1(value: GridDim) -> GridDim {
        match value {
            GridDim::Static(value) => GridDim::Static(value + 1),
            GridDim::Dynamic => GridDim::Dynamic,
        }
    }
    fn eq(left: GridDim, right: GridDim) -> Option<bool> {
        match (left, right) {
            (GridDim::Static(left), GridDim::Static(right)) => Some(left == right),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(indices.len());
    let mut carry: Option<bool> = Some(true);
    for (index, size) in indices.iter().zip(grid).rev() {
        let next = match carry {
            Some(true) => inc1(*index),
            Some(false) => *index,
            None => GridDim::Dynamic,
        };
        carry = eq(next, *size);
        out.push(match carry {
            Some(true) => GridDim::Static(0),
            Some(false) => next,
            None => GridDim::Dynamic,
        });
    }
    out.reverse();
    out
}

/// Source `_in_smem`: the default memory space lives in SMEM.
///
/// The GPU-specific `SMEM` enum value is not representable in a pallas
/// `BlockSpec`, so only `None`/`DEFAULT` reach this predicate.
pub fn in_smem(memory_space: Option<crate::_src::pallas::core::MemorySpace>) -> bool {
    matches!(
        memory_space,
        None | Some(crate::_src::pallas::core::MemorySpace::Default)
    )
}

/// Source `_downcast_spec`: rejects `pipeline_mode`; the GPU block-spec
/// conversion is a provider gap.
pub fn downcast_spec(pipeline_mode_present: bool) -> Result<(), CoreIrError> {
    if pipeline_mode_present {
        return Err(not_implemented(
            "pl.BlockSpec with pipeline_mode= is not supported",
        ));
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu._downcast_spec (gpu_core.BlockSpec)",
    })
}

/// Source `_compute_registers`: registers per compute thread, snapped down to
/// a multiple of 8 and clamped to 256.
pub fn compute_registers(
    memory_registers: usize,
    num_compute_wgs: usize,
) -> Result<i64, CoreIrError> {
    if num_compute_wgs == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ZeroDivisionError,
            "float division by zero",
        )));
    }
    let registers = (512.0 - memory_registers as f64) / num_compute_wgs as f64;
    let n_registers = registers.min(256.0);
    Ok(((n_registers / 8.0).floor() * 8.0) as i64)
}

/// Source `_is_index_invariant`: needs index-map tracing and DCE.
pub fn is_index_invariant_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.is_index_invariant (index-map tracing)",
    }
}
