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
    for (dim, size) in block_shape.iter().zip(operand_shape) {
        match dim {
            BlockDim::Blocked(block_size) => {
                // A zero block size would divide by zero in the source; it
                // cannot come from a canonical block spec, so treat it as an
                // unsupported layout rather than dividing.
                if *block_size == 0 || !size.is_multiple_of(*block_size) {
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
