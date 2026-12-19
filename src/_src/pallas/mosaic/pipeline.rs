//! Source translation of `jax/_src/pallas/mosaic/pipeline.py` (slice calculations).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::utils::{align_to, cdiv_signed};

pub const MODULE_NAME: &str = "pipeline";

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicSlice {
    pub start: i64,
    pub size: i64,
}

/// Exact translation of `_create_blocked_slice` for concrete integer bounds.
pub fn create_blocked_slice(
    block_index: i64,
    block_size: i64,
    dim_size: i64,
    tiling: Option<i64>,
) -> Result<DynamicSlice, CoreIrError> {
    let block_start = block_size * block_index;
    let dim_rem = dim_size.rem_euclid(block_size);
    if dim_rem == 0 {
        return Ok(DynamicSlice {
            start: block_start,
            size: block_size,
        });
    }
    let Some(tiling) = tiling else {
        return Err(value_error(
            "If tiling is None, block_size must divide dim_size.",
        ));
    };
    if block_size.rem_euclid(tiling) != 0 {
        return Err(value_error(format!(
            "Block size must divide tiling: block_size={block_size}, tiling={tiling}"
        )));
    }
    let num_blocks = cdiv_signed(dim_size, block_size);
    let is_last = block_index == num_blocks - 1;
    let rounded_size = if is_last {
        align_to(dim_rem, tiling)
    } else {
        block_size
    };
    Ok(DynamicSlice {
        start: block_start,
        size: rounded_size,
    })
}

/// Exact translation of `_create_bounded_slice` for concrete integer bounds.
pub fn create_bounded_slice(
    slice_start: i64,
    slice_size: i64,
    block_size: i64,
    dim_size: i64,
    tiling: Option<i64>,
) -> Result<DynamicSlice, CoreIrError> {
    if let Some(t) = tiling
        && block_size.rem_euclid(t) != 0
    {
        return Err(value_error(format!(
            "Block size must divide tiling: block_size={block_size}, tiling={t}"
        )));
    }
    let Some(tiling) = tiling else {
        return Ok(DynamicSlice {
            start: slice_start,
            size: slice_size,
        });
    };
    let is_oob = slice_start + slice_size > dim_size;
    let remaining = dim_size - slice_start;
    let rounded_size = if is_oob { remaining } else { slice_size };
    Ok(DynamicSlice {
        start: slice_start,
        size: align_to(rounded_size, tiling),
    })
}
