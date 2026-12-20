//! Source translation of `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_mask_info.py`
//! (`SmallIntArray`, `downcast_to_small_type`, block-mask classification).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const KERNEL_NAME: &str = "splash_attention_mask_info";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmallIntArray {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
}

/// Exact translation of `_downcast_to_small_type` for non-negative `i32` slices.
pub fn downcast_to_small_type(array: &[i32]) -> Result<SmallIntArray, CoreIrError> {
    if array.iter().any(|&v| v < 0) {
        return Err(value_error("Expected non-negative array."));
    }
    if array.is_empty() {
        return Ok(SmallIntArray::I32(Vec::new()));
    }
    let max_val = array.iter().copied().max().unwrap();
    if max_val <= i8::MAX as i32 {
        Ok(SmallIntArray::I8(array.iter().map(|&v| v as i8).collect()))
    } else if max_val <= i16::MAX as i32 {
        Ok(SmallIntArray::I16(
            array.iter().map(|&v| v as i16).collect(),
        ))
    } else {
        Ok(SmallIntArray::I32(array.to_vec()))
    }
}

/// Validates the two-dimensional mask before attention softmax is lowered.
/// A row with no enabled KV positions would divide by zero in the softmax.
pub fn check_mask(mask: &[bool], shape: (usize, usize)) -> Result<(), CoreIrError> {
    let (rows, cols) = shape;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| value_error("Mask shape is too large"))?;
    if mask.len() != expected {
        return Err(value_error(format!(
            "Mask has {} elements, expected shape ({rows}, {cols})",
            mask.len()
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || mask.chunks_exact(cols).any(|row| !row.iter().any(|&v| v)) {
        return Err(value_error(
            "Some rows of the mask (along the kv dimension) are all zeros.\nThis is would result in a division by zero when computing the attention softmax.",
        ));
    }
    Ok(())
}

/// Block classification matching `MaskInfo.block_mask` (`0` = empty, `1` = partial, `2` = full).
pub fn classify_block_mask(block: &[bool]) -> u8 {
    if block.is_empty() || block.iter().all(|&b| !b) {
        0
    } else if block.iter().all(|&b| b) {
        2
    } else {
        1
    }
}
