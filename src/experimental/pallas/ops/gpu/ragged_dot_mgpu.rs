//! Source translation of `jax/experimental/pallas/ops/gpu/ragged_dot_mgpu.py`
//! (`GroupInfo::create` and `ragged_dot` validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "ragged_dot_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

/// Information regarding the group being processed in a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupInfo {
    pub group_id: i32,
    pub block: i32,
    pub block_start: i32,
    pub actual_start: i32,
    pub actual_end: i32,
    pub start_within_block: i32,
    pub actual_size: i32,
}

impl GroupInfo {
    /// Get the group info for the current block tile `tid`.
    pub fn create(group_lengths: &[i32], tile: i32, tid: i32) -> Result<Self, CoreIrError> {
        if tile <= 0 {
            return Err(value_error("tile must be positive"));
        }
        let mut block = 0i32;
        let mut group = 0i32;
        let mut group_start = 0i32;
        let mut group_end = 0i32;
        let mut end = 0i32;

        for (i, &b) in group_lengths.iter().enumerate() {
            if b < 0 {
                return Err(value_error("group lengths must be non-negative"));
            }
            let start = end;
            end = start
                .checked_add(b)
                .ok_or_else(|| value_error("group lengths overflow i32"))?;
            let final_idx = end - 1;
            let start_block = start.div_euclid(tile);
            let final_block = final_idx.div_euclid(tile);
            let block_end = final_block
                .checked_add(1)
                .ok_or_else(|| value_error("group block count overflow i32"))?;
            let i_i32 = i32::try_from(i).map_err(|_| value_error("group index overflows i32"))?;
            let tid_begin = start_block
                .checked_add(i_i32)
                .ok_or_else(|| value_error("group thread range overflows i32"))?;
            let tid_end = block_end
                .checked_add(i_i32)
                .ok_or_else(|| value_error("group thread range overflows i32"))?;
            if tid_begin <= tid && tid < tid_end {
                block = tid - tid_begin + start_block;
                group = i_i32;
                group_start = start;
                group_end = end;
            }
        }

        let block_start = block
            .checked_mul(tile)
            .ok_or_else(|| value_error("block start overflows i32"))?;
        let block_end = block_start
            .checked_add(tile)
            .ok_or_else(|| value_error("block end overflows i32"))?;
        let actual_start = group_start.max(block_start);
        let actual_end = group_end.min(block_end);
        let start_within_block = actual_start - block_start;
        let actual_size = actual_end - actual_start;
        Ok(Self {
            group_id: group,
            block,
            block_start,
            actual_start,
            actual_end,
            start_within_block,
            actual_size,
        })
    }
}

pub fn validate_group_lengths(group_lengths: &[i32]) -> Result<usize, CoreIrError> {
    group_lengths.iter().try_fold(0usize, |total, &length| {
        if length < 0 {
            return Err(value_error("group lengths must be non-negative"));
        }
        total
            .checked_add(length as usize)
            .ok_or_else(|| value_error("group lengths exceed usize range"))
    })
}

/// Validates `ragged_dot` shapes, dtypes, and block_k divisibility.
pub fn validate_ragged_dot(
    lhs_shape: (usize, usize),
    rhs_shape: (usize, usize, usize),
    group_sizes_len: usize,
    lhs_dtype: DType,
    rhs_dtype: DType,
    block_k: usize,
    transpose_rhs: bool,
) -> Result<(usize, usize, usize, usize), CoreIrError> {
    if lhs_dtype != rhs_dtype {
        return Err(not_implemented(format!(
            "lhs and rhs must have the same dtype, got {lhs_dtype:?} and {rhs_dtype:?}"
        )));
    }
    let (m, k) = lhs_shape;
    let (g, mut k2, mut n) = rhs_shape;
    if transpose_rhs {
        std::mem::swap(&mut k2, &mut n);
    }
    if group_sizes_len != g {
        return Err(value_error(format!(
            "Expected group_sizes to have shape {g} but got ({group_sizes_len},)"
        )));
    }
    if k != k2 {
        return Err(value_error(format!(
            "lhs.shape={k} must match rhs.shape={k2}"
        )));
    }
    if block_k == 0 || !k.is_multiple_of(block_k) {
        return Err(value_error(format!(
            "k={k} must be a multiple of block_k={block_k}"
        )));
    }
    Ok((m, k, n, g))
}
