//! Source translation of `jax/experimental/pallas/ops/gpu/transposed_ragged_dot_mgpu.py`
//! (`transposed_ragged_dot` validation and group block span computation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "transposed_ragged_dot_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupBlockBounds {
    pub group_starts: Vec<i64>,
    pub group_ends: Vec<i64>,
    pub group_block_starts: Vec<i64>,
    pub group_block_ends: Vec<i64>,
    pub group_num_blocks: Vec<i64>,
}

/// Computes aligned block start/end/count arrays matching `transposed_ragged_dot`.
pub fn compute_group_block_bounds(group_sizes: &[i64], block_k: i64) -> GroupBlockBounds {
    let mut group_starts = Vec::with_capacity(group_sizes.len());
    let mut group_ends = Vec::with_capacity(group_sizes.len());
    let mut group_block_starts = Vec::with_capacity(group_sizes.len());
    let mut group_block_ends = Vec::with_capacity(group_sizes.len());
    let mut group_num_blocks = Vec::with_capacity(group_sizes.len());

    let mut acc = 0i64;
    for &sz in group_sizes {
        let start = acc;
        acc += sz;
        let end = acc;
        let b_start = start.div_euclid(block_k) * block_k;
        let b_end = -((-end).div_euclid(block_k)) * block_k;
        group_starts.push(start);
        group_ends.push(end);
        group_block_starts.push(b_start);
        group_block_ends.push(b_end);
        group_num_blocks.push((b_end - b_start) / block_k);
    }

    GroupBlockBounds {
        group_starts,
        group_ends,
        group_block_starts,
        group_block_ends,
        group_num_blocks,
    }
}

/// Validates `transposed_ragged_dot` shapes, dtypes, and block divisibility.
pub fn validate_transposed_ragged_dot(
    lhs_shape: (usize, usize),
    rhs_shape: (usize, usize),
    lhs_dtype: DType,
    rhs_dtype: DType,
    block_m: usize,
    block_n: usize,
) -> Result<(), CoreIrError> {
    if lhs_dtype != rhs_dtype {
        return Err(not_implemented(format!(
            "lhs and rhs must have the same dtype, got {lhs_dtype:?} and {rhs_dtype:?}"
        )));
    }
    let (k, m) = lhs_shape;
    let (k2, n) = rhs_shape;
    if k != k2 {
        return Err(value_error(format!(
            "lhs.shape={k} must match rhs.shape={k2}"
        )));
    }
    if block_m == 0 || !m.is_multiple_of(block_m) {
        return Err(value_error(format!(
            "m={m} must be a multiple of block_m={block_m}"
        )));
    }
    if block_n == 0 || !n.is_multiple_of(block_n) {
        return Err(value_error(format!(
            "n={n} must be a multiple of block_n={block_n}"
        )));
    }
    Ok(())
}
