//! Exact translation of `jax/experimental/pallas/ops/tpu/random/prng_utils.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub use crate::_src::random::prng::PrngKey;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
}

fn zero_division_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ZeroDivisionError, msg))
}

pub(super) fn shape_product_u32(shape: &[usize]) -> Result<u32, CoreIrError> {
    let total = shape.iter().try_fold(1_u128, |total, &dimension| {
        total
            .checked_mul(dimension as u128)
            .ok_or_else(|| overflow_error("random shape product exceeds u128"))
    })?;
    u32::try_from(total).map_err(|_| {
        value_error(format!(
            "Shape too large: {total} > {}",
            u32::MAX
        ))
    })
}

pub fn round_up(x: usize, y: usize) -> Result<usize, CoreIrError> {
    if y == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    let adjusted = x
        .checked_add(y - 1)
        .ok_or_else(|| overflow_error("round_up exceeds host limits"))?;
    (adjusted / y)
        .checked_mul(y)
        .ok_or_else(|| overflow_error("round_up exceeds host limits"))
}

/// Source `blocked_iota(block_shape, total_shape)` returning flat row-major `Vec<u32>`.
pub fn blocked_iota(
    block_shape: &[usize],
    total_shape: &[usize],
) -> Result<Vec<u32>, CoreIrError> {
    if block_shape.len() != total_shape.len() {
        return Err(value_error("block_shape and total_shape must have the same rank"));
    }
    let numel = block_shape.iter().copied().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| overflow_error("blocked_iota size exceeds host limits"))
    })?;
    let mut out = vec![0_u32; numel];
    let mut multiplier = 1_usize;
    for dim in (0..block_shape.len()).rev() {
        let dim_size = block_shape[dim];
        let inner_stride = block_shape[dim + 1..]
            .iter()
            .copied()
            .try_fold(1_usize, |acc, size| {
                acc.checked_mul(size)
                    .ok_or_else(|| overflow_error("blocked_iota stride exceeds host limits"))
            })?;
        for (flat, slot) in out.iter_mut().enumerate() {
            let coord = (flat / inner_stride) % dim_size;
            let value = coord
                .checked_mul(multiplier)
                .ok_or_else(|| overflow_error("blocked_iota coordinate exceeds host limits"))?;
            *slot = slot.wrapping_add(value as u32);
        }
        multiplier = multiplier
            .checked_mul(total_shape[dim])
            .ok_or_else(|| overflow_error("blocked_iota multiplier exceeds host limits"))?;
    }
    Ok(out)
}

/// Source `compute_scalar_offset(iteration_index, total_size, block_size)`.
pub fn compute_scalar_offset(
    iteration_index: &[usize],
    total_size: &[usize],
    block_size: &[usize],
) -> Result<usize, CoreIrError> {
    if iteration_index.len() != total_size.len() || iteration_index.len() != block_size.len() {
        return Err(value_error(
            "iteration_index, total_size, and block_size must have the same rank",
        ));
    }
    let mut dim_size = 1_usize;
    let mut total_idx = 0_usize;
    for i in (0..iteration_index.len()).rev() {
        let dim_idx = iteration_index[i]
            .checked_mul(block_size[i])
            .ok_or_else(|| overflow_error("scalar offset exceeds host limits"))?;
        let contribution = dim_idx
            .checked_mul(dim_size)
            .ok_or_else(|| overflow_error("scalar offset exceeds host limits"))?;
        total_idx = total_idx
            .checked_add(contribution)
            .ok_or_else(|| overflow_error("scalar offset exceeds host limits"))?;
        dim_size = dim_size
            .checked_mul(total_size[i])
            .ok_or_else(|| overflow_error("scalar offset exceeds host limits"))?;
    }
    Ok(total_idx)
}
