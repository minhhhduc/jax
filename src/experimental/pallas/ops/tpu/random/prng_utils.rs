//! Exact translation of `jax/experimental/pallas/ops/tpu/random/prng_utils.py`.

pub use crate::_src::random::prng::PrngKey;

pub fn round_up(x: usize, y: usize) -> usize {
    assert!(y > 0, "round_up divisor must be positive");
    (x + y - 1) / y * y
}

/// Source `blocked_iota(block_shape, total_shape)` returning flat row-major `Vec<u32>`.
pub fn blocked_iota(block_shape: &[usize], total_shape: &[usize]) -> Vec<u32> {
    assert_eq!(block_shape.len(), total_shape.len());
    let numel: usize = block_shape.iter().copied().product();
    let mut out = vec![0_u32; numel];
    let mut multiplier = 1_usize;
    for dim in (0..block_shape.len()).rev() {
        let dim_size = block_shape[dim];
        let inner_stride: usize = block_shape[dim + 1..].iter().copied().product();
        for (flat, slot) in out.iter_mut().enumerate() {
            let coord = (flat / inner_stride) % dim_size;
            *slot = slot.wrapping_add((coord * multiplier) as u32);
        }
        multiplier *= total_shape[dim];
    }
    out
}

/// Source `compute_scalar_offset(iteration_index, total_size, block_size)`.
pub fn compute_scalar_offset(
    iteration_index: &[usize],
    total_size: &[usize],
    block_size: &[usize],
) -> usize {
    assert_eq!(iteration_index.len(), total_size.len());
    assert_eq!(iteration_index.len(), block_size.len());
    let mut dim_size = 1_usize;
    let mut total_idx = 0_usize;
    for i in (0..iteration_index.len()).rev() {
        let dim_idx = iteration_index[i] * block_size[i];
        total_idx += dim_idx * dim_size;
        dim_size *= total_size[i];
    }
    total_idx
}
