//! Port of `jax/_src/blocked_sampler.py` (block-level PRNG index helpers).

/// Computes the total number of blocks needed to cover `total_size` elements.
pub fn num_blocks(total_size: usize, block_size: usize) -> usize {
    if block_size == 0 {
        return 0;
    }
    total_size.div_ceil(block_size)
}

/// Computes the `(start, end)` range for block `block_idx`, clamped to `total_size`.
pub fn block_bounds(block_idx: usize, block_size: usize, total_size: usize) -> (usize, usize) {
    let start = block_idx.saturating_mul(block_size).min(total_size);
    let end = start.saturating_add(block_size).min(total_size);
    (start, end)
}
