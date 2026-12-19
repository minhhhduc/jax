//! Source translation of `jax/_src/pallas/mosaic/prefetch.py`
//! (`compute_buffer_shape`, `needs_semaphore`, and `await_prefetch` logic).

/// Computes the allocated buffer shape for a buffered ref in `emit_pipeline_with_async_prefetch`.
pub fn compute_buffer_shape(
    input_shape: &[usize],
    block_shape: &[usize],
    buffer_count: usize,
    is_trivial_windowing: bool,
    is_sparse_core: bool,
) -> Vec<usize> {
    if is_trivial_windowing {
        return input_shape.to_vec();
    }
    if block_shape.len() == 1 && !is_sparse_core {
        return vec![buffer_count * block_shape[0]];
    }
    let mut out = Vec::with_capacity(block_shape.len() + 1);
    out.push(buffer_count);
    out.extend_from_slice(block_shape);
    out
}

/// Returns whether a DMA semaphore should be allocated for a buffered ref.
pub fn needs_semaphore(
    no_pipelining: bool,
    is_trivial_windowing: bool,
    prefetched_count: usize,
) -> bool {
    !(no_pipelining || (is_trivial_windowing && prefetched_count == 0))
}

/// Returns whether the pipeline should await an async prefetch.
pub fn should_await_prefetch(prefetched_count: usize, no_pipelining: bool) -> bool {
    prefetched_count > 0 && !no_pipelining
}
