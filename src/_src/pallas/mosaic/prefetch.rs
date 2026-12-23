//! Source translation of `jax/_src/pallas/mosaic/prefetch.py`
//! (`compute_buffer_shape`, `needs_semaphore`, and `await_prefetch` logic).

use crate::_src::core::CoreIrError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchAllocationContract {
    pub buffer_shape: Vec<usize>,
    pub semaphore_count: Option<usize>,
    pub await_prefetch: bool,
}

/// Resolves the allocation metadata that `_allocate_bref` passes to native
/// ref creation. The ref object and pipeline execution stay native.
pub fn allocate_buffer_contract(
    input_shape: &[usize],
    block_shape: &[usize],
    buffer_count: usize,
    is_trivial_windowing: bool,
    is_sparse_core: bool,
    prefetched_count: usize,
    no_pipelining: bool,
) -> PrefetchAllocationContract {
    let buffer_shape = compute_buffer_shape(
        input_shape,
        block_shape,
        buffer_count,
        is_trivial_windowing,
        is_sparse_core,
    );
    let semaphore_count = needs_semaphore(no_pipelining, is_trivial_windowing, prefetched_count)
        .then_some(buffer_count);
    PrefetchAllocationContract {
        buffer_shape,
        semaphore_count,
        await_prefetch: should_await_prefetch(prefetched_count, no_pipelining),
    }
}

/// The scheduler/kernel callback is a native lowering boundary.
pub fn emit_pipeline_with_async_prefetch_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.mosaic.prefetch.emit_pipeline_with_async_prefetch (native pipeline)",
    }
}

pub fn emit_pipeline_with_async_prefetch() -> CoreIrError {
    emit_pipeline_with_async_prefetch_boundary()
}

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
