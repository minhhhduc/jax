//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/gpu_callbacks.py`
//! (`is_gmem_memory_space` helper).

/// Returns `true` if `space` is `None` or `"gmem"`.
pub fn is_gmem_memory_space(space: Option<&str>) -> bool {
    matches!(space, None | Some("gmem"))
}
