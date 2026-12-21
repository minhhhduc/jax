//! Port of `jax/_src/lib/mosaic_gpu.py`.

pub const MOSAIC_GPU_AVAILABLE: bool = false;

/// Whether the native Mosaic GPU binding was linked for this build.
pub const fn bindings_available() -> bool {
    MOSAIC_GPU_AVAILABLE
}
