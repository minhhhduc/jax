//! Port of `jax/_src/lib/mosaic_gpu.py`.

pub const MOSAIC_GPU_AVAILABLE: bool = false;
pub const MISSING_BINDINGS_ERROR: &str = "Failed to import the Mosaic GPU bindings";

/// Whether the native Mosaic GPU binding was linked for this build.
pub const fn bindings_available() -> bool {
    MOSAIC_GPU_AVAILABLE
}

pub const fn bindings_error() -> Option<&'static str> {
    if MOSAIC_GPU_AVAILABLE {
        None
    } else {
        Some(MISSING_BINDINGS_ERROR)
    }
}
