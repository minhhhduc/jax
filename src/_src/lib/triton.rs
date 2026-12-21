//! Port of `jax/_src/lib/triton.py`.

pub const TRITON_AVAILABLE: bool = false;

/// Whether the native Triton dialect binding was linked for this build.
pub const fn bindings_available() -> bool {
    TRITON_AVAILABLE
}
