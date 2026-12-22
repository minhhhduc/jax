//! Port of `jax/_src/lib/triton.py`.

pub use jaxlib::triton::dialect;

pub const TRITON_AVAILABLE: bool = false;

/// Whether the native Triton dialect binding was linked for this build.
pub const fn bindings_available() -> bool {
    TRITON_AVAILABLE
}

pub const fn dialect_available() -> bool {
    true
}

pub fn dialect_registration() -> jaxlib::triton::DialectRegistration {
    jaxlib::triton::register_dialect()
}
