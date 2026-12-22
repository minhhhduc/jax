//! Port of `jax/_src/scipy/bessel.py` (re-exporting library-backed `jax::scipy`).
pub use crate::scipy::special::*;

/// Public definitions in the pinned upstream bessel module.
pub const SRC_BESSEL_PUBLIC_EXPORTS: &[&str] = &["iv", "jn", "kn", "yn"];

pub fn has_bessel_export(name: &str) -> bool {
    SRC_BESSEL_PUBLIC_EXPORTS.contains(&name)
}
