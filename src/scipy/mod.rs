//! Upstream `jax/scipy` translation.

use crate::_src::core::CoreIrError;

pub mod cluster;
pub mod fft;
pub mod integrate;
pub mod interpolate;
pub mod linalg;
pub mod ndimage;
pub mod optimize;
pub mod signal;
pub mod sparse;
pub mod spatial;
pub mod special;
pub mod stats;

pub const SCIPY_PUBLIC_EXPORTS: &[&str] = &[
    "interpolate",
    "linalg",
    "ndimage",
    "signal",
    "sparse",
    "special",
    "stats",
    "fft",
    "cluster",
    "integrate",
];

pub fn has_scipy_export(name: &str) -> bool {
    SCIPY_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
