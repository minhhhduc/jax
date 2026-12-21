//! Public facade for `jax.collect_profile`.

pub use crate::_src::profiler::*;

use crate::_src::core::CoreIrError;

/// Names implemented by the baseline `jax.collect_profile` script.
pub const COLLECT_PROFILE_PUBLIC_EXPORTS: &[&str] = &[
    "collect_profile",
    "main",
    "_parse_xprof_flags",
    "_strip_addresses",
    "_strip_prefix",
    "DEFAULT_NUM_TRACING_ATTEMPTS",
];

pub fn has_collect_profile_export(name: &str) -> bool {
    COLLECT_PROFILE_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
