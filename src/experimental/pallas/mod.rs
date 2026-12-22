//! Port of `jax/experimental/pallas/`.

pub use crate::pallas::*;
pub use crate::_src::pallas::primitives::{reciprocal, DeviceIdType};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_shape: Vec<Option<usize>>,
}

pub mod ops;
pub mod triton;

/// Deprecated names kept discoverable at the experimental alias boundary.
pub const EXPERIMENTAL_PALLAS_DEPRECATED_EXPORTS: &[&str] = &[
    "DeviceIdType",
    "reciprocal",
    "core_map",
    "dot",
    "debug_checks_enabled",
];

pub fn has_experimental_pallas_deprecated_export(name: &str) -> bool {
    EXPERIMENTAL_PALLAS_DEPRECATED_EXPORTS.contains(&name)
}
