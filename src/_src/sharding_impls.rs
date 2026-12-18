//! Concrete sharding implementations and sentinel helpers
//! (upstream `jax/_src/sharding_impls.py`).

pub use crate::_src::sharding::{NamedSharding, Sharding, SingleDeviceSharding};

/// Sentinel type representing an unspecified sharding (source `UnspecifiedValue`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct UnspecifiedValue;

/// Canonical unspecified-sharding sentinel (source `UNSPECIFIED`).
pub const UNSPECIFIED: UnspecifiedValue = UnspecifiedValue;

/// Return whether an optional sharding specification is absent (`None`).
pub fn is_unspecified<T>(sharding: Option<&T>) -> bool {
    sharding.is_none()
}
