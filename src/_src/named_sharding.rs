//! Port of `jax/_src/named_sharding.py` (re-exporting `NamedSharding` and `UNSPECIFIED`).

pub use crate::_src::sharding::NamedSharding;
pub use crate::_src::sharding_impls::{is_unspecified, UnspecifiedValue, UNSPECIFIED};
