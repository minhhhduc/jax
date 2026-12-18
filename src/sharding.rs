//! Public `jax.sharding` namespace re-exporting `jax._src.sharding` and
//! `jax._src.sharding_impls`.

pub use crate::_src::mesh::{AbstractMesh, AxisType, Mesh};
pub use crate::_src::partition_spec::PartitionSpec;
pub use crate::_src::sharding::{NamedSharding, Sharding, SingleDeviceSharding};
pub use crate::_src::sharding_impls::{UNSPECIFIED, UnspecifiedValue, is_unspecified};
