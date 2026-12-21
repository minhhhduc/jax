//! Public `jax.sharding` namespace re-exporting `jax._src.sharding` and
//! `jax._src.sharding_impls`.

use crate::_src::core::CoreIrError;

pub use crate::_src::mesh::{AbstractDevice, AbstractMesh, AxisType, Mesh};
pub use crate::_src::partition_spec::{PartitionSpec, UnreducedKind};
pub use crate::_src::sharding::{NamedSharding, Sharding, SingleDeviceSharding};
pub use crate::_src::sharding_impls::{UNSPECIFIED, UnspecifiedValue, is_unspecified};

pub const SHARDING_PUBLIC_EXPORTS: &[&str] = &[
    "Sharding",
    "NamedSharding",
    "SingleDeviceSharding",
    "set_mesh",
    "get_mesh",
    "make_single_device_sharding",
    "is_single_device_sharding",
    "PartitionSpec",
    "UnreducedKind",
    "Mesh",
    "AbstractDevice",
    "AbstractMesh",
    "AxisType",
    "get_abstract_mesh",
    "use_abstract_mesh",
    "ManualAxisType",
    "no_collectives",
    "reshard",
    "auto_axes",
    "explicit_axes",
];

pub fn has_sharding_export(name: &str) -> bool {
    SHARDING_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
