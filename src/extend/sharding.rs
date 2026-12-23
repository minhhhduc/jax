//! Public `jax.extend.sharding` namespace re-exporting `op_shardings` and `sharding`.

use crate::_src::core::CoreIrError;

pub use crate::_src::op_shardings::{
    DimSlice, HloSharding, OpShardingSubgroupType, are_hlo_shardings_equal,
    get_num_ways_dim_sharded, is_hlo_sharding_replicated, op_sharding_to_indices,
};
pub use crate::sharding::{NamedSharding, Sharding, SingleDeviceSharding};

/// Opaque native `xla_client.OpSharding` bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpSharding {
    serialized: Vec<u8>,
}

impl OpSharding {
    pub fn serialized(&self) -> &[u8] {
        &self.serialized
    }
}

/// Contract descriptor for source `sharding_impls.GSPMDSharding`.
#[allow(non_camel_case_types)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GSPMDSharding {
    devices: Vec<usize>,
    hlo_sharding: HloSharding,
    memory_kind: Option<String>,
}

impl GSPMDSharding {
    pub fn new(
        devices: Vec<usize>,
        hlo_sharding: HloSharding,
        memory_kind: Option<String>,
    ) -> Self {
        Self {
            devices,
            hlo_sharding,
            memory_kind,
        }
    }

    pub fn devices(&self) -> &[usize] {
        &self.devices
    }

    pub fn hlo_sharding(&self) -> &HloSharding {
        &self.hlo_sharding
    }

    pub fn memory_kind(&self) -> Option<&str> {
        self.memory_kind.as_deref()
    }

    pub fn is_fully_replicated(&self) -> bool {
        crate::_src::op_shardings::is_hlo_sharding_replicated(&self.hlo_sharding)
    }
}

pub fn get_op_sharding_from_serialized_proto(bytes: &[u8]) -> Result<OpSharding, CoreIrError> {
    Ok(OpSharding {
        serialized: bytes.to_vec(),
    })
}

pub fn get_hlo_sharding_from_serialized_proto(bytes: &[u8]) -> Result<HloSharding, CoreIrError> {
    let _ = get_op_sharding_from_serialized_proto(bytes)?;
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.sharding HloSharding native proto parser",
    })
}

pub fn get_serialized_proto_from_hlo_sharding(
    _sharding: &HloSharding,
) -> Result<Vec<u8>, CoreIrError> {
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.extend.sharding HloSharding native proto serializer",
    })
}

pub const SHARDING_PUBLIC_EXPORTS: &[&str] = &[
    "GSPMDSharding",
    "get_op_sharding_from_serialized_proto",
    "get_hlo_sharding_from_serialized_proto",
    "get_serialized_proto_from_hlo_sharding",
];
