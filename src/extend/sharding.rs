//! Public `jax.extend.sharding` namespace re-exporting `op_shardings` and `sharding`.

pub use crate::_src::op_shardings::{
    DimSlice, HloSharding, OpShardingSubgroupType, are_hlo_shardings_equal,
    get_num_ways_dim_sharded, is_hlo_sharding_replicated, op_sharding_to_indices,
};
pub use crate::sharding::{NamedSharding, Sharding, SingleDeviceSharding};
