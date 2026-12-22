//! Port of `jax/_src/pallas/fuser/`.
pub use crate::pallas::fuser::FuserOptions;

pub mod block_spec;
pub mod custom_evaluate;
pub mod custom_fusion_lib;
pub mod fuser_utils;
pub mod fusible;
pub mod fusible_dtype;
pub mod fusion;
pub mod jaxpr_fusion;
pub mod shard_map_fusion;

// Public facade corresponding to `jax._src.pallas.fuser.__init__`.
pub use block_spec::{
    get_fusion_values_boundary as get_fusion_values, make_scalar_prefetch_handler,
    get_stateful_input_fusion_values_boundary as get_stateful_input_fusion_values,
    get_stateful_output_fusion_values_boundary as get_stateful_output_fusion_values,
    pull_block_spec_boundary as pull_block_spec, push_block_spec_boundary as push_block_spec,
    push_pull_block_spec_boundary as push_pull_block_spec,
};
pub use custom_evaluate::evaluate_boundary as evaluate;
pub use custom_fusion_lib::custom_fusion;
pub use fuser_utils::{block_spec_with_prefetch, filter_no_block_specs};
pub use fuser_utils::{
    discharge_state_boundary as discharge_state, make_jaxpr_boundary as make_jaxpr,
};
pub use fusible::fusible_boundary as fusible;
pub use fusion::Fusion;
pub use jaxpr_fusion::fuse_boundary as fuse;
pub use jaxpr_fusion::{
    construct_input_fusion_boundary as construct_input_fusion, fuse_jaxpr_boundary as fuse_jaxpr,
};
pub use shard_map_fusion::fuse_shard_map_jaxpr_boundary as fuse_shard_map_jaxpr;
