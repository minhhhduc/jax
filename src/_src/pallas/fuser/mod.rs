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
    pull_block_spec_boundary as pull_block_spec, push_block_spec_boundary as push_block_spec,
    push_pull_block_spec_boundary as push_pull_block_spec,
};
pub use custom_evaluate::evaluate_boundary as evaluate;
pub use custom_fusion_lib::custom_fusion_boundary as custom_fusion;
pub use fuser_utils::{block_spec_with_prefetch, filter_no_block_specs};
pub use fusible::fusible_boundary as fusible;
pub use fusion::Fusion;
pub use jaxpr_fusion::fuse_boundary as fuse;
