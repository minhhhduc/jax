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
