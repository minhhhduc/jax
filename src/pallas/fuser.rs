//! Port of `jax/pallas/fuser.py` (fusion pipeline options).

use crate::_src::core::CoreIrError;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FuserOptions {
    pub enable_fusion: bool,
}

pub use crate::_src::pallas::fuser::block_spec::BlockIndexTransform;
pub use crate::_src::pallas::fuser::{
    Fusion, block_spec_with_prefetch, custom_fusion, evaluate, filter_no_block_specs, fuse,
    fusible, get_fusion_values, make_scalar_prefetch_handler, pull_block_spec, push_block_spec,
    push_pull_block_spec,
};

/// Names exported by the pinned `jax.pallas.fuser` facade.
pub const FUSER_PUBLIC_EXPORTS: &[&str] = &[
    "BlockIndexTransform",
    "Fusion",
    "block_spec_with_prefetch",
    "custom_fusion",
    "evaluate",
    "filter_no_block_specs",
    "fuse",
    "fusible",
    "get_fusion_values",
    "get_stateful_input_fusion_values",
    "get_stateful_output_fusion_values",
    "get_stateful_input_fusion_values",
    "get_stateful_output_fusion_values",
    "make_scalar_prefetch_handler",
    "pull_block_spec",
    "push_block_spec",
    "push_pull_block_spec",
];

pub fn has_fuser_export(name: &str) -> bool {
    FUSER_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
