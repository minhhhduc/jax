//! Public `jax.interpreters.batching` facade.

pub use crate::_src::interpreters::batching::*;

/// Names explicitly exported by `jax/interpreters/batching.py`.
pub const BATCHING_PUBLIC_EXPORTS: &[&str] = &[
    "axis_primitive_batchers",
    "batch_jaxpr_axes",
    "batch_subtrace",
    "bdim_at_front",
    "broadcast",
    "defbroadcasting",
    "defreducer",
    "defvectorized",
    "fancy_primitive_batchers",
    "primitive_batchers",
    "register_vmappable",
    "unregister_vmappable",
    "zero_if_mapped",
];

/// The source singleton is represented by the existing Rust marker type.
#[allow(non_upper_case_globals)]
pub const zero_if_mapped: ZeroIfMapped = ZeroIfMapped;

/// Source `broadcast`, routed through the host/provider boundary.
pub fn broadcast(
    x: crate::_src::core::CoreIrValue,
    size: usize,
    axis: usize,
    mesh_axis: Option<&[String]>,
    provider: &dyn BatchProvider,
) -> Result<crate::_src::core::CoreIrValue, crate::_src::core::CoreIrError> {
    provider.broadcast(None, x, size, axis, mesh_axis)
}

pub fn has_batching_export(name: &str) -> bool {
    BATCHING_PUBLIC_EXPORTS.contains(&name)
}
