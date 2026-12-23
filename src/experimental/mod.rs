//! Experimental public APIs following the upstream JAX namespace.

use crate::_src::core::CoreIrError;

pub mod array_serialization;
pub mod buffer_callback;
pub mod checkify;
pub mod colocated_python;
pub mod compilation_cache;
pub mod compute_on;
pub mod custom_partitioning;
pub mod fused;
pub mod hijax;
pub mod jax2tf;
pub mod jet;
pub mod key_reuse;
pub mod layout;
pub mod mesh_utils;
pub mod mosaic;
pub mod multihost_utils;
pub mod ode;
pub mod overlap;
pub mod pallas;
pub mod pjit;
pub mod profiler;
pub mod random;
pub mod rnn;
pub mod roofline;
pub mod scheduling_groups;
pub mod serialize_executable;
pub mod shard_map;
pub mod source_mapper;
pub mod sparse;
pub mod thunky;
pub mod topologies;
pub mod transfer;
pub mod x64_context;
pub mod xla_metadata;

pub use crate::_src::callback::io_callback;
pub use crate::_src::dtypes::primal_tangent_dtype;
pub use crate::_src::earray::EArray;

pub const EXPERIMENTAL_PUBLIC_EXPORTS: &[&str] = &["io_callback", "primal_tangent_dtype", "EArray"];

pub fn has_experimental_export(name: &str) -> bool {
    EXPERIMENTAL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
