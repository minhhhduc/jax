//! Public `jax.export` namespace re-exporting `jax._src.export`.

pub use crate::_src::export::_export::{DisabledSafetyCheck, Exported};
pub use crate::_src::export::serialization::{
    EXPORT_MAGIC, ExportedEnvelope, MAX_SUPPORTED_CALLING_CONVENTION_VERSION,
    MIN_SUPPORTED_CALLING_CONVENTION_VERSION,
};
pub use crate::_src::export::shape_poly::{DimExpr, SymbolicScope, symbolic_shape};

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.export` facade.
pub const EXPORT_PUBLIC_EXPORTS: &[&str] = &[
    "DisabledSafetyCheck",
    "Exported",
    "export",
    "deserialize",
    "register_rusttree_node_serialization",
    "register_namedtuple_serialization",
    "maximum_supported_calling_convention_version",
    "minimum_supported_calling_convention_version",
    "default_export_platform",
    "SymbolicScope",
    "is_symbolic_dim",
    "symbolic_dim_bounds",
    "symbolic_shape",
    "symbolic_args_specs",
];

pub fn has_export_export(name: &str) -> bool {
    EXPORT_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
