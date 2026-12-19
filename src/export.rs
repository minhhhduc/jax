//! Public `jax.export` namespace re-exporting `jax._src.export`.

pub use crate::_src::export::serialization::{
    EXPORT_MAGIC, ExportedEnvelope, MAX_SUPPORTED_CALLING_CONVENTION_VERSION,
    MIN_SUPPORTED_CALLING_CONVENTION_VERSION,
};
pub use crate::_src::export::shape_poly::{DimExpr, symbolic_shape};
