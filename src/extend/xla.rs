//! Public `jax.extend.xla` namespace re-exporting `jax._src.xla_transform`.

pub use crate::_src::xla_transform::{
    HloTransformCallback, PipelineStage, clear_hlo_module_transformation, normalize_platforms,
    register_hlo_module_transformation, run_hlo_module_transformations,
};
