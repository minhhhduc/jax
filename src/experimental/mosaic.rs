//! Port of `jax/experimental/mosaic/` (Mosaic configuration).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MosaicConfig {
    pub target_arch: Option<String>,
    pub enable_pipeline_emit: bool,
}

impl MosaicConfig {
    pub fn for_arch(arch: impl Into<String>) -> Self {
        Self {
            target_arch: Some(arch.into()),
            enable_pipeline_emit: false,
        }
    }
}
