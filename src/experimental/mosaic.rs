//! Port of `jax/experimental/mosaic/`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MosaicConfig {
    pub target_arch: Option<String>,
    pub enable_pipeline_emit: bool,
}
