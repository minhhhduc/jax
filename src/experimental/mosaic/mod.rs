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

    pub fn with_pipeline_emit(mut self, enabled: bool) -> Self {
        self.enable_pipeline_emit = enabled;
        self
    }

    pub fn is_hopper_or_newer(&self) -> bool {
        self.target_arch
            .as_deref()
            .is_some_and(|a| a.starts_with("sm_9") || a.starts_with("sm_10"))
    }
}

pub mod dialects;
pub mod gpu;
