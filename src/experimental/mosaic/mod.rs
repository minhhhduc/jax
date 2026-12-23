//! Port of `jax/experimental/mosaic/` (Mosaic configuration).

pub use crate::_src::tpu_custom_call::OptLevel;
pub use crate::_src::tpu_info::Tiling;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TpuMemorySpace {
    Hbm,
    Vmem,
    SemaphoreMem,
    Smem,
    Host,
    ScScalarSemaphoreMem,
    ScVectorSemaphoreMem,
    ScScalarSmem,
    ScVectorSmem,
    ScVectorVmem,
}

impl TpuMemorySpace {
    pub const fn color(self) -> u8 {
        match self {
            Self::Hbm => 0,
            Self::Vmem => 1,
            Self::SemaphoreMem => 2,
            Self::ScScalarSemaphoreMem => 8,
            Self::ScVectorSemaphoreMem => 10,
            Self::Smem => 4,
            Self::Host => 5,
            Self::ScScalarSmem => 11,
            Self::ScVectorSmem => 12,
            Self::ScVectorVmem => 15,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TpuSideEffectType {
    Pure,
    DataflowSideEffecting,
    SideEffecting,
}

impl TpuSideEffectType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pure => "pure",
            Self::DataflowSideEffecting => "dataflow_side_effecting",
            Self::SideEffecting => "side_effecting",
        }
    }
}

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
