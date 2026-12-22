//! Port of `jax/_src/tpu_custom_call.py` (Mosaic TPU custom call options).

pub use crate::_src::tpu_info::Tiling;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemorySpace {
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

impl MemorySpace {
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuCustomCallOptions {
    pub cost_estimate_flops: Option<u64>,
    pub vmem_limit_bytes: Option<u64>,
    pub has_side_effects: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuCustomCallContract {
    pub kernel_name: Option<String>,
    pub vmem_limit_bytes: Option<u64>,
    pub serialization_format: Option<i64>,
    pub input_output_aliases: Vec<(usize, usize)>,
    pub output_memory_spaces: Vec<Option<MemorySpace>>,
    pub input_memory_spaces: Vec<Option<MemorySpace>>,
    pub side_effects: TpuSideEffectType,
    pub tiling: Option<Tiling>,
    pub opt_level: Option<OptLevel>,
}

impl Default for TpuCustomCallContract {
    fn default() -> Self {
        Self {
            kernel_name: None,
            vmem_limit_bytes: None,
            serialization_format: Some(1),
            input_output_aliases: Vec::new(),
            output_memory_spaces: Vec::new(),
            input_memory_spaces: Vec::new(),
            side_effects: TpuSideEffectType::Pure,
            tiling: None,
            opt_level: None,
        }
    }
}

impl Default for TpuCustomCallOptions {
    fn default() -> Self {
        Self {
            cost_estimate_flops: None,
            vmem_limit_bytes: None,
            has_side_effects: false,
        }
    }
}

/// Source `OptLevel`: optimization levels for TPU custom calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptLevel {
    /// No optimization.
    O0,
    /// Basic optimization.
    O1,
    /// Default optimization.
    O2,
    /// Aggressive optimization.
    O3,
}

impl OptLevel {
    /// The source enum value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::O0 => "O0",
            Self::O1 => "O1",
            Self::O2 => "O2",
            Self::O3 => "O3",
        }
    }
}

impl std::fmt::Display for OptLevel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}
