//! Port of `jax/_src/tpu_info.py` (TPU chip versions and hardware info).

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChipVersion {
    TpuV2,
    TpuV3,
    TpuV4i,
    TpuV4,
    TpuV5e,
    TpuV5p,
    TpuV6e,
    Tpu7,
    Tpu7x,
    Tpu8i,
    Tpu8t,
}

impl ChipVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TpuV2 => "v2",
            Self::TpuV3 => "v3",
            Self::TpuV4i => "v4i",
            Self::TpuV4 => "v4",
            Self::TpuV5e => "v5e",
            Self::TpuV5p => "v5p",
            Self::TpuV6e => "v6e",
            Self::Tpu7 => "7",
            Self::Tpu7x => "7x",
            Self::Tpu8i => "8i",
            Self::Tpu8t => "8t",
        }
    }

    pub fn num_physical_tensor_cores_per_chip(self) -> usize {
        match self {
            Self::TpuV2
            | Self::TpuV3
            | Self::TpuV4
            | Self::TpuV5p
            | Self::Tpu7
            | Self::Tpu7x
            | Self::Tpu8i => 2,
            Self::TpuV4i | Self::TpuV5e | Self::TpuV6e | Self::Tpu8t => 1,
        }
    }

    pub fn supports_megacore(self) -> bool {
        matches!(self, Self::TpuV4 | Self::TpuV5p)
    }

    pub fn is_lite(self) -> bool {
        matches!(self, Self::TpuV4i | Self::TpuV5e | Self::TpuV6e)
    }
}

impl fmt::Display for ChipVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub fn chip_version_from_device_kind(device_kind: &str) -> Option<ChipVersion> {
    match device_kind {
        "TPU v2" => Some(ChipVersion::TpuV2),
        "TPU v3" => Some(ChipVersion::TpuV3),
        "TPU v4" => Some(ChipVersion::TpuV4),
        "TPU v4 lite" => Some(ChipVersion::TpuV4i),
        "TPU v5e" | "TPU v5 lite" => Some(ChipVersion::TpuV5e),
        "TPU v5" | "TPU v5p" => Some(ChipVersion::TpuV5p),
        "TPU v6e" | "TPU v6 lite" => Some(ChipVersion::TpuV6e),
        "TPU7" => Some(ChipVersion::Tpu7),
        "TPU7x" => Some(ChipVersion::Tpu7x),
        "TPU8i" => Some(ChipVersion::Tpu8i),
        "TPU8t" => Some(ChipVersion::Tpu8t),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseCoreInfo {
    pub num_cores: usize,
    pub num_subcores: usize,
    pub num_lanes: usize,
    pub vmem_capacity_bytes: u64,
    pub dma_granule_size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuInfo {
    pub chip_version: ChipVersion,
    pub generation: u32,
    pub num_cores: usize,
    pub num_lanes: usize,
    pub num_sublanes: usize,
    pub mxu_column_size: usize,
    pub num_mxus: usize,
    pub num_accumulators: usize,
    pub vmem_capacity_bytes: u64,
    pub cmem_capacity_bytes: u64,
    pub smem_capacity_bytes: u64,
    pub hbm_capacity_bytes: u64,
    pub mem_bw_bytes_per_second: u64,
    pub bf16_ops_per_second: u64,
    pub int8_ops_per_second: u64,
    pub fp8_ops_per_second: u64,
    pub int4_ops_per_second: u64,
    pub sparse_core: Option<SparseCoreInfo>,
}

impl TpuInfo {
    pub fn is_lite(&self) -> bool {
        self.chip_version.is_lite()
    }

    pub fn is_split_chip(&self) -> bool {
        self.chip_version.num_physical_tensor_cores_per_chip() > self.num_cores
    }
}
