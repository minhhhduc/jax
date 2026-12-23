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

/// Source `Tiling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tiling {
    /// Compact tiling (`num_sublanes, num_lanes`).
    Compact,
    /// Sparse-core tiling (`num_lanes`) along the minormost axis.
    SparseCore,
}

impl Tiling {
    /// Source `Tiling.shape`, falling back to the default shape without info.
    pub fn shape(self, info: Option<&TpuInfo>) -> Vec<usize> {
        match self {
            Self::Compact => info
                .map(|info| vec![info.num_sublanes, info.num_lanes])
                .unwrap_or_else(|| vec![8, 128]),
            Self::SparseCore => info
                .and_then(|info| info.sparse_core.as_ref())
                .map(|sparse| vec![sparse.num_lanes])
                .unwrap_or_else(|| vec![8]),
        }
    }
}

fn value_error(message: impl Into<String>) -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::Source(crate::_src::core::SourceError::new(
        crate::_src::core::SourceErrorClass::ValueError,
        message,
    ))
}

/// Source `_get_tpu_info_impl`.
pub fn tpu_info_impl(
    chip_version: ChipVersion,
    num_cores: usize,
) -> Result<TpuInfo, crate::_src::core::CoreIrError> {
    const NUM_LANES: usize = 128;
    const NUM_SUBLANES: usize = 8;
    const MXU_COLUMN_SIZE_GEN_LT_6: usize = 128;
    const MXU_COLUMN_SIZE_GEN_GE_6: usize = 256;

    let tensor_cores_per_chip = chip_version.num_physical_tensor_cores_per_chip();
    let cores = tensor_cores_per_chip as u64;
    let sparse = |num_cores, num_subcores, num_lanes, vmem_capacity_bytes, dma_granule_size_bytes| {
        SparseCoreInfo {
            num_cores,
            num_subcores,
            num_lanes,
            vmem_capacity_bytes,
            dma_granule_size_bytes,
        }
    };
    use ChipVersion as C;
    let info = match chip_version {
        C::TpuV2 => TpuInfo {
            chip_version,
            generation: 2,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_LT_6,
            num_mxus: 1,
            num_accumulators: 0,
            vmem_capacity_bytes: 16 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 16 * 1024,
            hbm_capacity_bytes: 16_000_000_000 / cores,
            mem_bw_bytes_per_second: 716_000_000_000 / cores,
            bf16_ops_per_second: 46_000_000_000_000 / cores,
            int8_ops_per_second: 0,
            fp8_ops_per_second: 0,
            int4_ops_per_second: 0,
            sparse_core: None,
        },
        C::TpuV3 => TpuInfo {
            chip_version,
            generation: 3,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_LT_6,
            num_mxus: 2,
            num_accumulators: 0,
            vmem_capacity_bytes: 16 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 16 * 1024,
            hbm_capacity_bytes: 34_400_000_000 / cores,
            mem_bw_bytes_per_second: 825_000_000_000 / cores,
            bf16_ops_per_second: 140_000_000_000_000 / cores,
            int8_ops_per_second: 0,
            fp8_ops_per_second: 0,
            int4_ops_per_second: 0,
            sparse_core: None,
        },
        C::TpuV4i => TpuInfo {
            chip_version,
            generation: 4,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_LT_6,
            num_mxus: 4,
            num_accumulators: 0,
            vmem_capacity_bytes: 16 * 1024 * 1024,
            cmem_capacity_bytes: 134_000_000,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 8_590_000_000,
            mem_bw_bytes_per_second: 614_000_000_000,
            bf16_ops_per_second: 137_000_000_000_000,
            int8_ops_per_second: 0,
            fp8_ops_per_second: 0,
            int4_ops_per_second: 0,
            sparse_core: None,
        },
        C::TpuV4 => TpuInfo {
            chip_version,
            generation: 4,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_LT_6,
            num_mxus: 4,
            num_accumulators: 0,
            vmem_capacity_bytes: 16 * 1024 * 1024,
            cmem_capacity_bytes: 134_000_000 / cores,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 34_400_000_000 / cores,
            mem_bw_bytes_per_second: 1_230_000_000_000 / cores,
            bf16_ops_per_second: 275_000_000_000_000 / cores,
            int8_ops_per_second: 0,
            fp8_ops_per_second: 0,
            int4_ops_per_second: 0,
            sparse_core: None,
        },
        C::TpuV5e => TpuInfo {
            chip_version,
            generation: 5,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_LT_6,
            num_mxus: 4,
            num_accumulators: 0,
            vmem_capacity_bytes: 128 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 17_200_000_000,
            mem_bw_bytes_per_second: 820_000_000_000,
            bf16_ops_per_second: 197_000_000_000_000,
            int8_ops_per_second: 394_000_000_000_000,
            fp8_ops_per_second: 0,
            int4_ops_per_second: 788_000_000_000_000,
            sparse_core: None,
        },
        C::TpuV5p => TpuInfo {
            chip_version,
            generation: 5,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_LT_6,
            num_mxus: 4,
            num_accumulators: 0,
            vmem_capacity_bytes: 64 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 103_000_000_000 / cores,
            mem_bw_bytes_per_second: 2_460_000_000_000 / cores,
            bf16_ops_per_second: 459_000_000_000_000 / cores,
            int8_ops_per_second: 918_000_000_000_000 / cores,
            fp8_ops_per_second: 0,
            int4_ops_per_second: 1_840_000_000_000_000 / cores,
            sparse_core: Some(sparse(4, 16, 8, 512 * 1024, 32)),
        },
        C::TpuV6e => TpuInfo {
            chip_version,
            generation: 6,
            num_cores,
            num_lanes: NUM_LANES,
            num_sublanes: NUM_SUBLANES,
            mxu_column_size: MXU_COLUMN_SIZE_GEN_GE_6,
            num_mxus: 2,
            num_accumulators: 0,
            vmem_capacity_bytes: 128 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 34_400_000_000,
            mem_bw_bytes_per_second: 1_640_000_000_000,
            bf16_ops_per_second: 920_000_000_000_000,
            int8_ops_per_second: 1_840_000_000_000_000,
            fp8_ops_per_second: 920_000_000_000_000,
            int4_ops_per_second: 3_680_000_000_000_000,
            sparse_core: Some(sparse(2, 16, 8, 256 * 1024, 32)),
        },
        C::Tpu7 | C::Tpu7x => TpuInfo {
            chip_version,
            generation: 7,
            num_cores,
            num_lanes: 128,
            num_sublanes: 8,
            mxu_column_size: 256,
            num_mxus: 2,
            num_accumulators: 128,
            vmem_capacity_bytes: 64 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 206_000_000_000 / cores,
            mem_bw_bytes_per_second: 7_400_000_000_000 / cores,
            bf16_ops_per_second: 2_310_000_000_000_000 / cores,
            int8_ops_per_second: 0,
            fp8_ops_per_second: 4_600_000_000_000_000 / cores,
            int4_ops_per_second: 0,
            sparse_core: Some(sparse(2, 16, 16, 512 * 1024, 32)),
        },
        C::Tpu8i => TpuInfo {
            chip_version,
            generation: 8,
            num_cores,
            num_lanes: 128,
            num_sublanes: 8,
            mxu_column_size: 256,
            num_mxus: 2,
            num_accumulators: 256,
            vmem_capacity_bytes: 192 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 309_000_000_000 / cores,
            mem_bw_bytes_per_second: 8_600_000_000_000 / cores,
            bf16_ops_per_second: 1_101_000_000_000_000 / cores,
            int8_ops_per_second: 0,
            fp8_ops_per_second: 8_808_000_000_000_000 / cores,
            int4_ops_per_second: 0,
            sparse_core: Some(sparse(1, 4, 16, 512 * 1024, 64)),
        },
        C::Tpu8t => TpuInfo {
            chip_version,
            generation: 8,
            num_cores,
            num_lanes: 128,
            num_sublanes: 16,
            mxu_column_size: 256,
            num_mxus: 2,
            num_accumulators: 256,
            vmem_capacity_bytes: 128 * 1024 * 1024,
            cmem_capacity_bytes: 0,
            smem_capacity_bytes: 1024 * 1024,
            hbm_capacity_bytes: 231_000_000_000 / cores,
            mem_bw_bytes_per_second: 6_400_000_000_000 / cores,
            bf16_ops_per_second: 996_100_000_000_000 / cores,
            int8_ops_per_second: 996_100_000_000_000 / cores,
            fp8_ops_per_second: 5_976_900_000_000_000 / cores,
            int4_ops_per_second: 11_953_800_000_000_000 / cores,
            sparse_core: Some(sparse(2, 16, 16, 256 * 1024, 64)),
        },
    };
    Ok(info)
}

/// Source `get_tpu_info_for_chip` without an implicit device runtime.
pub fn get_tpu_info_for_chip(
    chip_version: ChipVersion,
    num_tensor_cores_per_logical_device: usize,
) -> Result<TpuInfo, crate::_src::core::CoreIrError> {
    if (!chip_version.supports_megacore()
        && chip_version.num_physical_tensor_cores_per_chip() == 2
        || chip_version.is_lite()
        || matches!(
            chip_version,
            ChipVersion::Tpu7 | ChipVersion::Tpu7x | ChipVersion::Tpu8i | ChipVersion::Tpu8t
        ))
        && num_tensor_cores_per_logical_device != 1
    {
        return Err(value_error(format!(
            "Lite chips, single core chips, and dual-core chips that do not support Megacore must have num_tensor_cores_per_logical_device=1, but got {num_tensor_cores_per_logical_device}."
        )));
    }
    tpu_info_impl(chip_version, num_tensor_cores_per_logical_device)
}

impl TpuInfo {
    /// Source `is_megacore`.
    pub fn is_megacore(&self) -> bool {
        self.num_cores > 1
    }

    /// Source `get_sublane_tiling`.
    pub fn get_sublane_tiling(
        &self,
        dtype: crate::_src::dtypes::DType,
    ) -> Result<usize, crate::_src::core::CoreIrError> {
        let bitwidth = usize::from(
            crate::_src::dtypes::itemsize_bits(dtype)
                .map_err(|err| value_error(err.to_string()))?,
        );
        if self.generation < 7 {
            if bitwidth == 16 || bitwidth == 32 {
                return Ok(self.num_sublanes);
            }
            return Ok(self.num_sublanes * (32 / bitwidth));
        }
        if self.generation == 7 || self.generation == 8 {
            return Ok(self.num_sublanes * (32 / bitwidth));
        }
        Err(crate::_src::core::CoreIrError::Source(
            crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::NotImplementedError,
                "TPU generation is not supported",
            ),
        ))
    }

    /// Source `is_matmul_supported`: native matmul support without casting.
    pub fn is_matmul_supported(
        &self,
        lhs_dtype: crate::_src::dtypes::DType,
        rhs_dtype: crate::_src::dtypes::DType,
    ) -> bool {
        use crate::_src::dtypes::DType as D;
        use ChipVersion as C;
        let lhs = lhs_dtype;
        let rhs = rhs_dtype;
        match self.chip_version {
            C::TpuV2 | C::TpuV3 => lhs == D::Float32 && rhs == D::Float32,
            C::TpuV4i | C::TpuV4 => {
                matches!(lhs, D::Float32 | D::Bfloat16)
                    && matches!(rhs, D::Float32 | D::Bfloat16 | D::Int8)
            }
            C::TpuV5e | C::TpuV5p | C::TpuV6e => {
                let float_like =
                    |dtype: D| matches!(dtype, D::Float32 | D::Bfloat16 | D::Float8E5M2 | D::Float8E4M3B11Fnuz);
                let int8_like = |dtype: D| matches!(dtype, D::Uint8 | D::Int8);
                let int4_like = |dtype: D| matches!(dtype, D::Uint4 | D::Int4);
                (float_like(lhs) && float_like(rhs))
                    || (int8_like(lhs) && int8_like(rhs))
                    || (int4_like(lhs) && int4_like(rhs))
            }
            C::Tpu7 | C::Tpu7x => {
                let float_like =
                    |dtype: D| matches!(dtype, D::Float32 | D::Bfloat16);
                let fp8_like = |dtype: D| matches!(dtype, D::Float8E5M2 | D::Float8E4M3Fn);
                (float_like(lhs)
                    && (float_like(rhs) || matches!(rhs, D::Float8E5M2 | D::Float8E4M3Fn)))
                    || (fp8_like(lhs) && fp8_like(rhs))
            }
            C::Tpu8i => {
                let float_like =
                    |dtype: D| matches!(dtype, D::Float32 | D::Bfloat16);
                (float_like(lhs)
                    && (float_like(rhs)
                        || matches!(rhs, D::Float8E5M2 | D::Float8E4M3Fn | D::Uint4 | D::Int4)))
                    || (matches!(lhs, D::Float8E5M2 | D::Float8E4M3Fn)
                        && matches!(rhs, D::Float8E5M2 | D::Float8E4M3Fn | D::Uint4 | D::Int4))
            }
            C::Tpu8t => {
                let float_like =
                    |dtype: D| matches!(dtype, D::Float32 | D::Bfloat16);
                (float_like(lhs) && (float_like(rhs) || rhs == D::Int4))
                    || (matches!(lhs, D::Float32 | D::Bfloat16 | D::Float8E5M2 | D::Float8E4M3Fn)
                        && matches!(rhs, D::Float8E5M2 | D::Float8E4M3Fn | D::Int4))
            }
        }
    }
}

/// Source `_get_tiling_factor`.
pub fn get_tiling_factor(src: usize, max_tiling: usize, packing: usize, tpu_generation: u32) -> usize {
    let mut tiling = (1 + usize::from(tpu_generation < 4)) * packing;
    while tiling < src.min(max_tiling) {
        tiling *= 2;
    }
    tiling
}

/// Source `infer_tiling`: layout tiling for the minormost dimensions.
pub fn infer_tiling(
    shape: &[usize],
    dtype: Option<crate::_src::dtypes::DType>,
    tiling: Option<Tiling>,
    tpu_generation: u32,
) -> Result<Vec<Option<usize>>, crate::_src::core::CoreIrError> {
    use crate::_src::dtypes::{DType, itemsize_bits};
    let Some(dtype) = dtype else {
        return Ok(vec![None; shape.len()]);
    };
    let packing = if dtype == DType::Int4 {
        8
    } else {
        let bitwidth = usize::from(
            itemsize_bits(dtype).map_err(|err| value_error(err.to_string()))?,
        );
        4 / (bitwidth / 8).max(1)
    };
    let tiling = tiling.unwrap_or(Tiling::Compact);
    let tiling_shape = tiling.shape(None);
    let tiling_rank = tiling_shape.len();
    if shape.len() == 1 && tiling == Tiling::Compact {
        let lane_count = tiling_shape[1];
        return Ok(vec![Some(
            (1 + usize::from(tpu_generation < 4)) * packing * lane_count,
        )]);
    }
    if shape.len() < tiling_rank {
        return Err(value_error(format!(
            "Shape must have at least {tiling_rank} dimensions: shape={shape:?}"
        )));
    }
    let leading = shape.len() - tiling_rank;
    let final_dims = &shape[leading..];
    let mut out = vec![Some(1); leading];
    match tiling {
        Tiling::Compact => {
            let second_minor = final_dims[0];
            let factor = get_tiling_factor(second_minor, tiling_shape[0], packing, tpu_generation);
            out.push(Some(factor));
            out.push(Some(tiling_shape[1]));
        }
        Tiling::SparseCore => {
            let tile_size = tiling_shape[0];
            out.push(Some(tile_size * packing));
        }
    }
    Ok(out)
}
