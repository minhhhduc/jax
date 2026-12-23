//! Source translation of `jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py`
//! (`MatmulDimension`, `TuningConfig`, tile/shape validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "hopper_matmul_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum MatmulDimension {
    M = 0,
    N = 1,
}

impl std::fmt::Display for MatmulDimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::M => f.write_str("M"),
            Self::N => f.write_str("N"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub max_concurrent_steps: usize,
    pub epi_tile_n: Option<usize>,
    pub epi_tile_m: Option<usize>,
    pub grid_minor_dim: MatmulDimension,
    pub grid_tile_width: usize,
    pub wg_dimension: MatmulDimension,
    pub cluster_dimension: Option<MatmulDimension>,
}

impl Default for TuningConfig {
    fn default() -> Self {
        Self {
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            max_concurrent_steps: 2,
            epi_tile_n: Some(64),
            epi_tile_m: Some(64),
            grid_minor_dim: MatmulDimension::N,
            grid_tile_width: 1,
            wg_dimension: MatmulDimension::N,
            cluster_dimension: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelTilePlan {
    pub cta_tile_m: usize,
    pub cta_tile_n: usize,
    pub cluster_tile_m: usize,
    pub cluster_tile_n: usize,
    pub m_iters: usize,
    pub n_iters: usize,
    pub k_iters: usize,
    pub epi_tile_m: usize,
    pub epi_tile_n: usize,
    pub num_out_slots: usize,
}

pub fn resolve_num_sms(
    abstract_num_cores: Option<usize>,
    default_core_count: usize,
) -> Result<usize, CoreIrError> {
    let num_sms = abstract_num_cores.unwrap_or(default_core_count);
    if num_sms == 0 {
        return Err(value_error("device must expose at least one core"));
    }
    Ok(num_sms)
}

/// Validates Hopper matmul inputs against `config` and computes CTA/cluster tile counts.
pub fn validate_kernel_config(
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    a_dtype: DType,
    b_dtype: DType,
    c_dtype: Option<DType>,
    out_dtype: DType,
    config: &TuningConfig,
) -> Result<KernelTilePlan, CoreIrError> {
    if b_dtype != a_dtype {
        return Err(value_error(format!(
            "b_gmem.dtype ({b_dtype:?}) must match a_gmem.dtype ({a_dtype:?})"
        )));
    }
    if let Some(cd) = c_dtype {
        if cd != out_dtype {
            return Err(value_error(format!(
                "c_gmem.dtype ({cd:?}) must match out_gmem.dtype ({out_dtype:?})"
            )));
        }
    }
    let (m, k) = a_shape;
    let (k2, n) = b_shape;
    if k != k2 {
        return Err(value_error(format!("k ({k}) must equal k2 ({k2})")));
    }
    if config.tile_m == 0 || config.tile_n == 0 || config.tile_k == 0 {
        return Err(value_error("tile_m, tile_n, and tile_k must be positive"));
    }

    let cta_tile_m = config.tile_m * (1 + usize::from(config.wg_dimension == MatmulDimension::M));
    let cta_tile_n = config.tile_n * (1 + usize::from(config.wg_dimension == MatmulDimension::N));
    let cluster_tile_m =
        cta_tile_m * (1 + usize::from(config.cluster_dimension == Some(MatmulDimension::M)));
    let cluster_tile_n =
        cta_tile_n * (1 + usize::from(config.cluster_dimension == Some(MatmulDimension::N)));

    if cluster_tile_m == 0 || !m.is_multiple_of(cluster_tile_m) {
        return Err(value_error(format!(
            "m={m} must be divisible by {cluster_tile_m} for the given config"
        )));
    }
    if cluster_tile_n == 0 || !n.is_multiple_of(cluster_tile_n) {
        return Err(value_error(format!(
            "n={n} must be divisible by {cluster_tile_n} for the given config"
        )));
    }
    if config.tile_k == 0 || !k.is_multiple_of(config.tile_k) {
        return Err(value_error(format!(
            "k={k} must be divisible by tile_k={}",
            config.tile_k
        )));
    }

    // The source uses `config.epi_tile_* or tile_*`, so an explicit zero is
    // treated like an omitted epilogue tile.
    let epi_tile_m = config.epi_tile_m.filter(|&value| value != 0).unwrap_or(config.tile_m);
    let epi_tile_n = config.epi_tile_n.filter(|&value| value != 0).unwrap_or(config.tile_n);
    let denom = epi_tile_m.saturating_mul(epi_tile_n).max(1);
    let num_out_slots = 2.min((config.tile_m.saturating_mul(config.tile_n)) / denom);

    Ok(KernelTilePlan {
        cta_tile_m,
        cta_tile_n,
        cluster_tile_m,
        cluster_tile_n,
        m_iters: m / cluster_tile_m,
        n_iters: n / cluster_tile_n,
        k_iters: k / config.tile_k,
        epi_tile_m,
        epi_tile_n,
        num_out_slots,
    })
}
