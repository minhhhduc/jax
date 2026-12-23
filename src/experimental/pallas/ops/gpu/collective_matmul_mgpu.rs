//! Source translation of `jax/experimental/pallas/ops/gpu/collective_matmul_mgpu.py`
//! (`is_nvshmem_used` and `all_gather_lhs_matmul` validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
pub use super::hopper_matmul_mgpu::{MatmulDimension, TuningConfig};

pub const KERNEL_NAME: &str = "collective_matmul_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

pub fn is_nvshmem_used() -> bool {
    std::env::var("XLA_FLAGS")
        .map(|v| v.contains("--xla_gpu_experimental_enable_nvshmem"))
        .unwrap_or(false)
}

pub fn min_kernel_time(kernels_ms: &[(&str, f64)]) -> Result<f64, CoreIrError> {
    kernels_ms
        .iter()
        .map(|(_, milliseconds)| *milliseconds)
        .reduce(f64::min)
        .ok_or_else(|| value_error("no kernel timings were provided"))
}

/// Validates `all_gather_lhs_matmul` inputs and tuning config.
pub fn validate_all_gather_lhs_matmul(
    lhs_shape: (usize, usize),
    rhs_shape: (usize, usize),
    lhs_dtype: DType,
    rhs_dtype: DType,
    out_dtype: DType,
    num_devices: usize,
    process_count: usize,
    local_device_count: usize,
    axis_size: usize,
    config: &TuningConfig,
) -> Result<usize, CoreIrError> {
    if num_devices != process_count && num_devices != local_device_count {
        return Err(value_error(
            "Kernel requires either 1 process per single GPU or 1 process per all GPUs.",
        ));
    }
    if axis_size != num_devices {
        return Err(value_error(
            "The kernel can only work over all devices in a Mesh.",
        ));
    }
    if !matches!(out_dtype, DType::Float16 | DType::Bfloat16) {
        return Err(not_implemented(format!(
            "Only f16 and bf16 are supported, got dtype={out_dtype:?}"
        )));
    }
    if config.cluster_dimension.is_some() {
        return Err(not_implemented(
            "Cluster dimension must be None for all-gather matmuls.",
        ));
    }
    if config.tile_m == 0 || config.tile_n == 0 || config.tile_k == 0 {
        return Err(value_error("tile_m, tile_n, and tile_k must be positive"));
    }
    let (_, k) = lhs_shape;
    let (k2, _) = rhs_shape;
    if k != k2 {
        return Err(value_error(format!(
            "lhs and rhs must have the same contraction size, got {k} and {k2}."
        )));
    }
    if lhs_dtype != rhs_dtype {
        return Err(value_error(format!(
            "lhs and rhs must have the same element type, got {lhs_dtype:?} and {rhs_dtype:?}."
        )));
    }
    if config.max_concurrent_steps < 2 {
        return Err(value_error("max_concurrent_steps must be >= 2"));
    }
    // Match Python's `config.epi_tile_* or tile_*` fallback for zero values.
    let epi_tile_n = config.epi_tile_n.filter(|&value| value != 0).unwrap_or(config.tile_n);
    let epi_tile_m = config.epi_tile_m.filter(|&value| value != 0).unwrap_or(config.tile_m);
    if epi_tile_n == 0 || !config.tile_n.is_multiple_of(epi_tile_n) {
        return Err(value_error(format!(
            "tile_n={} must be divisible by epi_tile_n={epi_tile_n}",
            config.tile_n
        )));
    }
    if epi_tile_m == 0 || !config.tile_m.is_multiple_of(epi_tile_m) {
        return Err(value_error(format!(
            "tile_m={} must be divisible by epi_tile_m={epi_tile_m}",
            config.tile_m
        )));
    }
    Ok(config.tile_m * (1 + usize::from(config.wg_dimension == MatmulDimension::M)))
}
