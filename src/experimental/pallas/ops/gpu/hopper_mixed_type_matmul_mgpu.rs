//! Source translation of `jax/experimental/pallas/ops/gpu/hopper_mixed_type_matmul_mgpu.py`
//! (`mixed_matmul_kernel` dtype/shape/tile validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
pub use super::hopper_matmul_mgpu::{MatmulDimension, TuningConfig};

pub const KERNEL_NAME: &str = "hopper_mixed_type_matmul_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

/// Validates mixed-type Hopper matmul inputs and config.
pub fn validate_mixed_matmul(
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    a_dtype: DType,
    b_dtype: DType,
    config: &TuningConfig,
) -> Result<(usize, usize), CoreIrError> {
    if a_dtype == b_dtype {
        return Err(value_error(format!(
            "Mixed matmul LHS and RHS have the same dtype {a_dtype:?}. For such matrix multiplications, use the `hopper_matmul_mgpu` kernel instead."
        )));
    }
    match (a_dtype, b_dtype) {
        (DType::Int8, DType::Bfloat16) | (DType::Int8, DType::Float16) => {}
        _ => {
            return Err(not_implemented(format!(
                "Unbenchmarked dtype combination: a.dtype={a_dtype:?} and b.dtype={b_dtype:?}"
            )));
        }
    }
    let (_, k) = a_shape;
    let (k2, _) = b_shape;
    if k != k2 {
        return Err(value_error(format!(
            "Matmul LHS and RHS have incompatible shapes {a_shape:?} vs {b_shape:?}"
        )));
    }
    if config.tile_m == 0 || config.tile_n == 0 || config.tile_k == 0 {
        return Err(value_error("tile_m, tile_n, and tile_k must be positive"));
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
    let cta_tile_m = config.tile_m * (1 + usize::from(config.wg_dimension == MatmulDimension::M));
    let cta_tile_n = config.tile_n * (1 + usize::from(config.wg_dimension == MatmulDimension::N));
    Ok((cta_tile_m, cta_tile_n))
}

pub fn validate_mixed_matmul_output(
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    a_dtype: DType,
    b_dtype: DType,
    out_dtype: DType,
    config: &TuningConfig,
) -> Result<(usize, usize, DType), CoreIrError> {
    let (cta_m, cta_n) = validate_mixed_matmul(a_shape, b_shape, a_dtype, b_dtype, config)?;
    Ok((cta_m, cta_n, out_dtype))
}
