//! Source translation of `jax/experimental/pallas/ops/gpu/blackwell_matmul_mgpu.py`
//! (`MatmulDimension`, `TuningConfig`, and `matmul_kernel` validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "blackwell_matmul_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum MatmulDimension {
    M = 0,
    N = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub max_concurrent_steps: usize,
    pub collective: bool,
    pub epilogue_tile_n: usize,
    pub grid_minor_dim: MatmulDimension,
    pub grid_tile_width: usize,
}

impl TuningConfig {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.tile_m == 0 || self.tile_n == 0 || self.tile_k == 0 {
            return Err(value_error("tile_m, tile_n, and tile_k must be positive"));
        }
        if self.max_concurrent_steps == 0 {
            return Err(value_error("max_concurrent_steps must be greater than zero"));
        }
        if self.epilogue_tile_n == 0 || self.grid_tile_width == 0 {
            return Err(value_error(
                "epilogue_tile_n and grid_tile_width must be positive",
            ));
        }
        Ok(())
    }
}

impl Default for TuningConfig {
    fn default() -> Self {
        Self {
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            max_concurrent_steps: 2,
            collective: false,
            epilogue_tile_n: 64,
            grid_minor_dim: MatmulDimension::N,
            grid_tile_width: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlackwellTilePlan {
    pub block_tile_m: usize,
    pub block_tile_n: usize,
    pub tile_m: usize,
    pub tile_n: usize,
    pub m_iters: usize,
    pub n_iters: usize,
    pub k_iters: usize,
}

/// Validates Blackwell matmul inputs against `config` and returns tile iteration counts.
pub fn validate_matmul_config(
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    a_dtype: DType,
    b_dtype: DType,
    config: &TuningConfig,
) -> Result<BlackwellTilePlan, CoreIrError> {
    config.validate()?;
    if a_dtype != b_dtype {
        return Err(value_error(format!(
            "Matmul LHS and RHS have incompatible dtypes {a_dtype:?} vs {b_dtype:?}"
        )));
    }
    let (m, k) = a_shape;
    let (k2, n) = b_shape;
    if k != k2 {
        return Err(value_error(format!(
            "Matmul LHS and RHS have incompatible shapes {a_shape:?} vs {b_shape:?}"
        )));
    }
    if config.epilogue_tile_n == 0 || !config.tile_n.is_multiple_of(config.epilogue_tile_n) {
        return Err(value_error(format!(
            "tile_n={} must be divisible by epilogue_tile_n={}",
            config.tile_n, config.epilogue_tile_n
        )));
    }
    let block_tile_m = config.tile_m;
    let block_tile_n = config.tile_n;
    let (tile_m, tile_n) = if config.collective {
        (block_tile_m * 2, block_tile_n * 2)
    } else {
        (block_tile_m, block_tile_n)
    };
    if tile_m == 0 || !m.is_multiple_of(tile_m) {
        return Err(value_error(format!("m={m} must be divisible by tile_m={tile_m}")));
    }
    if tile_n == 0 || !n.is_multiple_of(tile_n) {
        return Err(value_error(format!("n={n} must be divisible by tile_n={tile_n}")));
    }
    if config.tile_k == 0 || !k.is_multiple_of(config.tile_k) {
        return Err(value_error(format!(
            "k={k} must be divisible by tile_k={}",
            config.tile_k
        )));
    }
    Ok(BlackwellTilePlan {
        block_tile_m,
        block_tile_n,
        tile_m,
        tile_n,
        m_iters: m / tile_m,
        n_iters: n / tile_n,
        k_iters: k / config.tile_k,
    })
}
