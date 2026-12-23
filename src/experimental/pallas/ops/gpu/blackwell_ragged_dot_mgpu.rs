//! Source translation of `jax/experimental/pallas/ops/gpu/blackwell_ragged_dot_mgpu.py`
//! (`TuningConfig` and `do_matmul` tile planning).

use super::blackwell_matmul_mgpu::MatmulDimension;

pub const KERNEL_NAME: &str = "blackwell_ragged_dot_mgpu";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub max_concurrent_steps: usize,
    pub collective: bool,
    pub grid_tile_width: usize,
    pub grid_minor_dim: MatmulDimension,
    pub epilogue_tile_n: usize,
}

impl TuningConfig {
    pub fn validate(&self) -> Result<(), crate::_src::core::CoreIrError> {
        use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
        if self.tile_m == 0 || self.tile_n == 0 || self.tile_k == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "tile_m, tile_n, and tile_k must be positive",
            )));
        }
        if self.max_concurrent_steps == 0
            || self.grid_tile_width == 0
            || self.epilogue_tile_n == 0
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "max_concurrent_steps, grid_tile_width, and epilogue_tile_n must be positive",
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlackwellRaggedTilePlan {
    pub block_tile_m: usize,
    pub block_tile_n: usize,
    pub tile_m: usize,
    pub tile_n: usize,
    pub m_iters: usize,
    pub n_iters: usize,
    pub k_iters: usize,
}

/// Validates the frontend shape/dtype/tile contract before native lowering.
pub fn validate_ragged_dot_kernel(
    a_shape: (usize, usize),
    b_shape: (usize, usize, usize),
    group_sizes_len: usize,
    a_dtype: crate::_src::dtypes::DType,
    b_dtype: crate::_src::dtypes::DType,
    config: &TuningConfig,
) -> Result<BlackwellRaggedTilePlan, crate::_src::core::CoreIrError> {
    config.validate()?;
    use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
    let value_error = |message: String| {
        CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
    };
    if a_dtype != b_dtype {
        return Err(value_error(format!(
            "Matmul LHS and RHS have incompatible dtypes {a_dtype:?} vs {b_dtype:?}"
        )));
    }
    let (m, k) = a_shape;
    let (num_groups, k2, n) = b_shape;
    if num_groups != group_sizes_len {
        return Err(value_error(
            "RHS and group_sizes have incompatible shapes.".to_owned(),
        ));
    }
    if k != k2 {
        return Err(value_error(format!(
            "Matmul LHS and RHS have incompatible shapes {a_shape:?} vs ({k2}, {n})"
        )));
    }
    let block_tile_m = config.tile_m;
    let block_tile_n = config.tile_n;
    let (tile_m, tile_n) = if config.collective {
        (block_tile_m.saturating_mul(2), block_tile_n.saturating_mul(2))
    } else {
        (block_tile_m, block_tile_n)
    };
    if config.epilogue_tile_n == 0 || tile_n % config.epilogue_tile_n != 0 {
        return Err(value_error(format!(
            "tile_n={tile_n} must be divisible by epilogue_tile_n={}",
            config.epilogue_tile_n
        )));
    }
    if tile_m == 0 || m % tile_m != 0 {
        return Err(value_error(format!("m={m} must be divisible by tile_m={tile_m}")));
    }
    if tile_n == 0 || n % tile_n != 0 {
        return Err(value_error(format!("n={n} must be divisible by tile_n={tile_n}")));
    }
    if config.tile_k == 0 || k % config.tile_k != 0 {
        return Err(value_error(format!(
            "k={k} must be divisible by tile_k={}",
            config.tile_k
        )));
    }
    Ok(BlackwellRaggedTilePlan {
        block_tile_m,
        block_tile_n,
        tile_m,
        tile_n,
        m_iters: m / tile_m,
        n_iters: n / tile_n,
        k_iters: k / config.tile_k,
    })
}

impl TuningConfig {
    pub fn effective_tiles(&self) -> (usize, usize) {
        if self.collective {
            (self.tile_m * 2, self.tile_n * 2)
        } else {
            (self.tile_m, self.tile_n)
        }
    }

    pub fn k_iters(&self, k: usize) -> usize {
        k / self.tile_k
    }
}

impl std::fmt::Display for TuningConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tile_m={}_tile_n={}_tile_k={}_max_concurrent_steps={}_collective={}_grid_tile_width={}_grid_minor_dim={:?}_epilogue_tile_n={}",
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.max_concurrent_steps,
            self.collective,
            self.grid_tile_width,
            self.grid_minor_dim,
            self.epilogue_tile_n
        )
    }
}
