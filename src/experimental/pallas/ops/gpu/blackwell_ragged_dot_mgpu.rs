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
