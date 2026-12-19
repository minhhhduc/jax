//! Source translation of `jax/experimental/pallas/ops/tpu/megablox/ops.py`
//! (GMM forward/backward custom VJP metadata and residual specs).

use super::gmm::gmm_f64;

pub const KERNEL_NAME: &str = "ops";

/// Non-differentiable argument indices matching `jax.custom_vjp(backend.gmm, nondiff_argnums=(3, 4, 7, 8))`.
pub const GMM_NONDIFF_ARGNUMS: [usize; 4] = [3, 4, 7, 8];

/// Default GMM tiling `(128, 128, 128)`.
pub const DEFAULT_TILING: (usize, usize, usize) = (128, 128, 128);

/// Forward pass wrapper returning output and `num_actual_groups` residual.
pub fn gmm_fwd_f64(
    lhs: &[f64],
    k: usize,
    rhs: &[f64],
    n: usize,
    group_sizes: &[usize],
) -> (Vec<f64>, usize) {
    let out = gmm_f64(lhs, k, rhs, n, group_sizes);
    (out, group_sizes.len())
}
