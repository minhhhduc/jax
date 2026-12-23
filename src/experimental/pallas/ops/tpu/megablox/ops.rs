//! Source translation of `jax/experimental/pallas/ops/tpu/megablox/ops.py`
//! (GMM forward/backward custom VJP metadata and residual specs).

use super::gmm::gmm_f64;

pub const KERNEL_NAME: &str = "ops";

/// Non-differentiable argument indices matching `jax.custom_vjp(backend.gmm, nondiff_argnums=(3, 4, 7, 8))`.
pub const GMM_NONDIFF_ARGNUMS: [usize; 4] = [3, 4, 7, 8];

/// Default GMM tiling `(128, 128, 128)`.
pub const DEFAULT_TILING: (usize, usize, usize) = (128, 128, 128);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GmmVjpResidual {
    pub group_offset: usize,
    pub num_actual_groups: usize,
    pub rhs_num_groups: usize,
}

/// Contract equivalent of `_gmm_fwd`'s residual tuple.
pub fn make_gmm_vjp_residual(group_offset: usize, rhs_num_groups: usize) -> GmmVjpResidual {
    GmmVjpResidual {
        group_offset,
        num_actual_groups: rhs_num_groups,
        rhs_num_groups,
    }
}

/// `_gmm_bwd` swaps the RHS gradient when the forward RHS was transposed.
pub const fn rhs_gradient_is_transposed(transpose_rhs: bool) -> bool {
    transpose_rhs
}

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
