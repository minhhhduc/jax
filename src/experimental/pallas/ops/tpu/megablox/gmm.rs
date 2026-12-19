//! Source translation of `jax/experimental/pallas/ops/tpu/megablox/gmm.py`
//! (grouped matrix multiplication backed by `faer` via `linalg_adapter::matmul`).

use crate::_src::linalg_adapter;

pub const KERNEL_NAME: &str = "gmm";

/// Grouped matrix multiplication: multiplies consecutive row groups of `lhs` (`m x k`)
/// by corresponding group matrices in `rhs` (`num_groups x k x n`).
pub fn gmm_f64(
    lhs: &[f64],
    k: usize,
    rhs: &[f64],
    n: usize,
    group_sizes: &[usize],
) -> Vec<f64> {
    let total_m: usize = group_sizes.iter().sum();
    let mut out = Vec::with_capacity(total_m * n);
    let mut row_offset = 0_usize;
    for (g, &gm) in group_sizes.iter().enumerate() {
        if gm == 0 {
            continue;
        }
        let lhs_slice = &lhs[row_offset * k..(row_offset + gm) * k];
        let rhs_slice = &rhs[g * k * n..(g + 1) * k * n];
        out.extend(linalg_adapter::matmul(lhs_slice, gm, k, rhs_slice, n));
        row_offset += gm;
    }
    out
}
