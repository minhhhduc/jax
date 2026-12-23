//! Port of `jax/experimental/sparse/random.py` (random sparse matrix generator).

use super::CSR;
use crate::_src::core::CoreIrError;
use crate::_src::random::core::uniform_f64;
use crate::_src::random::prng::PrngKey;

/// Generates a random `CSR` matrix of `shape` with entries kept when `u < density`.
pub fn random_csr(key: PrngKey, shape: [usize; 2], density: f64) -> Result<CSR, CoreIrError> {
    let n = shape[0] * shape[1];
    let u = uniform_f64(key, n, 0.0, 1.0);
    let dense: Vec<f64> = u
        .into_iter()
        .map(|v| if v < density { v } else { 0.0 })
        .collect();
    CSR::fromdense(&dense, shape)
}
