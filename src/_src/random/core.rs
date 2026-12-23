//! Frontend contracts for `jax/_src/random/core.py`.
//!
//! Samplers already translated at the public boundary are re-exported here;
//! the small `PrngKey` helpers remain for internal callers that consume raw
//! threefry keys.

pub use crate::random::core::{
    beta, bits, cauchy, choice, dirichlet, exponential, gamma, gumbel, key_data, laplace,
    logistic, maxwell, multivariate_normal, normal, pareto, permutation, poisson, rademacher,
    randint, shuffle, t, truncated_normal, uniform, wrap_key_data,
};
pub use crate::random::core::bernoulli;

use super::prng::PrngKey;
use super::threefry2x32::threefry_2x32;

/// Generates `n` uniform `f64` samples in `[minval, maxval)`.
pub fn uniform_f64(key: PrngKey, n: usize, minval: f64, maxval: f64) -> Vec<f64> {
    let scale = (maxval - minval) / (u32::MAX as f64 + 1.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let pair = threefry_2x32(key.0, [0, (i / 2) as u32]);
        let bits = pair[i % 2];
        out.push(minval + (bits as f64) * scale);
    }
    out
}

/// Generates `n` Bernoulli booleans with probability `p`.
pub fn bernoulli_f64(key: PrngKey, n: usize, p: f64) -> Vec<bool> {
    uniform_f64(key, n, 0.0, 1.0)
        .into_iter()
        .map(|u| u < p)
        .collect()
}
