//! Port of `jax/_src/random/core.py` (`uniform` and `bernoulli` helpers).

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
pub fn bernoulli(key: PrngKey, n: usize, p: f64) -> Vec<bool> {
    uniform_f64(key, n, 0.0, 1.0)
        .into_iter()
        .map(|u| u < p)
        .collect()
}
