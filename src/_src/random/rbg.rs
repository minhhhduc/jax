//! Port of `jax/_src/random/rbg.py` (Philox-backed RBG sampling helpers).

pub use super::prng::PrngKey;
use super::philox4x32::philox_4x32;

/// Generates `n` uniform `f64` samples in `[minval, maxval)` using Philox-4x32-10.
pub fn rbg_uniform_f64(key: PrngKey, n: usize, minval: f64, maxval: f64) -> Vec<f64> {
    let span = maxval - minval;
    let mut out = Vec::with_capacity(n);
    let mut ctr = 0_u64;
    while out.len() < n {
        let block = philox_4x32(key.0, [ctr as u32, (ctr >> 32) as u32, 0, 0]);
        for pair in block.chunks_exact(2) {
            if out.len() >= n {
                break;
            }
            let bits = ((pair[0] as u64) << 32) | (pair[1] as u64);
            let unit = (bits >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
            out.push(minval + unit * span);
        }
        ctr = ctr.wrapping_add(1);
    }
    out
}
