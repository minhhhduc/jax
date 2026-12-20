//! Port of `jax/_src/random/prng.py` (PRNG key type, `split` and `fold_in`).

use super::threefry2x32::threefry_2x32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrngKey(pub [u32; 2]);

impl PrngKey {
    pub fn from_seed(seed: u64) -> Self {
        Self([(seed >> 32) as u32, seed as u32])
    }

    pub fn split(self, num: usize) -> Vec<Self> {
        (0..num)
            .map(|i| Self(threefry_2x32(self.0, [0, i as u32])))
            .collect()
    }

    /// Source `_threefry_fold_in`: `threefry_2x32(key, threefry_seed(data))`.
    ///
    /// `threefry_seed(data)` is `[data >> 32, data & 0xFFFFFFFF]`, so a scalar
    /// `u32` folds in as the counter `[0, data]`.
    pub fn fold_in(self, data: u32) -> Self {
        Self(threefry_2x32(self.0, [0, data]))
    }
}
