//! Port of `jax/_src/random/stateful_rng.py`.
use super::prng::PrngKey;

#[derive(Debug, Clone)]
pub struct StatefulRng {
    key: PrngKey,
}

impl StatefulRng {
    pub fn new(seed: u64) -> Self {
        Self {
            key: PrngKey::from_seed(seed),
        }
    }

    pub fn next_key(&mut self) -> PrngKey {
        let pair = self.key.split(2);
        self.key = pair[0];
        pair[1]
    }
}
