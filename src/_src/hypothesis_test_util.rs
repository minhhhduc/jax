//! Port of `jax/_src/hypothesis_test_util.py` (deterministic test config metadata).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertyTestConfig {
    pub max_examples: usize,
    pub seed: u64,
}

impl Default for PropertyTestConfig {
    fn default() -> Self {
        Self {
            max_examples: 50,
            seed: 0,
        }
    }
}
