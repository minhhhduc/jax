//! Port of `jax/_src/hypothesis_test_util.py` (deterministic test config metadata).

use crate::_src::core::{SourceError, SourceErrorClass};

pub const DEFAULT_MAX_EXAMPLES: usize = 30;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HypothesisProfile {
    Deterministic,
    Interactive,
}

impl HypothesisProfile {
    pub fn parse(value: &str) -> Result<Self, SourceError> {
        match value {
            "deterministic" => Ok(Self::Deterministic),
            "interactive" => Ok(Self::Interactive),
            _ => Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "invalid hypothesis_profile {value}, expected deterministic or interactive"
                ),
            )),
        }
    }
}

/// Process/thread shard arithmetic used by the Hypothesis test loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HypothesisShard {
    pub process_index: usize,
    pub process_shards: usize,
    pub thread_index: usize,
    pub thread_shards: usize,
}

impl HypothesisShard {
    pub fn global_index(self) -> Result<(usize, usize), SourceError> {
        if self.process_shards == 0 || self.thread_shards == 0 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "shard counts must be positive",
            ));
        }
        if self.process_index >= self.process_shards || self.thread_index >= self.thread_shards {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "shard index is outside its shard count",
            ));
        }
        let total = self.process_shards * self.thread_shards;
        Ok((self.process_index * self.thread_shards + self.thread_index, total))
    }
}
