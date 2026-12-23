//! Port of `jax/_src/hypothesis_test_util.py` (deterministic test config metadata).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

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
            max_examples: DEFAULT_MAX_EXAMPLES,
            seed: 0,
        }
    }
}

/// Return the deterministic profile's example limit or the interactive limit.
pub fn profile_max_examples(profile: HypothesisProfile, max_examples: usize) -> usize {
    match profile {
        HypothesisProfile::Deterministic => max_examples,
        HypothesisProfile::Interactive => 1,
    }
}

/// Build the source test profile without requiring the Hypothesis runtime.
pub fn setup_hypothesis(
    profile: &str,
    max_examples: usize,
) -> Result<PropertyTestConfig, SourceError> {
    let profile = HypothesisProfile::parse(profile)?;
    Ok(PropertyTestConfig {
        max_examples: profile_max_examples(profile, max_examples),
        seed: 0,
    })
}

/// Stable shard assignment for a rendered Hypothesis example.
pub fn hypothesis_inner_test_shard(example_repr: &str, total_shards: usize) -> Result<usize, SourceError> {
    if total_shards == 0 {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "total_shards must be positive",
        ));
    }
    let mut hasher = DefaultHasher::new();
    example_repr.hash(&mut hasher);
    Ok((hasher.finish() as usize) % total_shards)
}

/// Whether an installed Hypothesis version has the thread-safety fix.
pub fn hypothesis_is_thread_safe(version: &str) -> bool {
    let version = version
        .split('.')
        .take(3)
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect::<Vec<_>>();
    version.as_slice() >= &[6, 136, 9]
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
        let total = self.process_shards.checked_mul(self.thread_shards).ok_or_else(|| {
            SourceError::new(SourceErrorClass::OverflowError, "shard count overflows usize")
        })?;
        let index = self
            .process_index
            .checked_mul(self.thread_shards)
            .and_then(|value| value.checked_add(self.thread_index))
            .ok_or_else(|| SourceError::new(SourceErrorClass::OverflowError, "shard index overflows usize"))?;
        Ok((index, total))
    }
}
