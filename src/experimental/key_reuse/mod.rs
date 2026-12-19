//! Port of `jax/experimental/key_reuse` (static PRNG key reuse tracker).

use std::collections::BTreeSet;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Tracks consumed PRNG key IDs and reports duplicate use as a `ValueError`.
#[derive(Clone, Debug, Default)]
pub struct KeyReuseTracker {
    consumed: BTreeSet<u64>,
}

impl KeyReuseTracker {
    /// Create an empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark `key_id` as consumed; returns an error if it was already consumed.
    pub fn consume(&mut self, key_id: u64) -> Result<(), CoreIrError> {
        if !self.consumed.insert(key_id) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("PRNG key {key_id} was already consumed (key reuse detected)"),
            )));
        }
        Ok(())
    }

    /// Check whether `key_id` has already been consumed.
    pub fn is_consumed(&self, key_id: u64) -> bool {
        self.consumed.contains(&key_id)
    }

    /// Number of consumed keys recorded so far.
    pub fn consumed_count(&self) -> usize {
        self.consumed.len()
    }
}

pub mod _core;
