//! Port of `jax/experimental/multihost_utils.py` (process identity helpers).

use crate::_src::distributed::current_state;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiHostContract {
    pub is_source: Option<bool>,
    pub tiled: bool,
    pub barrier_name: String,
    pub fail_message: String,
}

impl MultiHostContract {
    pub fn new(
        is_source: Option<bool>,
        tiled: bool,
        barrier_name: impl Into<String>,
        fail_message: impl Into<String>,
    ) -> Self {
        Self {
            is_source,
            tiled,
            barrier_name: barrier_name.into(),
            fail_message: fail_message.into(),
        }
    }
}

/// Returns whether the current process is process 0.
pub fn is_primary_process() -> bool {
    current_state().map_or(true, |s| s.process_id == 0)
}

/// Returns the current process index (0 when not initialized).
pub fn process_index() -> usize {
    current_state().map_or(0, |s| s.process_id)
}

/// Returns the total process count (1 when not initialized).
pub fn process_count() -> usize {
    current_state().map_or(1, |s| s.num_processes)
}

/// Single-host local fallback for `broadcast_one_to_all`.
pub fn broadcast_one_to_all_f64(data: &[f64]) -> Vec<f64> {
    data.to_vec()
}

/// Single-host local fallback for `process_allgather` (returns 1 copy per host).
pub fn process_allgather_f64(data: &[f64]) -> Vec<Vec<f64>> {
    vec![data.to_vec(); process_count().max(1)]
}
