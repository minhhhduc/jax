//! Port of `jax/experimental/multihost_utils.py` (process identity helpers).

use crate::_src::distributed::current_state;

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
