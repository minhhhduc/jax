//! Port of `jax/experimental/multihost_utils.py` (single/multi-process sync helpers).

use crate::_src::distributed::current_state;

/// Returns whether the current process is process 0.
pub fn is_primary_process() -> bool {
    current_state().map_or(true, |s| s.process_id == 0)
}
