//! Port of core cases from `jax/tests/multihost_utils_test.py`.
use jax::experimental::multihost_utils::{is_primary_process, process_count, process_index};

#[test]
fn multihost_defaults_single_process() {
    assert!(is_primary_process());
    assert_eq!(process_index(), 0);
    assert_eq!(process_count(), 1);
}
