//! Port of core cases from `jax/tests/overlap_test.py`.
use jax::experimental::overlap::{is_overlap_enabled, with_overlap};

#[test]
fn overlap_guard_restores_previous_state() {
    assert!(!is_overlap_enabled());
    {
        let _g = with_overlap(true);
        assert!(is_overlap_enabled());
    }
    assert!(!is_overlap_enabled());
}
