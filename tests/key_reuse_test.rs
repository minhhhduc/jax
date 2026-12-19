//! Port of core cases from `jax/tests/key_reuse_test.py`.
use jax::experimental::key_reuse::KeyReuseTracker;

#[test]
fn key_reuse_detects_double_consumption() {
    let mut tracker = KeyReuseTracker::new();
    assert!(tracker.consume(0).is_ok());
    assert!(tracker.consume(0).is_err());
    assert!(tracker.consume(1).is_ok());
}
