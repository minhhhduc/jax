//! Port of core cases from `jax/tests/distributed_test.py`.
use jax::_src::distributed::{current_state, initialize, is_initialized, shutdown};

#[test]
fn distributed_lifecycle_single_and_multi() {
    shutdown();
    assert!(!is_initialized());
    assert!(initialize(None, 0, 0).is_err());
    assert!(initialize(None, 2, 2).is_err());
    assert!(initialize(Some("127.0.0.1:4321".into()), 2, 1).is_ok());
    assert!(is_initialized());
    assert_eq!(current_state().unwrap().process_id, 1);
    assert!(initialize(None, 2, 0).is_err());
    shutdown();
    assert!(!is_initialized());
}
