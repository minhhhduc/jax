//! Port of `jax/tests/distributed_initialize_test.py`.

use jax::_src::distributed::{current_state, initialize, is_initialized, shutdown};

#[test]
fn distributed_initialize_and_shutdown_lifecycle() {
    shutdown();
    assert!(!is_initialized());
    initialize(Some("127.0.0.1:12345".to_string()), 1, 0).unwrap();
    assert!(is_initialized());
    let state = current_state().unwrap();
    assert_eq!(state.num_processes, 1);
    assert_eq!(state.process_id, 0);
    shutdown();
    assert!(!is_initialized());
}
