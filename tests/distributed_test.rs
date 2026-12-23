//! Port of core cases from `jax/tests/distributed_test.py`.
use jax::_src::distributed::{
    current_state, initialize, initialize_with_options, is_initialized, shutdown,
    DistributedInitOptions,
};

#[test]
fn distributed_lifecycle_single_and_multi() {
    shutdown();
    assert!(!is_initialized());
    assert_eq!(
        initialize_with_options(DistributedInitOptions::default()).unwrap_err(),
        "Number of processes must be defined."
    );
    assert!(initialize(None, 0, 0).is_err());
    assert!(initialize(None, 2, 2).is_err());
    assert!(initialize(Some("127.0.0.1:4321".into()), 2, 1).is_ok());
    assert!(is_initialized());
    assert_eq!(current_state().unwrap().process_id, 1);
    assert!(initialize(None, 2, 0).is_err());
    shutdown();
    assert!(!is_initialized());

    initialize_with_options(DistributedInitOptions {
        coordinator_address: Some("127.0.0.1:4321".into()),
        num_processes: Some(4),
        process_id: Some(2),
        local_device_ids: vec![1, 3],
        coordinator_bind_address: Some("0.0.0.0".into()),
        partition_index: Some(1),
    })
    .unwrap();
    let state = current_state().unwrap();
    assert_eq!(state.num_processes, 4);
    assert_eq!(state.process_id, 2);
    assert_eq!(state.local_device_ids, [1, 3]);
    assert_eq!(state.partition_index, Some(1));
    assert_eq!(state.coordinator_bind_address.as_deref(), Some("0.0.0.0"));
    shutdown();
}
