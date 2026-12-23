//! Port of `jax/tests/multiprocess_gpu_test.py`.

use jax::_src::distributed::{
    current_state, initialize_with_options, is_initialized, shutdown, DistributedInitOptions,
};

#[test]
fn multiprocess_gpu_frontend_options_match_source_contract() {
    shutdown();
    assert!(!is_initialized());
    assert_eq!(
        initialize_with_options(DistributedInitOptions::default()).unwrap_err(),
        "Number of processes must be defined."
    );

    initialize_with_options(DistributedInitOptions {
        coordinator_address: Some("127.0.0.1:4321".into()),
        num_processes: Some(4),
        process_id: Some(2),
        local_device_ids: vec![1, 3],
        coordinator_bind_address: Some("0.0.0.0:4321".into()),
        partition_index: Some(1),
    })
    .unwrap();
    let state = current_state().unwrap();
    assert_eq!(state.num_processes, 4);
    assert_eq!(state.process_id, 2);
    assert_eq!(state.local_device_ids, [1, 3]);
    assert_eq!(state.partition_index, Some(1));
    assert_eq!(state.coordinator_bind_address.as_deref(), Some("0.0.0.0:4321"));
    assert_eq!(
        initialize_with_options(DistributedInitOptions {
            num_processes: Some(1),
            process_id: Some(0),
            ..DistributedInitOptions::default()
        })
        .unwrap_err(),
        "jax.distributed.initialize() has already been called."
    );
    shutdown();
    assert!(!is_initialized());
}
