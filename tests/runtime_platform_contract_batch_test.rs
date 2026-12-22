use jax::_src::cloud_tpu_init::{
    cloud_tpu_init, is_libtpu_at_least, is_libtpu_version_at_least, jax_force_tpu_init,
};
use jax::_src::distributed::{
    DistributedInitOptions, current_state, initialize_with_options, shutdown,
};
use jax::_src::error_check::{error_checking_context, raise_if_error, set_error_if};
use jax::_src::gpu_info::{
    GpuVersion, get_device_kind, get_device_platform, get_gpu_info_from_version, is_gpu_device,
};

#[test]
fn platform_contracts_preserve_native_boundary_metadata() {
    assert_eq!(get_device_kind(), "cpu");
    assert_eq!(get_device_platform(), "cpu");
    assert!(!is_gpu_device());
    assert_eq!(get_gpu_info_from_version(GpuVersion::A100).compute_capability, 80);
    assert!(is_libtpu_version_at_least("0.1.2rc3", "0.1.2").unwrap());
    assert!(is_libtpu_at_least("0.0").unwrap());
    cloud_tpu_init();
    let _ = jax_force_tpu_init();
}

#[test]
fn distributed_and_error_state_contracts_restore_frontend_state() {
    shutdown();
    initialize_with_options(DistributedInitOptions {
        coordinator_address: Some("127.0.0.1:1234".into()),
        num_processes: Some(2),
        process_id: Some(1),
        local_device_ids: vec![3],
        partition_index: Some(4),
        ..DistributedInitOptions::default()
    })
    .unwrap();
    let state = current_state().unwrap();
    assert_eq!(state.local_device_ids, [3]);
    assert_eq!(state.partition_index, Some(4));
    shutdown();

    {
        let _context = error_checking_context();
        set_error_if(false, "ignored");
        assert!(raise_if_error().is_ok());
        set_error_if(true, "bad predicate");
        assert_eq!(raise_if_error().unwrap_err().message, "bad predicate");
    }
    assert!(raise_if_error().is_ok());
}
