use jaxlib::_jax::{ffi, guard_lib, transfer_guard_lib};

#[test]
fn ffi_contract_preserves_metadata_and_execution_context() {
    let buffer = ffi::Buffer::new("float32", vec![2, 3], true);
    assert_eq!(buffer.dtype(), "float32");
    assert_eq!(buffer.shape(), [2, 3]);
    assert_eq!(buffer.ndim(), 2);
    assert!(buffer.writeable());

    let context = ffi::ExecutionContext::new(ffi::ExecutionStage::Execute, 7, 2);
    assert_eq!(context.stage(), ffi::ExecutionStage::Execute);
    assert_eq!(context.stream(), 7);
    assert_eq!(context.device_ordinal(), 2);
}

#[test]
fn guard_contract_keeps_global_and_thread_local_state_separate() {
    let global = guard_lib::global_state();
    global.set_host_to_device(Some(guard_lib::TransferGuardLevel::Log));
    global.set_explicit_device_put(true);
    assert_eq!(
        global.host_to_device(),
        Some(guard_lib::TransferGuardLevel::Log)
    );
    assert!(global.explicit_device_put());

    let thread = guard_lib::thread_local_state();
    assert_eq!(thread.host_to_device(), None);
    thread.set_device_to_host(Some(guard_lib::TransferGuardLevel::Disallow));
    assert_eq!(
        thread.device_to_host(),
        Some(guard_lib::TransferGuardLevel::Disallow)
    );
}

#[test]
fn transfer_guard_facade_reuses_guard_state_and_log_sink_contract() {
    let state = transfer_guard_lib::global_state();
    state.set_device_to_device(Some(transfer_guard_lib::TransferGuardLevel::LogExplicit));
    assert_eq!(
        state.device_to_device(),
        Some(transfer_guard_lib::TransferGuardLevel::LogExplicit)
    );
    assert!(
        transfer_guard_lib::TestingScopedLogSink::new()
            .logs()
            .is_empty()
    );
}
