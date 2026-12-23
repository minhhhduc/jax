use jaxlib::_jax as root;

#[test]
fn jax_root_compile_device_and_debug_contracts_preserve_values() {
    let assignment = root::DeviceAssignment::create([2, 1], vec![0, 1]).unwrap();
    assert_eq!(assignment.replica_count(), 2);
    assert_eq!(assignment.computation_count(), 1);
    assert!(!assignment.serialize().is_empty());

    let mut options = root::CompileOptions::new();
    options.set_num_replicas(2);
    options.set_parameter_is_tupled_arguments(true);
    options.set_device_assignment(Some(assignment));
    assert_eq!(options.num_replicas(), 2);
    assert!(options.parameter_is_tupled_arguments());
    assert!(options.device_assignment().is_some());

    let mut debug = root::DebugOptions::new();
    debug.set_xla_dump_hlo_as_text(true);
    debug.set_xla_gpu_cuda_data_dir("/opt/cuda");
    assert!(debug.xla_dump_hlo_as_text());
    assert_eq!(debug.xla_gpu_cuda_data_dir(), "/opt/cuda");

    let client = root::Client::new("cpu", 2);
    let devices = root::DeviceList::new(client.devices());
    assert_eq!(client.device_count(), 2);
    assert!(devices.is_fully_addressable());
    assert_eq!(devices.len(), 2);
    assert_eq!(devices.default_memory_kind().as_deref(), Some("device"));
}

#[test]
fn jax_root_sharding_memory_traceback_and_cache_contracts_are_stable() {
    let client = root::Client::new("cpu", 1);
    let device = client.devices().pop().unwrap();
    let memory = device.default_memory();
    assert_eq!(memory.kind(), "device");
    assert_eq!(memory.addressable_by_devices().len(), 1);

    let layout = root::PjRtLayout::new(vec![1, 2, 3]);
    assert_eq!(layout.getstate(), vec![1, 2, 3]);
    assert_eq!(layout.xla_layout(), &[1, 2, 3]);

    let frame = root::Frame::new("test.rs", "run", 4, 5);
    let traceback = root::Traceback::new(vec![frame.clone()]);
    assert_eq!(traceback.frames(), vec![frame]);
    assert!(root::Traceback::get_traceback().is_none());

    let mut cache = root::PjitFunctionCache::new(4);
    assert_eq!(cache.capacity(), 4);
    cache.setstate((2, 9));
    assert_eq!(cache.size(), 2);
    cache.clear();
    assert_eq!(cache.size(), 0);

    let stats = root::CompiledMemoryStats::new();
    let mut stats = stats;
    stats.set_peak_memory_in_bytes(99);
    assert_eq!(stats.peak_memory_in_bytes(), 99);
}

#[test]
fn jax_root_native_boundaries_validate_and_do_not_fake_execution() {
    let client = root::Client::new("cpu", 1);
    let devices = root::DeviceList::new(client.devices());
    let options = root::CompileOptions::new();
    let error = client
        .compile(b"module {}", &devices, &options)
        .unwrap_err();
    assert_eq!(error.operation, "jaxlib._jax.Client.compile");

    let error = root::get_c_api_client(
        "cpu",
        &std::collections::BTreeMap::new(),
        None,
        None,
        false,
        false,
    )
    .unwrap_err();
    assert!(
        error
            .message
            .contains("native MLIR provider is unavailable")
    );

    root::set_execution_stream_id(17);
    assert_eq!(root::get_execution_stream_id(), 17);
    root::set_tracebacks_enabled(true);
    assert!(root::tracebacks_enabled());
    root::set_tracebacks_enabled(false);
}

fn assert_unsupported<T>(result: Result<T, jaxlib::mlir::NativeBoundaryError>, operation: &str) {
    match result {
        Ok(_) => panic!("native operation unexpectedly succeeded: {operation}"),
        Err(error) => assert_eq!(error.operation, operation),
    }
}

#[test]
fn multiprocess_runtime_and_transfer_boundaries_preserve_source_signatures() {
    let runtime = root::DistributedRuntimeClient::default();
    assert_unsupported(
        runtime.blocking_key_value_get("key", 1000),
        "jaxlib._jax.DistributedRuntimeClient.blocking_key_value_get",
    );
    assert_unsupported(
        runtime.blocking_key_value_get_bytes("key", 1000),
        "jaxlib._jax.DistributedRuntimeClient.blocking_key_value_get_bytes",
    );
    assert_unsupported(
        runtime.key_value_try_get("key"),
        "jaxlib._jax.DistributedRuntimeClient.key_value_try_get",
    );
    assert_unsupported(
        runtime.key_value_try_get_bytes("key"),
        "jaxlib._jax.DistributedRuntimeClient.key_value_try_get_bytes",
    );
    assert_unsupported(
        runtime.key_value_increment("key", 1),
        "jaxlib._jax.DistributedRuntimeClient.key_value_increment",
    );
    assert_unsupported(
        runtime.wait_at_barrier("barrier", 1000, Some(&[0, 1])),
        "jaxlib._jax.DistributedRuntimeClient.wait_at_barrier",
    );
    assert_unsupported(
        runtime.key_value_set("key", "value", false),
        "jaxlib._jax.DistributedRuntimeClient.key_value_set",
    );
    assert_unsupported(
        runtime.key_value_set_bytes("key", b"value", false),
        "jaxlib._jax.DistributedRuntimeClient.key_value_set_bytes",
    );
    assert_unsupported(
        runtime.key_value_dir_get("prefix"),
        "jaxlib._jax.DistributedRuntimeClient.key_value_dir_get",
    );
    assert_unsupported(
        runtime.key_value_dir_get_bytes("prefix"),
        "jaxlib._jax.DistributedRuntimeClient.key_value_dir_get_bytes",
    );
    assert_unsupported(
        runtime.key_value_delete("key"),
        "jaxlib._jax.DistributedRuntimeClient.key_value_delete",
    );

    let client = root::Client::new("cpu", 1);
    assert_unsupported(
        root::make_transfer_server_interface_factory(64, 1000, None, "127.0.0.1:1234", &[]),
        "jaxlib._jax.make_transfer_server_interface_factory",
    );
    assert_unsupported(
        root::start_transfer_server(&client, "127.0.0.1:1234", &[], 1, 64, false, false),
        "jaxlib._jax.start_transfer_server",
    );
    assert_unsupported(
        root::get_distributed_runtime_service("127.0.0.1:1234", 1),
        "jaxlib._jax.get_distributed_runtime_service",
    );
    assert_unsupported(
        root::get_distributed_runtime_client("127.0.0.1:1234", 0),
        "jaxlib._jax.get_distributed_runtime_client",
    );
}

#[test]
fn multiprocess_device_and_callback_contracts_preserve_cpu_descriptors() {
    let client = root::Client::new("cpu", 2);
    assert_eq!(client.process_index(), 0);
    for (id, device) in client.devices().into_iter().enumerate() {
        assert_eq!(device.id(), id as i64);
        assert_eq!(device.process_index(), 0);
        assert_eq!(device.default_memory().kind(), "device");
        assert_eq!(device.memory("pinned_host").kind(), "pinned_host");
    }
    assert!(jax::experimental::has_experimental_export("io_callback"));
    let state = root::guard_lib::global_state();
    state.set_explicit_device_put(true);
    assert!(state.explicit_device_put());
    state.set_explicit_device_put(false);
}
