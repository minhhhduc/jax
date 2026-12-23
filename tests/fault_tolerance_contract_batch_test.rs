use jax::docs::_static::fault_tolerance::{
    cancel_collectives, collectives, data_parallelism, data_parallelism_with_recovery, dont_fail,
    live_devices, while_loop, DeviceRef, PartitionSpec, ProcessArgs,
};

#[test]
fn runtime_contracts_preserve_flags_and_distributed_defaults() {
    let args = ProcessArgs { process_id: 1, num_processes: 3 };
    let cancel = cancel_collectives::main_contract(args);
    assert_eq!(cancel.environment.xla_flags, cancel_collectives::XLA_FLAGS);
    assert!(cancel.environment.abort_collectives_on_failure);
    assert!(cancel.environment.use_tfrt_gpu_client);
    assert_eq!(cancel.initialization.coordinator_address, "localhost:9000");
    assert_eq!(cancel.initialization.local_device_ids, [1]);

    let collectives = collectives::main_contract(args);
    assert_eq!(collectives.environment.xla_flags, collectives::XLA_FLAGS);
    assert!(!collectives.environment.abort_collectives_on_failure);
    assert!(collectives.environment.recoverability);

    let dont_fail = dont_fail::main_contract(args);
    assert_eq!(dont_fail.environment.xla_flags, dont_fail::XLA_FLAGS);
    assert!(dont_fail.environment.recoverability);

    let while_loop = while_loop::main_contract(args);
    assert_eq!(while_loop.environment.xla_flags, "");
    assert!(!while_loop.environment.recoverability);
}

#[test]
fn data_parallelism_preserves_mesh_and_partition_descriptors() {
    let devices = [
        DeviceRef { id: 0, process_index: 0 },
        DeviceRef { id: 1, process_index: 0 },
        DeviceRef { id: 2, process_index: 1 },
    ];
    let replicated = data_parallelism::replicated(&[600], &devices, 0);
    assert_eq!(replicated.shape, [600]);
    assert_eq!(replicated.mesh.shape, [3]);
    assert_eq!(replicated.mesh.axis_names, ["i"]);
    assert_eq!(replicated.partition, PartitionSpec::Replicated);
    assert_eq!(replicated.addressable_devices, [0, 1]);

    let sharded = data_parallelism::sharded(&[20], &devices, 1);
    assert_eq!(sharded.partition, PartitionSpec::Axis("i"));
    assert_eq!(sharded.addressable_devices, [2]);
    assert_eq!(data_parallelism::TRAINING_PLAN.random_seed, 42);
    assert_eq!(data_parallelism::TRAINING_PLAN.sample_count, 600);
    assert_eq!(data_parallelism::main_contract(ProcessArgs::default()).initialization.coordinator_address, "localhost:8000");
}

#[test]
fn recovery_collectives_preserve_send_receive_and_allgather_contracts() {
    let devices = [DeviceRef { id: 0, process_index: 0 }, DeviceRef { id: 1, process_index: 1 }];
    let replicated = data_parallelism_with_recovery::replicated(&[1], &devices, 0);
    assert_eq!(replicated.partition, PartitionSpec::Replicated);
    assert_eq!(data_parallelism_with_recovery::send_contract(0, 1), data_parallelism_with_recovery::CollectiveDescriptor { operation: "psum", axis: "i", tiled: false, from_device: Some(0), to_device: Some(1) });
    assert_eq!(data_parallelism_with_recovery::recv_contract(0, 1).to_device, Some(1));
    assert_eq!(data_parallelism_with_recovery::allgather_contract(&devices).operation, "all_gather");
    assert!(data_parallelism_with_recovery::allgather_contract(&devices).tiled);
    assert_eq!(data_parallelism_with_recovery::main_contract(ProcessArgs::default()).initialization.coordinator_address, "localhost:8000");
}

#[test]
fn live_devices_preserves_live_mesh_and_recovery_runtime_contract() {
    let devices = [DeviceRef { id: 4, process_index: 0 }, DeviceRef { id: 5, process_index: 0 }];
    let mesh = live_devices::live_mesh(&devices);
    assert_eq!(mesh.shape, [2]);
    assert_eq!(mesh.axis_names, ["i"]);
    assert_eq!(mesh.devices, [4, 5]);
    let contract = live_devices::main_contract(ProcessArgs::default());
    assert!(contract.environment.recoverability);
    assert!(contract.environment.use_tfrt_gpu_client);
}
