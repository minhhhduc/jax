//! Contract checks for `jax/_src/pallas/mosaic_gpu/interpret/`.

use std::collections::BTreeMap;

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::pallas::mosaic::interpret::params::OnRace;
use jax::_src::pallas::mosaic::interpret::vector_clock::NpVectorClock;
use jax::_src::pallas::mosaic::interpret::params::SharedInterpretParams;
use jax::_src::pallas::mosaic_gpu::interpret::{
    gpu_callbacks::{
        BarrierContract, CallbackDescriptor, GpuTransform, ordering_barrier,
        validate_allocation_request, validate_tma_destination, validate_transforms,
    },
    interpret_pallas_call::{
        InterpretMeshContract, get_grid_bounds, resolve_grid_and_cluster_dims,
        validate_grid_and_cluster_dims, validate_input_output_aliases,
    },
    jaxpr_interpret::{
        DeviceInfo, get_num_threads_sharing_collective_allocation, resolve_collective_axes,
        validate_collective_allocation,
    },
    params::{InterpretGPUParams, current_gpu_interpret_mode, force_gpu_interpret_mode,
        get_interpret_effects},
    race_detection_state::GPURaceDetectionState,
    shared_memory::{
        Device, GpuLoggingInfo, HostAllocationKey, HostAllocationRequest, MeshLocation, Thread,
        Warp, Warpgroup, get_memory_space_idx,
    },
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn gpu_params_and_callback_descriptors_match_source_contracts() {
    assert!(InterpretGPUParams::default().validate().is_ok());

    let mut params = InterpretGPUParams::default();
    params.num_tma_threads_per_device = 0;
    assert!(
        source_error(params.validate().unwrap_err())
            .message()
            .contains("Number of TMA threads per device must be at least 1")
    );

    let request = HostAllocationRequest {
        memory_space_id: 1,
        device_id: 2,
        block_id: 3,
        thread_id: 4,
        initial_ref_count: 5,
    };
    assert_eq!(
        HostAllocationRequest::from_array(&request.as_array()).unwrap(),
        request
    );
    assert!(
        source_error(HostAllocationRequest::from_array(&[1, 2]).unwrap_err())
            .message()
            .contains("Expected shape (5,)")
    );
    let key = HostAllocationKey::from_request(&request, 9);
    assert_eq!(
        key,
        HostAllocationKey {
            memory_space_idx: 1,
            allocation_id: 9
        }
    );
    assert_eq!(get_memory_space_idx(Some("gmem")).unwrap(), 0);
    assert_eq!(get_memory_space_idx(Some("smem")).unwrap(), 1);
    assert!(get_memory_space_idx(Some("bad")).is_err());

    let location = MeshLocation::new(vec![0], vec![1], vec![2], 3, Some(0));
    assert_eq!(location.thread_id, 3);
    assert_eq!(Device::new(4).to_string(), "Device(4)");
    assert_eq!(Warpgroup::new(0, 0, 0, 0).warps().len(), 4);
}

#[test]
fn grid_collective_and_transform_validation_preserves_source_errors() {
    let resolved = resolve_grid_and_cluster_dims(
        &[2, 4, 2],
        0,
        Some(&InterpretMeshContract {
            grid: vec![2, 2],
            cluster: vec![2],
            num_threads: Some(2),
        }),
    )
    .unwrap();
    assert_eq!(resolved.grid_dims, vec![2, 2]);
    assert_eq!(resolved.cluster_dims, vec![2]);
    assert_eq!(resolved.num_threads, 2);
    assert!(
        source_error(resolve_grid_and_cluster_dims(&[2, 4], 1, None,).unwrap_err())
            .message()
            .contains("Dynamic grid bounds")
    );
    assert!(validate_grid_and_cluster_dims(&[2, 4], 0, &[2, 2], &[], 1).is_err());

    assert!(
        validate_transforms(&[
            GpuTransform::Indexer { dynamic: false },
            GpuTransform::Transpose,
        ])
        .is_ok()
    );
    assert!(
        source_error(validate_transforms(&[GpuTransform::Indexer { dynamic: true }]).unwrap_err())
            .message()
            .contains("Dynamic indexing not supported")
    );

    assert!(validate_collective_allocation(true, false, true).is_ok());
    assert!(
        source_error(validate_collective_allocation(true, true, true).unwrap_err())
            .message()
            .contains("cluster axes are not supported")
    );
    let axes = vec![String::from("x"), String::from("y")];
    assert_eq!(
        resolve_collective_axes(&axes, &[String::from("y")]).unwrap(),
        vec![false, true]
    );
    assert!(
        source_error(resolve_collective_axes(&axes, &[String::from("z")]).unwrap_err())
            .message()
            .contains("Collective axis `z` not found")
    );

    let mut shared = SharedInterpretParams::default();
    shared.vector_clock_size = Some(0);
    assert!(shared.validate().is_err());
}

#[test]
fn gpu_interpret_mode_and_callback_contracts_match_source() {
    assert_eq!(get_interpret_effects(), &["ordered_io"]);
    let params = InterpretGPUParams::default();
    assert!(current_gpu_interpret_mode().is_none());
    let seen = force_gpu_interpret_mode(params.clone(), || current_gpu_interpret_mode());
    assert_eq!(seen, Some(params));
    assert!(current_gpu_interpret_mode().is_none());

    let request = HostAllocationRequest::default();
    assert!(validate_allocation_request(&request).is_ok());
    let mut invalid = request.clone();
    invalid.initial_ref_count = 0;
    assert!(source_error(validate_allocation_request(&invalid).unwrap_err())
        .message()
        .contains("initial_ref_count"));
    assert!(BarrierContract {
        num_arrivals: 1,
        orders_tensor_core: true,
        flat_num_barriers: 2,
        ref_count: 1,
    }
    .validate()
    .is_ok());
    assert_eq!(ordering_barrier(7_i32), 7);
    let descriptor = CallbackDescriptor::new("barrier_wait", None);
    assert_eq!(descriptor.token_dtype, "int32");
    assert!(validate_tma_destination(&[GpuTransform::Transpose]).is_err());
}

#[test]
fn gpu_device_and_race_contracts_match_source() {
    let mut sizes = BTreeMap::new();
    sizes.insert(String::from("x"), 2);
    sizes.insert(String::from("y"), 3);
    let mut indices = BTreeMap::new();
    indices.insert(String::from("x"), 1);
    indices.insert(String::from("y"), 2);
    let info = DeviceInfo::new(sizes, indices).unwrap();
    assert_eq!(info.device_id().unwrap(), 5);
    assert_eq!(info.num_devices().unwrap(), 6);
    assert_eq!(get_num_threads_sharing_collective_allocation(&[2, 4], true).unwrap(), 4);
    assert_eq!(get_num_threads_sharing_collective_allocation(&[2, 4], false).unwrap(), 1);
    assert!(get_grid_bounds(&[Some(2), Some(3)], 0).is_ok());
    assert!(validate_input_output_aliases(&[(0, 0)], 1, 1).is_ok());
    assert!(validate_input_output_aliases(&[(1, 0)], 1, 1).is_err());

    let state = GPURaceDetectionState::new(OnRace::Raise);
    state.tag_ref_union_member("a", "u", 0);
    state.tag_ref_union_member("b", "u", 1);
    let mut ordered = NpVectorClock::new(2);
    ordered.inc(0).unwrap();
    assert!(state.check_write("t0", &ordered, "a", Some("source")).is_ok());
    let mut later = ordered.clone();
    later.inc(0).unwrap();
    assert!(state.check_read("t0", &later, "b", Some("source")).is_err());
    state.reset();
    assert!(!state.races_found());
}

#[test]
fn gpu_logging_and_thread_descriptors_match_source() {
    let warpgroup = Warpgroup::new(1, 0, 2, 3);
    let warp = Warp { device_id: 1, cluster_id: 0, block_id: 2, warpgroup_id: 3, warp_id: 1 };
    assert_eq!(warpgroup.warps().len(), 4);
    assert_eq!(warp.warpgroup(), warpgroup);
    let info = GpuLoggingInfo::new(
        Some(MeshLocation::new(vec![0], vec![1], vec![2], 3, Some(1))),
        Some(Thread::Warp(warp)),
        Some(String::from("kernel.py:1")),
    );
    assert_eq!(info.device_id, 1);
    assert!(info.format("trace", Some("event")).contains("event -- trace"));
    assert_eq!(Device::new(4).to_string(), "Device(4)");
}

#[test]
fn gpu_distributed_interpret_modes_preserve_validation_and_race_contracts() {
    let mut params = InterpretGPUParams::default();
    params.shared.detect_races = true;
    params.shared.num_cores_or_threads = 2;
    assert!(params.validate().is_ok());
    assert_eq!(params.num_tma_threads_per_device, 5);

    params.shared.vector_clock_size = Some(8);
    let error = source_error(params.validate().unwrap_err());
    assert!(error.message().contains("vector_clock_size"));

    assert!(validate_transforms(&[GpuTransform::Indexer { dynamic: false }]).is_ok());
    assert!(source_error(
        validate_transforms(&[GpuTransform::Unsupported("peer".to_owned())]).unwrap_err()
    )
    .message()
    .contains("Unsupported transform: peer"));
    assert!(source_error(
        validate_tma_destination(&[GpuTransform::Transpose]).unwrap_err()
    )
    .message()
    .contains("Transposed TMA destination not supported"));

    let state = GPURaceDetectionState::new(OnRace::Warn);
    state.tag_ref_union_member("writer", "union", 0);
    state.tag_ref_union_member("reader", "union", 1);
    let mut first = NpVectorClock::new(2);
    first.inc(0).unwrap();
    assert!(state.check_write("writer", &first, "writer", None).is_ok());
    assert!(state.check_read("reader", &first, "reader", None).is_ok());
    assert!(state.races_found());
}
