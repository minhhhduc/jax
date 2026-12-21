//! Contract checks for `jax/_src/pallas/mosaic_gpu/interpret/`.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::pallas::mosaic::interpret::params::SharedInterpretParams;
use jax::_src::pallas::mosaic_gpu::interpret::{
    gpu_callbacks::{GpuTransform, validate_transforms},
    interpret_pallas_call::{
        InterpretMeshContract, resolve_grid_and_cluster_dims, validate_grid_and_cluster_dims,
    },
    jaxpr_interpret::{resolve_collective_axes, validate_collective_allocation},
    params::InterpretGPUParams,
    shared_memory::{
        Device, HostAllocationKey, HostAllocationRequest, MeshLocation, Warpgroup,
        get_memory_space_idx,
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
