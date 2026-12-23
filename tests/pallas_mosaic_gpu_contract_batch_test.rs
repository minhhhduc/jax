use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::layout::LayoutMode;
use jax::_src::pallas::mosaic_gpu::{
    helpers::{dynamic_scheduling_loop_boundary, nd_loop_schedule},
    lowering::{LoweringSemantics, ResourceEstimatorContext, Resources, WARPGROUP_SIZE},
    pipeline::validate_emit_pipeline,
    primitives::{WARP_SIZE, check_layout_mode},
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn mosaic_gpu_directory_contracts_align_resources_and_validate_pipeline() {
    assert_eq!(WARP_SIZE, 32);
    assert_eq!(WARPGROUP_SIZE, 128);

    let lane = ResourceEstimatorContext {
        reduction_scratch_bytes: 0,
        lowering_semantics: LoweringSemantics::Lane,
    };
    assert_eq!(lane.arrival_multiplier(), WARPGROUP_SIZE);
    let first = Resources::new(1, 1, 9).unwrap();
    assert_eq!(
        (
            first.smem_scratch_bytes,
            first.tmem_scratch_cols,
            first.tmem_collective_scratch_cols
        ),
        (1024, 8, 16)
    );
    let second = Resources::new(1024, 8, 8).unwrap();
    let combined = first.add(&second).unwrap();
    assert_eq!(
        (
            combined.smem_scratch_bytes,
            combined.tmem_scratch_cols,
            combined.tmem_collective_scratch_cols
        ),
        (2048, 16, 24)
    );

    assert!(validate_emit_pipeline(&[Some(2), None], 3, &[1], false).is_ok());
    assert!(
        source_error(validate_emit_pipeline(&[Some(0)], 1, &[0], false).unwrap_err())
            .message
            .contains("strictly positive")
    );
    assert!(
        source_error(validate_emit_pipeline(&[Some(2)], 1, &[1], false).unwrap_err())
            .message
            .contains("max_concurrent_steps")
    );
    assert!(matches!(
        validate_emit_pipeline(&[Some(2)], 2, &[], true),
        Err(CoreIrError::NotImplemented { .. })
            | Err(CoreIrError::UnsupportedProvider { .. })
            | Err(CoreIrError::Source(_))
    ));
}

#[test]
fn mosaic_gpu_directory_helpers_keep_native_boundaries() {
    let schedule = nd_loop_schedule(&[4, 2], None, 1, 2).unwrap();
    assert_eq!(schedule.len(), 4);
    assert_eq!(schedule[0].index, vec![0, 1]);
    assert!(matches!(
        dynamic_scheduling_loop_boundary(),
        CoreIrError::UnsupportedProvider { .. }
    ));
    assert!(check_layout_mode(LayoutMode::Auto).is_ok());
}

#[test]
fn mosaic_gpu_distributed_descriptors_preserve_peer_and_barrier_contracts() {
    use std::sync::Arc;

    use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{
        CompilerParams, MemorySpace, remote_ref,
    };
    use jax::_src::pallas::mosaic_gpu::lowering::get_barrier_spec;
    use jax::_src::pallas::primitives::{DeviceId, DeviceIdType};
    use jax::_src::state::types::{RefTarget, TransformedRef};

    let params = CompilerParams {
        collective_id: Some(0),
        skip_device_barrier: true,
        is_multi_process: true,
        ..CompilerParams::default()
    };
    assert!(params.validate().is_ok());
    assert!(CompilerParams {
        collective_id: Some(32),
        ..CompilerParams::default()
    }
    .validate()
    .is_err());

    let value: CoreIrValue = Arc::new(
        jax::_src::host_array::HostArray::scalar(jax::_src::host_array::HostScalar::F32(0.0))
            .unwrap(),
    );
    let reference = TransformedRef::new(RefTarget::Single(value), Vec::new()).unwrap();
    let peer = remote_ref(
        &reference,
        DeviceId {
            id_type: DeviceIdType::Logical,
            id: 1,
        },
        None,
    )
    .unwrap();
    assert!(peer.transforms()[0].is_peer_mem_ref());

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(4)],
        DType::Float32,
        false,
    ));
    assert_eq!(MemorySpace::Gmem.as_str(), "gmem");
    assert!(aval.comparison().is_some());
    let barrier = get_barrier_spec(1, &[2, 3], false, 32);
    assert_eq!(barrier.num_arrivals, 32);
    assert_eq!(barrier.num_barriers, 6);
    assert!(!barrier.orders_tensor_core);
}

#[test]
fn mosaic_gpu_test_frontend_contracts_and_boundaries_match_source() {
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{
        Barrier, CompilerParams, MemorySpace, validate_gpu_block_spec,
    };
    use jax::_src::pallas::mosaic_gpu::primitives::{
        CopyOperand, GmemToSmemOptions, copy_gmem_to_smem_checks, copy_smem_to_gmem_checks,
    };

    assert!(jax::pallas::mosaic_gpu::has_mosaic_gpu_export("Barrier"));
    assert!(jax::pallas::mosaic_gpu::has_mosaic_gpu_export("copy_gmem_to_smem"));
    assert!(matches!(
        jax::pallas::mosaic_gpu::native_boundary("pallas_call"),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let params = CompilerParams {
        approx_math: true,
        collective_id: Some(7),
        skip_device_barrier: true,
        ..CompilerParams::default()
    };
    assert!(params.validate().is_ok());

    let barrier = Barrier::new(2, vec![4], false).unwrap();
    assert_eq!(barrier.num_arrivals, 2);
    assert_eq!(barrier.num_barriers, vec![4]);
    assert!(matches!(
        barrier.get_ref_aval(),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let operand = |space, shape: &[usize]| CopyOperand {
        memory_space: Some(space),
        dtype: DType::Float32,
        shape: shape.to_vec(),
        aval_repr: "Ref".to_owned(),
    };
    let gmem = operand(MemorySpace::Gmem, &[4, 8]);
    let smem = operand(MemorySpace::Smem, &[4, 8]);
    assert!(copy_gmem_to_smem_checks(&gmem, &smem, &GmemToSmemOptions::default()).is_ok());
    assert!(copy_smem_to_gmem_checks(&smem, &gmem).is_ok());
    assert!(copy_smem_to_gmem_checks(&gmem, &gmem).is_err());
    assert!(validate_gpu_block_spec(false, 0).is_ok());
    assert!(validate_gpu_block_spec(true, 0).is_err());
}
