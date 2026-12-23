use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::core::{
    CompilerParams, CompilerParamsOverride, MemorySpace, PrefetchScalarGridSpec, SemaphoreType,
};
use jax::_src::pallas::mosaic::primitives::{
    validate_async_copy_descriptor, validate_async_wait_send, validate_memory_space_constraint,
};
use jax::_src::pallas::primitives::{
    canonicalize_device_id, semaphore_signal_abstract_eval, DeviceId, DeviceIdType,
};
use jax::experimental::pallas::ops::tpu::{
    all_gather::{all_gather_ring, get_neighbor, validate_all_gather_contract},
    example_kernel::double,
    flash_attention::{below_or_on_diag, build_flash_attention_contract},
    matmul::{validate_matmul_contract, MatmulContract},
    random::prng_utils::{blocked_iota, compute_scalar_offset},
};

#[test]
fn tpu_collective_and_example_contracts() {
    let contract = validate_all_gather_contract(&["x"], 4, 8, "vmem").unwrap();
    assert_eq!(contract.axis_name, "x");
    assert!(!contract.short_circuit);
    assert!(validate_all_gather_contract(&["x", "y"], 4, 8, "vmem").is_err());
    assert!(validate_all_gather_contract(&["x"], 1, 8, "vmem")
        .unwrap()
        .short_circuit);
    assert_eq!(get_neighbor(0, 4, "left").unwrap(), 3);
    assert_eq!(get_neighbor(3, 4, "right").unwrap(), 0);
    assert_eq!(double(&[1.5, -2.0]), vec![3.0, -4.0]);
    let gathered = all_gather_ring(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    assert_eq!(gathered, vec![vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]]);
    assert!(all_gather_ring(&[vec![1.0], vec![2.0, 3.0]]).is_err());
    assert!(get_neighbor(4, 4, "left").is_err());
    assert!(get_neighbor(0, 4, "bad").is_err());
}

#[test]
fn tpu_matmul_frontend_contract() {
    let contract = validate_matmul_contract(
        &[4, 8],
        &[8, 16],
        DType::Bfloat16,
        DType::Bfloat16,
        (2, 4),
        8,
        None,
        false,
    )
    .unwrap();
    assert_eq!(
        contract,
        MatmulContract {
            x_shape: (4, 8),
            y_shape: (8, 16),
            output_shape: (4, 16),
            block_shape: (2, 4),
            block_k: 8,
            out_dtype: DType::Bfloat16,
            acc_dtype: DType::Float32,
            debug: false,
        }
    );
    assert!(validate_matmul_contract(
        &[4, 8],
        &[8, 16],
        DType::Float32,
        DType::Float16,
        (2, 4),
        8,
        None,
        false,
    )
    .is_err());
}

#[test]
fn tpu_flash_attention_and_random_contracts() {
    let flash = build_flash_attention_contract(
        &[2, 8, 128, 64],
        &[2, 8, 256, 64],
        &[2, 8, 256, 64],
        Some(&[2, 8, 128, 256]),
        Some((&[2, 128], &[2, 256])),
        true,
        0.125,
        None,
        false,
    )
    .unwrap();
    assert!(flash.causal);
    assert_eq!(flash.block_sizes.block_b, 1);
    assert!(below_or_on_diag(1, 128, 0, 256));
    assert!(!below_or_on_diag(0, 128, 1, 256));
    assert!(build_flash_attention_contract(
        &[2, 8, 128, 64],
        &[3, 8, 256, 64],
        &[2, 8, 256, 64],
        None,
        None,
        false,
        1.0,
        None,
        false,
    )
    .is_err());

    assert_eq!(blocked_iota(&[2, 2], &[4, 8]).unwrap(), vec![0, 1, 8, 9]);
    assert_eq!(compute_scalar_offset(&[1, 2], &[4, 8], &[2, 2]).unwrap(), 20);
}

#[test]
fn tpu_memory_space_contracts_match_frontend_limits() {
    assert_eq!(jax::pallas::tpu::VMEM.value(), "vmem");
    assert_eq!(jax::pallas::tpu::SMEM.value(), "smem");
    assert_eq!(jax::pallas::tpu::HBM.value(), "hbm");
    for space in [MemorySpace::Hbm, MemorySpace::Vmem, MemorySpace::Smem] {
        assert!(validate_memory_space_constraint(Some(space)).is_ok());
    }
    for space in [
        MemorySpace::VmemShared,
        MemorySpace::Cmem,
        MemorySpace::Semaphore,
    ] {
        let error = validate_memory_space_constraint(Some(space)).unwrap_err();
        assert!(matches!(
            error,
            jax::_src::core::CoreIrError::Source(ref source)
                if source.class() == jax::_src::core::SourceErrorClass::NotImplementedError
        ));
    }
}

#[test]
fn tpu_distributed_dma_contracts_match_frontend() {
    assert!(validate_async_copy_descriptor(false, false, false).is_ok());
    assert!(validate_async_copy_descriptor(true, true, true).is_ok());
    assert!(validate_async_copy_descriptor(true, false, true).is_err());
    assert!(validate_async_copy_descriptor(true, true, false).is_err());
    assert!(validate_async_wait_send(true).is_ok());
    let error = validate_async_wait_send(false).unwrap_err();
    assert!(matches!(
        error,
        jax::_src::core::CoreIrError::Source(ref source)
            if source.class() == jax::_src::core::SourceErrorClass::RuntimeError
                && source.message().contains("wait_send")
    ));

    let device_id = DeviceId {
        id_type: DeviceIdType::Mesh(vec![("x".to_owned(), 4)]),
        id: 1,
    };
    assert_eq!(canonicalize_device_id(device_id.clone()).unwrap(), device_id);

    let semaphore = SemaphoreType::Dma.get_array_aval().unwrap();
    let effects = semaphore_signal_abstract_eval(
        &semaphore,
        &[],
        DType::Int32,
        &[DType::Int32],
    )
    .unwrap();
    assert!(effects.contains(jax::_src::pallas::primitives::sem_effect()));
    assert!(effects.contains(jax::_src::pallas::core::comms_effect()));
}

#[test]
fn tpu_distributed_compiler_and_scratch_descriptors_match_frontend() {
    let params = CompilerParams::default().replace(CompilerParamsOverride {
        collective_id: Some(Some(13)),
        ..CompilerParamsOverride::default()
    });
    assert_eq!(params.collective_id, Some(13));
    let spec = PrefetchScalarGridSpec::new(
        0,
        vec![4],
        vec![vec![1], vec![1]],
    );
    assert_eq!(spec.num_scalar_prefetch, 0);
    assert_eq!(spec.grid, vec![4]);
    assert_eq!(spec.scratch_shapes.len(), 2);
}
