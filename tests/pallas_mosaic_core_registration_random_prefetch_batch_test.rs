use jax::_src::core::CoreIrError;
use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::pallas::core::{debug_check, debug_checks_enabled, set_debug_checks};
use jax::_src::pallas::mosaic::{
    core::{
        AbstractSemaphore, CompilerParams, CoreType, GridDimensionSemantics, MemorySpace,
        PrefetchScalarGridSpec, SemaphoreType, SideEffectType,
    },
    lowering::{
        LoweringContextContract, LoweringDynamicShapeEnv, lowering_boundary,
        validate_grid_mapping_contract,
    },
    pallas_call_registration::{
        PallasMemorySpace, ResolvedSideEffectType, TilingContract, TpuCustomCallMemorySpace,
        get_memory_space_for_core, pallas_call_tpu_lowering_rule, resolve_memory_spaces,
        resolve_side_effect_type, resolve_tiling,
    },
    pipeline::{EmitPipelinePrimitiveArgs, emit_pipeline_boundary, validate_emit_pipeline},
    prefetch::{
        allocate_buffer_contract, compute_buffer_shape, emit_pipeline_with_async_prefetch,
        needs_semaphore, should_await_prefetch,
    },
    primitives::{
        bitcast_abstract_eval, canonicalize_bitcast_dim, primitive_boundary, validate_async_copy_descriptor,
        validate_async_wait_send, validate_pack_elementwise, validate_request_p_state,
        validate_roll, validate_stochastic_round, validate_trace_value, validate_unpack_elementwise,
    },
    random::{
        TPU_KEY_SHAPE, fold_in, seed_func, stateful_bits, validate_bit_width,
        validate_pallas_key_shape, validate_sample_block_shapes,
    },
    sc_core::{ScalarSubcoreMesh, VectorSubcoreMesh},
    sc_lowering::{lowering_boundary as sc_lowering_boundary, validate_aval_is_supported},
    sc_primitives::validate_fetch_and_add,
};
use std::sync::Arc;

#[test]
fn core_contract_aliases_and_prefetch_descriptors_match_source() {
    assert_eq!(CoreType::TC.as_str(), "tc");
    assert_eq!(GridDimensionSemantics::PARALLEL.as_str(), "parallel");
    assert_eq!(SideEffectType::SIDE_EFFECTING.as_str(), "side_effecting");
    assert_eq!(CompilerParams::default().serialization_format, 1);
    assert_eq!(
        SemaphoreType::Dma.dtype(),
        jax::_src::pallas::mosaic::core::SemaphoreDType::Dma
    );
    assert!(SemaphoreType::Regular.get_ref_aval().is_ok());
    assert_eq!(
        AbstractSemaphore::new(SemaphoreType::Barrier).sem_type,
        SemaphoreType::Barrier
    );

    let spec = PrefetchScalarGridSpec::new(2, vec![4, 8], vec![vec![16]]);
    let aval = MemorySpace::Vmem.array(&[3], DType::Float32);
    assert!(spec.scalar_ref_aval(aval.inner_aval()).is_ok());

    assert_eq!(
        compute_buffer_shape(&[16, 32], &[8, 8], 2, true, false),
        vec![16, 32]
    );
    assert_eq!(
        compute_buffer_shape(&[64], &[16], 3, false, false),
        vec![48]
    );
    assert_eq!(
        compute_buffer_shape(&[64], &[16], 3, false, true),
        vec![3, 16]
    );
    let allocation = allocate_buffer_contract(&[64], &[16], 3, false, false, 2, false);
    assert_eq!(allocation.buffer_shape, vec![48]);
    assert_eq!(allocation.semaphore_count, Some(3));
    assert!(allocation.await_prefetch);
    assert!(needs_semaphore(false, true, 1));
    assert!(!should_await_prefetch(0, false));
}

#[test]
fn registration_resolves_aliases_and_source_constraints() {
    assert_eq!(
        get_memory_space_for_core(PallasMemorySpace::Vmem, CoreType::Tc).unwrap(),
        TpuCustomCallMemorySpace::Vmem
    );
    let spaces = resolve_memory_spaces(
        &[Some(PallasMemorySpace::Vmem), None],
        &[None],
        &[(0, 0)],
        CoreType::Tc,
    )
    .unwrap();
    assert_eq!(spaces.input[0], Some(TpuCustomCallMemorySpace::Vmem));
    assert_eq!(spaces.output[0], Some(TpuCustomCallMemorySpace::Vmem));

    assert_eq!(
        resolve_side_effect_type(jax::_src::pallas::mosaic::core::HasSideEffects::Bool(true))
            .unwrap(),
        ResolvedSideEffectType::Bool(true)
    );
    assert_eq!(
        resolve_tiling(Some(CoreType::ScVectorSubcore), None).unwrap(),
        Some(TilingContract::Compact)
    );
    assert!(resolve_tiling(Some(CoreType::Tc), Some(true)).is_err());
    assert!(matches!(
        pallas_call_tpu_lowering_rule(),
        CoreIrError::UnsupportedProvider { .. }
    ));
}

#[test]
fn random_contract_keeps_key_shape_and_prng_boundary_explicit() {
    assert_eq!(TPU_KEY_SHAPE, [1, 2]);
    assert_eq!(seed_func(7), [7, 7]);
    assert_ne!(fold_in([1, 2], 3), [1, 2]);
    assert!(validate_bit_width(32).is_ok());
    assert!(validate_bit_width(64).is_err());
    assert!(validate_pallas_key_shape(&[1, 2]).is_ok());
    assert!(validate_pallas_key_shape(&[2, 1]).is_err());
    assert!(validate_sample_block_shapes(&[8, 16], &[4, 4]).is_ok());
    assert!(validate_sample_block_shapes(&[8, 16], &[4]).is_err());
    assert!(matches!(
        stateful_bits(),
        CoreIrError::UnsupportedProvider { .. }
    ));
}

#[test]
fn lowering_and_pipeline_contracts_validate_before_native_boundary() {
    let mut env = LoweringDynamicShapeEnv::default();
    assert_eq!(env.to_placeholder("n").unwrap(), i32::MAX);
    assert_eq!(env.to_placeholder("n").unwrap(), i32::MAX);
    assert_eq!(env.snapshot().len(), 1);

    let context = LoweringContextContract::new(vec![4, 8], vec![1], CoreType::Tc, false).unwrap();
    assert_eq!(context.grid_rank(), 2);
    assert!(context.validate_program_id(0).is_ok());
    assert!(context.validate_num_programs(0).is_ok());
    assert!(validate_grid_mapping_contract(2, &[1], &[GridDimensionSemantics::Parallel]).is_ok());
    assert!(matches!(
        lowering_boundary(),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let value: CoreIrValue = Arc::new(0usize);
    let args = EmitPipelinePrimitiveArgs {
        all_index_map_consts: vec![value.clone()],
        dynamic_grid_spec: vec![value.clone()],
        core_id: Some(value.clone()),
        body_consts: vec![value.clone()],
        refs_flat: vec![value],
        allocations: None,
    };
    assert_eq!(args.body_offset(), 3);
    assert_eq!(args.refs_offset(), 4);
    assert!(args.has_core_id());
    assert!(
        validate_emit_pipeline(
            &[Some(4), None],
            false,
            false,
            Some(&[
                GridDimensionSemantics::Parallel,
                GridDimensionSemantics::Arbitrary
            ])
        )
        .is_ok()
    );
    assert!(matches!(
        emit_pipeline_boundary(),
        CoreIrError::UnsupportedProvider { .. }
    ));
}

#[test]
fn mosaic_primitives_and_sparse_core_contracts_match_source_checks() {
    assert_eq!(canonicalize_bitcast_dim(4, -1).unwrap(), 3);
    assert_eq!(
        bitcast_abstract_eval(&[8], DType::Int32, DType::Int8, 0).unwrap(),
        vec![32]
    );
    assert!(canonicalize_bitcast_dim(1, -2).is_err());
    assert!(validate_roll(2, Some(1), 0, Some(2), Some(1)).is_ok());
    assert!(validate_roll(2, Some(-1), 0, None, None).is_err());
    assert!(validate_roll(2, None, 0, Some(1), None).is_err());
    assert!(validate_async_copy_descriptor(true, true, true).is_ok());
    assert!(validate_async_copy_descriptor(false, false, false).is_ok());
    assert!(validate_async_copy_descriptor(true, false, true).is_err());
    assert!(validate_async_wait_send(true).is_ok());
    assert!(validate_async_wait_send(false).is_err());
    assert!(validate_request_p_state(0).is_ok());
    assert!(validate_request_p_state(-1).is_err());
    assert!(validate_stochastic_round(&[2, 3], &[2, 3], DType::Uint32).is_ok());
    assert!(validate_trace_value(&[], DType::Float32).is_ok());
    assert!(validate_trace_value(&[], DType::Int32).is_ok());
    assert!(validate_trace_value(&[1], DType::Float32).is_err());
    assert!(validate_trace_value(&[], DType::Float16).is_err());
    let shape = [2, 3];
    assert_eq!(
        validate_pack_elementwise(&[&shape, &shape], &[DType::Int8, DType::Int8], DType::Int4)
            .unwrap(),
        2
    );
    assert_eq!(
        validate_unpack_elementwise(DType::Int8, DType::Int4, DType::Int8, 1).unwrap(),
        2
    );
    assert!(matches!(
        primitive_boundary("mosaic primitive"),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let scalar = ScalarSubcoreMesh {
        axis_name: "x".to_owned(),
        num_cores: 2,
    };
    scalar.validate(4).unwrap();
    let vector = VectorSubcoreMesh {
        core_axis_name: "x".to_owned(),
        subcore_axis_name: "y".to_owned(),
        num_cores: 2,
        num_subcores: 4,
    };
    vector.validate(4, 4).unwrap();
    assert!(validate_aval_is_supported("load", DType::Float32, &[128], &[vec![128]]).is_ok());
    assert!(matches!(
        sc_lowering_boundary("mosaic sparse-core lowering"),
        CoreIrError::UnsupportedProvider { .. }
    ));
    validate_fetch_and_add(
        DType::Int32,
        MemorySpace::Smem,
        &[1],
        DType::Int32,
        &[],
        &[DType::Int32],
        &[&[]],
        DType::Int32,
        &[],
    )
    .unwrap();

    for export in [
        "bitcast",
        "conv",
        "load",
        "pack_elementwise",
        "request_p_state",
        "roll",
        "stochastic_round",
        "store",
        "trace_value",
        "unpack_elementwise",
    ] {
        assert!(jax::pallas::tpu::has_tpu_export(export), "missing {export}");
    }
}

#[test]
fn sparsecore_debug_checks_keep_source_gate_and_native_boundary() {
    set_debug_checks(false);
    assert!(!debug_checks_enabled());
    assert!(debug_check(false, "Check failure!").is_ok());

    set_debug_checks(true);
    assert!(debug_check(true, "Check success!").is_ok());
    let error = debug_check(false, "Check failure!").unwrap_err();
    assert!(matches!(error, CoreIrError::Source(ref source)
        if source.class() == jax::_src::core::SourceErrorClass::NotImplementedError
            && source.message().contains("Check failure!")));
    set_debug_checks(false);
}
