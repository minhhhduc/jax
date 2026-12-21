use jax::{_src::core::CoreIrError, pallas};

#[test]
fn public_pallas_contract_reexports_core_and_aliases() {
    assert!(pallas::has_pallas_export("pallas_call"));
    assert!(pallas::has_pallas_export("semaphore_wait"));
    assert_eq!(pallas::ANY, pallas::MemorySpace::Any);
    assert_eq!(pallas::HOST, jax::_src::core::MemorySpace::Host);
    assert_eq!(pallas::no_block_spec, pallas::NO_BLOCK_SPEC);
    assert_eq!(pallas::squeezed, pallas::BlockDim::Squeezed);
}

#[test]
fn public_pallas_submodules_keep_source_export_maps() {
    assert!(pallas::fuser::has_fuser_export("Fusion"));
    assert!(pallas::fuser::has_fuser_export(
        "get_stateful_output_fusion_values"
    ));
    assert!(pallas::mosaic_gpu::has_mosaic_gpu_export("async_load_tmem"));
    assert!(pallas::tpu::has_tpu_export("emit_pipeline"));
    assert!(pallas::tpu_sc::has_tpu_sc_export("addupdate_compressed"));
}

#[test]
fn native_operations_remain_explicit_provider_boundaries() {
    assert!(matches!(
        pallas::native_boundary("pallas_call"),
        CoreIrError::UnsupportedProvider {
            operation: "pallas_call"
        }
    ));
    assert!(matches!(
        pallas::mosaic_gpu::native_boundary("async_load_tmem"),
        CoreIrError::UnsupportedProvider {
            operation: "async_load_tmem"
        }
    ));
    assert!(matches!(
        pallas::tpu::native_boundary("emit_pipeline"),
        CoreIrError::UnsupportedProvider {
            operation: "emit_pipeline"
        }
    ));
}

#[test]
fn verified_contract_types_are_public() {
    let mesh = pallas::tpu_sc::ScalarSubcoreMesh {
        axis_name: "sc".to_owned(),
        num_cores: 1,
    };
    assert_eq!(mesh.axis_name, "sc");
    assert_eq!(
        pallas::mosaic_gpu::GMEM,
        pallas::mosaic_gpu::MemorySpace::Gmem
    );
    assert_eq!(
        pallas::tpu::PARALLEL,
        pallas::tpu::GridDimensionSemantics::Parallel
    );
}
