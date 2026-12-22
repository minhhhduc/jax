use jax::pallas;

#[test]
fn pallas_public_source_exports_are_present_in_each_facade_map() {
    for name in ["delay", "select_ref", "pallas_call", "run_state"] {
        assert!(pallas::has_pallas_export(name), "missing {name}");
    }
    for name in [
        "get_stateful_input_fusion_values",
        "get_stateful_output_fusion_values",
    ] {
        assert!(pallas::fuser::has_fuser_export(name), "missing {name}");
    }
    for name in ["SemaphoreSignal", "ShapeDtypeStruct", "async_load_tmem"] {
        assert!(pallas::mosaic_gpu::has_mosaic_gpu_export(name), "missing {name}");
    }
    assert!(pallas::tpu::has_tpu_export("PrefetchScalarGridSpec"));
    assert!(pallas::tpu_sc::has_tpu_sc_export("PackFormat"));
}

#[test]
fn provider_boundaries_remain_explicit_for_gpu_and_tpu_facades() {
    assert!(matches!(
        pallas::native_boundary("pallas_call"),
        jax::_src::core::CoreIrError::UnsupportedProvider { .. }
    ));
    assert!(matches!(
        pallas::mosaic_gpu::native_boundary("async_load_tmem"),
        jax::_src::core::CoreIrError::UnsupportedProvider { .. }
    ));
    assert!(matches!(
        pallas::tpu::native_boundary("emit_pipeline"),
        jax::_src::core::CoreIrError::UnsupportedProvider { .. }
    ));
}
