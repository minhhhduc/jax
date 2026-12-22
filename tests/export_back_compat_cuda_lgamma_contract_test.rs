use jax::_src::internal_test_util::export_back_compat_test_data::cuda_lgamma;

#[test]
fn cuda_lgamma_fixture_preserves_platform_and_targets() {
    let fixtures = cuda_lgamma::data_2026_10_26();
    assert_eq!(fixtures.keys().copied().collect::<Vec<_>>(), ["f32", "f64"]);
    for (dtype, fixture) in fixtures {
        assert_eq!(fixture.platform, "cuda");
        assert_eq!(fixture.custom_call_targets, ["cu_lgamma_ffi"]);
        assert!(fixture.mlir_module_text.contains("jit_lgamma"));
        assert!(fixture.mlir_module_text.contains("cu_lgamma_ffi"));
        assert_eq!(fixture.inputs[0].dtype, dtype);
        assert_eq!(fixture.expected_outputs[0].dtype, dtype);
        assert_eq!(fixture.nr_devices, 1);
    }
}
