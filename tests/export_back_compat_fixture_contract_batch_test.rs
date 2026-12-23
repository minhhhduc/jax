use jax::_src::internal_test_util::export_back_compat_test_data::{
    cpu_digamma, cpu_lgamma, cuda_digamma,
};

#[test]
fn cpu_digamma_fixture_preserves_descriptor_contract() {
    let fixtures = cpu_digamma::data_2026_10_26();
    assert_eq!(fixtures.len(), 2);
    let f32 = &fixtures["f32"];
    assert_eq!(f32.platform, "cpu");
    assert_eq!(f32.custom_call_targets, ["cpu_digamma_ffi"]);
    assert_eq!(f32.inputs[0].shape, [5]);
    assert_eq!(f32.inputs[0].dtype, "f32");
    assert!(f32.mlir_module_text.contains("@cpu_digamma_ffi"));
    assert_eq!(f32.xla_call_module_version, 10);
}

#[test]
fn cpu_lgamma_and_cuda_digamma_fixture_descriptors_preserve_targets() {
    let cpu = cpu_lgamma::data_2026_10_26();
    assert_eq!(cpu["f64"].custom_call_targets, ["cpu_lgamma_ffi"]);
    assert_eq!(cpu["f64"].platform, "cpu");

    let cuda = cuda_digamma::data_2026_10_26();
    assert_eq!(cuda["f32"].custom_call_targets, ["cu_digamma_ffi"]);
    assert_eq!(cuda["f32"].platform, "cuda");
    assert_eq!(cuda["f32"].nr_devices, 1);
}
