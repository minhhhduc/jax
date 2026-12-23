use jax::experimental::jax2tf::tests::{
    back_compat_testdata::tf_call_tf_function, back_compat_tf_test, converters, cross_compilation_check,
    jax2tf_limitations, jax_primitives_coverage_test, multiprocess::jax2tf_multiprocess_test,
};
use jax::_src::core::SourceErrorClass;

#[test]
fn compatibility_fixture_and_converter_registry_keep_source_metadata() {
    let fixture = tf_call_tf_function::fixture();
    assert_eq!((fixture.testdata_version, fixture.platform, fixture.xla_call_module_version), (1, "cpu", 6));
    assert_eq!(fixture.expected_output_len, 2);
    assert_eq!(back_compat_tf_test::contract().fixture.input_shape, &[2]);
    assert_eq!(converters::ALL_CONVERTERS.len(), 3);
    assert_eq!(converters::jax2tf_convert(false).enable_xla, false);
    assert_eq!(converters::ALL_CONVERTERS[2].compare_numerics, false);
}

#[test]
fn cross_compilation_and_limitation_contracts_validate_frontend_options() {
    let scenario = cross_compilation_check::Scenario { harness_name: "lax.sin/foo".into(), on_platform: "cpu".into(), for_platform: "tpu".into() };
    assert_eq!(scenario.short_name(), "lax_sin_foo");
    assert_eq!(scenario.output_file("hlo").to_string_lossy().replace('\\', "/"), "hlo/lax_sin_foo/for_tpu_on_cpu.mlir");
    assert!(cross_compilation_check::validate_platforms(&["cpu", "tpu"]).is_ok());
    assert!(cross_compilation_check::validate_platforms(&["xla"]).is_err());
    let limits = jax2tf_limitations::limitations_for_group("fft").unwrap();
    assert_eq!(jax2tf_limitations::get_max_tolerance(&limits), Some(3e-5));
    assert!(jax2tf_limitations::limitations_for_group("unknown").unwrap().is_empty());
}

#[test]
fn coverage_guards_and_multiprocess_export_options_preserve_boundaries() {
    assert!(jax_primitives_coverage_test::validate_doc_generation(true, "cpu", true).is_ok());
    assert_eq!(jax_primitives_coverage_test::validate_doc_generation(false, "cpu", true).unwrap_err().source_class(), Some(SourceErrorClass::StopIteration));
    assert_eq!(jax2tf_multiprocess_test::contract().mesh_shape, [4, 2]);
    assert_eq!(jax2tf_multiprocess_test::convert_options(true).native_serialization_platforms, Some(vec!["cpu".to_owned()]));
}
