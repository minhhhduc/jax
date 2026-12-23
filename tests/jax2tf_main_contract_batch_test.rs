use jax::experimental::jax2tf::tests::jax2tf_test;
use jax::_src::core::SourceErrorClass;

#[test]
fn main_suite_and_convert_boundaries_match_source_contracts() {
    assert_eq!(jax2tf_test::TEST_CLASSES.len(), 3);
    assert!(jax2tf_test::TEST_NAMES.contains(&"test_effects_error"));
    assert!(jax2tf_test::validate_tensorflow_version("2.19.1").is_ok());
    assert_eq!(jax2tf_test::validate_tensorflow_version("2.18.0").unwrap_err().source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(jax2tf_test::validate_convert_boundary(false, true).unwrap_err().source_class(), Some(SourceErrorClass::TypeError));
    assert!(jax2tf_test::validate_convert_boundary(true, false).is_err());
    assert_eq!(jax2tf_test::nested_convert_error().source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(jax2tf_test::host_callback_error().source_class(), Some(SourceErrorClass::NotImplementedError));
}

#[test]
fn native_serialization_and_operation_naming_preserve_frontend_metadata() {
    let native = jax2tf_test::NativeSerializationContract::new(["cpu", "tpu"]).unwrap();
    assert_eq!(native.options.native_serialization_platforms, Some(vec!["cpu".into(), "tpu".into()]));
    assert_eq!(native.expected_xla_call_modules_for_gradient, 2);
    assert!(jax2tf_test::NativeSerializationContract::new(["invalid"]).is_err());
    let names = jax2tf_test::OperationNamingContract::default();
    assert_eq!(names.input_name(0).as_deref(), Some("jax2tf_arg_0"));
    assert_eq!(names.output_name(0).as_deref(), Some("jax2tf_out"));
    assert_eq!(names.output_name(2).as_deref(), Some("jax2tf_out_2"));
    assert!(names.input_name(4).is_none());
}

#[test]
fn transforms_prng_and_versioning_contracts_are_explicit() {
    assert_eq!(jax2tf_test::Transform::parse(Some("grad_vmap")).unwrap(), jax2tf_test::Transform::GradVmap);
    assert!(jax2tf_test::Transform::parse(Some("bad")).is_err());
    assert_eq!(jax2tf_test::custom_prng_contract().0, "Jax2tfWithCustomPRNGTest");
    assert_eq!(jax2tf_test::versioning_contract(), ("Jax2TfVersioningTest", false));
}
