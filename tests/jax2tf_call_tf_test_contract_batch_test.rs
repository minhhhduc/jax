use jax::experimental::jax2tf::tests::call_tf_test::{
    call_tf_case, lower_call_tf_case, maybe_jit, maybe_tf_jit, named_test,
    stablehlo_walk_requires_native_runtime, validate_graph_export, validate_output_shape_dtype,
    CallTfTestContract, ExecutionMode, GRAPH_EXPORT_ERROR,
};
use jax::experimental::jax2tf::{CallTfEffect, CallTfOptions, TfResultContract, TfShapeDtypeStruct};
use jax::_src::core::SourceErrorClass;

#[test]
fn call_tf_test_modes_and_parameter_names_match_source_helpers() {
    assert_eq!(maybe_jit(true), ExecutionMode::JaxJit);
    assert_eq!(maybe_jit(false), ExecutionMode::Eager);
    assert_eq!(maybe_tf_jit(true), ExecutionMode::TfJit);
    assert_eq!(named_test(&[("with_jit", "true"), ("dtype", "f32")]), "dtype=f32_with_jit=true");
    assert_eq!(CallTfTestContract::default().thread_unsafe, true);
}

#[test]
fn call_tf_effect_and_lowering_contracts_preserve_options() {
    let options = CallTfOptions { ordered: true, call_tf_graph: true, ..CallTfOptions::default() };
    assert_eq!(call_tf_case(options.clone()).unwrap().effect, Some(CallTfEffect::Ordered));
    assert_eq!(lower_call_tf_case("cuda", &options, false).unwrap().tf_platform, "GPU");
    let error = lower_call_tf_case("cpu", &CallTfOptions { ordered: true, call_tf_graph: false, ..CallTfOptions::default() }, false).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::NotImplementedError));
}

#[test]
fn output_shape_and_graph_errors_keep_source_messages() {
    let actual = TfResultContract { dtype: "float32".to_owned(), shape: vec![Some(2)] };
    let expected = TfShapeDtypeStruct::new([Some(2)], "float32").unwrap();
    assert!(validate_output_shape_dtype(0, &actual, Some(&expected)).is_ok());
    let error = validate_graph_export(true, false).unwrap_err();
    assert_eq!(error.to_string(), GRAPH_EXPORT_ERROR);
    assert!(stablehlo_walk_requires_native_runtime().is_err());
}
