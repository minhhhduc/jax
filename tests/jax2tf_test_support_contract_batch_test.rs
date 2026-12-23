use jax::experimental::jax2tf::tests::{
    control_flow_ops_test, model_harness, models_test_main, savedmodel_test, tf_test_util,
};

#[test]
fn harness_and_control_flow_contracts_match_source_boundaries() {
    assert_eq!(control_flow_ops_test::TEST_CLASS, "ControlFlowOpsTest");
    assert!(control_flow_ops_test::validate_transform(Some("grad_vmap")).is_ok());
    assert!(control_flow_ops_test::validate_transform(Some("bad")).is_err());
    assert_eq!(model_harness::MODEL_FAMILIES.len(), 11);
    let name = model_harness::harness_name("flax/cnn", Some("['(b, ...)']")).unwrap();
    assert_eq!(name, "flax/cnn_[(b ...)]");
    let harness = model_harness::ModelHarness::new(
        "flax/cnn", vec![model_harness::TensorSpec::new(vec![Some(1), Some(28)], "float32")],
        1e-4, None, None).unwrap();
    assert_eq!(harness.tf_input_signature()[0].dtype, "float32");
}

#[test]
fn tf_runner_modes_and_save_load_options_validate() {
    assert!(tf_test_util::TfExecutionMode::parse("compiled").unwrap().jit_compile());
    assert!(tf_test_util::TfExecutionMode::parse("unknown").is_err());
    assert!(tf_test_util::SaveLoadContract {
        save_gradients: true, input_signature: Some(Vec::new()), input_args_present: false,
    }.validate().is_ok());
    assert!(tf_test_util::SaveLoadContract {
        save_gradients: true, input_signature: Some(Vec::new()), input_args_present: true,
    }.validate().is_err());
    assert_eq!(tf_test_util::max_serialization_version(1, 9, 7, 1, true).unwrap(), 7);
}

#[test]
fn model_runner_and_savedmodel_reports_keep_frontend_contracts() {
    let options = models_test_main::ModelTestOptions::default();
    assert_eq!(options.converters.len(), 3);
    assert!(options.selected_examples(["flax/cnn", "flax/vae"].into_iter()).len() == 2);
    assert_eq!(models_test_main::crop_convert_error("x Some ops in the model are custom ops"), "Some ops in the model are custom ops");
    assert_eq!(models_test_main::markdown_anchor("Example: flax/cnn"), "#example-flaxcnn");
    assert!(savedmodel_test::has_test_case("test_gradient"));
    assert!(savedmodel_test::validate_input_signature(true, false).is_ok());
    assert!(savedmodel_test::validate_input_signature(true, true).is_err());
}
