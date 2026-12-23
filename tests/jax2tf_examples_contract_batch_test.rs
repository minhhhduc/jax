use jax::experimental::jax2tf::examples::{
    has_example_module, keras_reuse_main, mnist_lib, saved_model_lib, saved_model_main, serving,
};
use jax::_src::core::SourceErrorClass;

#[test]
fn examples_and_mnist_contracts_match_source_constants() {
    assert!(has_example_module("mnist_lib"));
    assert_eq!(mnist_lib::TRAIN_BATCH_SIZE, 128);
    assert_eq!(mnist_lib::TEST_BATCH_SIZE, 16);
    assert_eq!(mnist_lib::INPUT_SHAPE, [28, 28, 1]);
    assert_eq!(mnist_lib::ModelKind::PureJax.name(), "mnist_pure_jax");
    assert_eq!(mnist_lib::model_contract(mnist_lib::ModelKind::Flax, false).output_width, 256);
    assert!(mnist_lib::load_mnist(mnist_lib::DatasetSplit::Test, 0).is_err());
}

#[test]
fn saved_model_validation_and_signature_plans_preserve_source_contracts() {
    assert_eq!(saved_model_main::model_description(mnist_lib::ModelKind::Flax, false), "mnist_flax (features_only)");
    assert_eq!(saved_model_main::savedmodel_dir(mnist_lib::ModelKind::Flax, true, "/tmp/models", 3, true), "/tmp/models/mnist_flax/3");
    assert_eq!(saved_model_main::signature_plan(-1).unwrap().polymorphic_shapes.as_deref(), Some("(batch, ...)"));
    assert_eq!(saved_model_main::signature_plan(1).unwrap().input_signatures.len(), 3);
    let error = saved_model_main::validate_serving_batch_size(0).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    let error = saved_model_lib::convert_and_save_model(saved_model_lib::SavedModelRequest {
        model_dir: "/tmp/models".to_owned(),
        input_signatures: vec![],
        polymorphic_shapes: None,
        with_gradient: false,
        compile_model: true,
    }).unwrap_err();
    assert_eq!(error.to_string(), "At least one input_signature must be given");
}

#[test]
fn saved_model_accelerators_keras_and_serving_keep_boundaries() {
    assert_eq!(saved_model_main::tf_accelerator_and_tolerances("GPU").unwrap().rtol, 1e-4);
    assert_eq!(keras_reuse_main::contract(mnist_lib::ModelKind::PureJax).batch_size, 128);
    assert!(serving::model_server_request::validate_request(16, 3).is_err());
    let request = serving::model_server_request::request(
        serving::model_server_request::Transport::Http,
        "mnist_flax",
        "localhost:8501",
        4,
        16,
    ).unwrap();
    assert_eq!(request.model_spec_name, "mnist_flax");
    assert_eq!(serving::model_server_request::http_error_message(503, "down"), "Received error response 503 from model server: down");
}
