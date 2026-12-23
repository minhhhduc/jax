#[path = "../docs/ffi.rs"]
mod docs_ffi;

use jax::_src::core::SourceErrorClass;
use jax::_src::ffi_examples::FfiArraySpec;
use jax::_src::dtypes::DType;

#[test]
fn notebook_constants_and_rms_norm_descriptors_match_cells() {
    assert_eq!(docs_ffi::XLA_FLAGS, "--xla_force_host_platform_device_count=4");
    assert_eq!(docs_ffi::INPUT_SHAPE, [8, 4]);
    assert_eq!(docs_ffi::TARGET_PLATFORM, Some("cpu"));
    assert_eq!(docs_ffi::TARGETS, ["rms_norm", "rms_norm_fwd", "rms_norm_bwd"]);

    let input = docs_ffi::float32_input(docs_ffi::INPUT_SHAPE);
    let call = docs_ffi::rms_norm(&input, 1e-5).unwrap();
    assert_eq!(call.descriptor.options.target_name, "rms_norm");
    assert_eq!(call.epsilon, docs_ffi::DEFAULT_EPSILON);
    assert_eq!(docs_ffi::rms_norm_fwd_output_specs(&input).unwrap(), vec![input.clone(), FfiArraySpec::new([8], DType::Float32)]);
}

#[test]
fn notebook_forward_backward_and_validation_preserve_source_contracts() {
    let input = docs_ffi::float32_input([8, 4]);
    let fwd = docs_ffi::rms_norm_fwd(&input, 2e-5).unwrap();
    assert_eq!(fwd.descriptor.options.target_name, "rms_norm_fwd");
    assert_eq!(fwd.descriptor.output_count, 2);
    let residual = FfiArraySpec::new([8], DType::Float32);
    let bwd = docs_ffi::rms_norm_bwd(&residual, &input, &input).unwrap();
    assert_eq!(bwd.options.target_name, "rms_norm_bwd");

    let wrong = FfiArraySpec::new([8, 4], DType::Float64);
    assert_eq!(docs_ffi::rms_norm(&wrong, 1e-5).unwrap_err().source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn notebook_hijax_transform_and_sharding_contracts_preserve_platform_dispatch() {
    let input = docs_ffi::float32_input([8, 4]);
    let transform = docs_ffi::transformation_contract();
    assert!(transform.vjp && transform.jvp && transform.batch && transform.first_order_only);
    assert_eq!(docs_ffi::sharded_rms_norm(&input, 1e-5, "cpu").unwrap().descriptor.options.target_name, "rms_norm");
    assert_eq!(docs_ffi::sharded_rms_norm(&input, 1e-5, "cuda").unwrap().descriptor.options.target_name, "rms_norm_cuda");
    assert_eq!(docs_ffi::sharded_rms_norm(&input, 1e-5, "tpu").unwrap_err().source_class(), Some(SourceErrorClass::KeyError));
    assert_eq!(docs_ffi::HLO_FORBIDDEN_SUBSTRING, "all-");
}
