use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;
use jax::_src::ffi_examples::{
    legacy_vmap_call, register_rms_norm_targets, rms_norm_bwd_call, rms_norm_call,
    rms_norm_fwd_call, rms_norm_fwd_outputs, rms_norm_transform_contract,
    sharded_rms_norm_call, target_for_platform, FfiArraySpec,
};
use jax::ffi::lookup_ffi_target;

#[test]
fn rms_norm_descriptors_preserve_dtype_and_output_contracts() {
    register_rms_norm_targets();
    assert_eq!(lookup_ffi_target("rms_norm").as_deref(), Some("cpu"));

    let input = FfiArraySpec::new([8, 4], DType::Float32);
    assert_eq!(rms_norm_call(&input).unwrap().options.target_name, "rms_norm");
    assert_eq!(rms_norm_call(&input).unwrap().output_count, 1);
    assert_eq!(rms_norm_fwd_call(&input).unwrap().output_count, 2);
    assert_eq!(
        rms_norm_fwd_outputs(&input).unwrap(),
        vec![input.clone(), FfiArraySpec::new([8], DType::Float32)]
    );

    let wrong = FfiArraySpec::new([8, 4], DType::Float64);
    assert_eq!(rms_norm_call(&wrong).unwrap_err().source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn rms_norm_backward_validates_residual_and_cotangent_shapes() {
    let input = FfiArraySpec::new([8, 4], DType::Float32);
    let residual = FfiArraySpec::new([8], DType::Float32);
    let call = rms_norm_bwd_call(&residual, &input, &input).unwrap();
    assert_eq!(call.options.target_name, "rms_norm_bwd");
    assert_eq!(call.input_count, 3);

    let bad = FfiArraySpec::new([7], DType::Float32);
    assert!(rms_norm_bwd_call(&bad, &input, &input).is_err());
}

#[test]
fn platform_selection_and_sharding_keep_cpu_cuda_frontend_contracts() {
    let input = FfiArraySpec::new([8, 4], DType::Float32);
    assert_eq!(target_for_platform("cpu").unwrap(), "rms_norm");
    assert_eq!(target_for_platform("cuda").unwrap(), "rms_norm_cuda");
    assert_eq!(target_for_platform("tpu").unwrap_err().source_class(), Some(SourceErrorClass::KeyError));
    assert_eq!(sharded_rms_norm_call(&input, "cuda").unwrap().options.target_name, "rms_norm_cuda");
}

#[test]
fn transformation_and_legacy_vmap_contracts_match_source_limits() {
    let contract = rms_norm_transform_contract();
    assert!(contract.vjp && contract.jvp && contract.batch && contract.first_order_only);
    let input = FfiArraySpec::new([8, 4], DType::Float32);
    assert_eq!(
        legacy_vmap_call(&input, "broadcast_all").unwrap().options.vmap_method.as_deref(),
        Some("broadcast_all")
    );
    assert!(legacy_vmap_call(&input, "invalid").is_err());
}
