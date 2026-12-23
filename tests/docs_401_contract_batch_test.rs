use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;
use jax::docs::docs_401 as docs;

#[test]
fn docs_401_directory_contract_is_complete() {
    let contract = docs::docs_401_contract();
    assert!(contract.ffi_descriptors && contract.ffi_transform_rules);
    assert!(contract.platform_selection && contract.deprecated_vmap_method);
    assert!(contract.cute_launch_descriptors && contract.static_scalar_params);
    assert!(contract.sharding && contract.export && contract.native_kernel_boundary);
    assert_eq!(docs::DOCS_401.len(), 2);
    assert!(docs::docs_401_exported("jax.ffi.ffi_call"));
    assert!(docs::docs_401_exported("cute.jit"));
    assert!(docs::docs_401_exported("jax.export"));
}

#[test]
fn ffi_frontend_descriptors_preserve_source_validation_and_platforms() {
    docs::register_rms_norm_targets();
    assert_eq!(docs::lookup_ffi_target("rms_norm").as_deref(), Some("cpu"));
    assert_eq!(docs::DEFAULT_FFI_PLATFORM, "cpu");

    let input = docs::FfiArraySpec::new([8, 4], DType::Float32);
    let call = docs::rms_norm_call(&input).unwrap();
    assert_eq!(call.options.target_name, "rms_norm");
    assert_eq!(call.output_count, 1);
    assert_eq!(docs::rms_norm_fwd_call(&input).unwrap().output_count, 2);
    assert_eq!(docs::target_for_platform("cuda").unwrap(), "rms_norm_cuda");
    assert_eq!(docs::target_for_platform("tpu").unwrap_err().source_class(), Some(SourceErrorClass::KeyError));

    let wrong = docs::FfiArraySpec::new([8, 4], DType::Float64);
    assert_eq!(docs::rms_norm_call(&wrong).unwrap_err().source_class(), Some(SourceErrorClass::ValueError));

    let mut options = docs::FfiCallOptions::new("rms_norm");
    options.set_vmap_method(Some("broadcast_all")).unwrap();
    let descriptor = options.descriptor(1, 1, None, None, Vec::new()).unwrap();
    assert_eq!(descriptor.options.vmap_method.as_deref(), Some("broadcast_all"));
}

#[test]
fn cute_frontend_builds_launch_descriptors_without_gpu_execution() {
    let tensor = |shape: &[usize]| docs::CuteTensor::new(shape.to_vec(), DType::Float32);
    let a = tensor(&[1, 128, 4]);
    let vector = docs::launch_vector_add(7, &a, &a, &a).unwrap();
    assert_eq!(vector.kernel.kind, docs::KernelKind::VectorAdd);
    assert_eq!(vector.grid, [4, 1, 1]);
    assert_eq!(vector.block, [128, 1, 1]);

    let relu = docs::launch_relu(1, &tensor(&[513]), &tensor(&[513]), 513).unwrap();
    assert_eq!(relu.grid, [3, 1, 1]);
    assert_eq!(relu.block, [256, 1, 1]);

    let gemm = docs::launch_gemm(
        2,
        &tensor(&[128 * 64]),
        &tensor(&[64 * 65]),
        &tensor(&[128 * 65]),
        128,
        65,
        64,
    )
    .unwrap();
    assert_eq!(gemm.kernel.kind, docs::KernelKind::Gemm);
    assert_eq!(gemm.grid, [2, 2, 1]);
    assert_eq!(docs::split_keys(9).take(2).collect::<Vec<_>>(), vec![
        docs::SplitKey { seed: 9, index: 0 },
        docs::SplitKey { seed: 9, index: 1 },
    ]);
}
