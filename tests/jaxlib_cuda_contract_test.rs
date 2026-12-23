use jaxlib::cuda;

#[test]
fn cuda_registration_modules_preserve_native_targets() {
    assert_eq!(cuda::_hybrid::registrations().len(), 3);
    assert_eq!(cuda::_linalg::registrations()[0].target, "cu_lu_pivots_to_permutation");
    assert_eq!(cuda::_math::registrations()[1].target, "cu_lgamma_ffi");
    assert_eq!(cuda::_prng::registrations()[0].target, "cu_threefry2x32_ffi");
    assert_eq!(cuda::_rnn::registrations()[0].target, "cudnn_rnn_ffi_v2");
    assert_eq!(cuda::_solver::registrations().len(), 13);
    assert_eq!(cuda::_sparse::registrations().len(), 9);
    assert_eq!(cuda::_triton::registrations()[0].target, "triton_kernel_call_ffi");
}

#[test]
fn cuda_descriptors_and_unavailable_boundaries_are_explicit() {
    let kernel = cuda::_triton::TritonKernel::new(
        "k", 4, 1, 0, "ptx", "ttir", 90, None, None,
    );
    let parameter = cuda::_triton::create_scalar_parameter(1_i64, "i32");
    let call = cuda::_triton::TritonKernelCall::new(kernel, [1, 1, 1], vec![parameter]);
    assert_eq!(call.grid, [1, 1, 1]);
    assert_eq!(cuda::_triton::get_serialized_metadata(b"meta"), b"meta");
    assert_eq!(cuda::cuda_plugin_extension::get_device_ordinal(0).unwrap(), 0);
    assert!(cuda::_versions::cuda_device_count().is_err());
    assert!(cuda::_rnn::compute_rnn_workspace_reserve_space_sizes(
        1, 1, 1, 1, 1, 0.0, false, true
    )
    .is_err());
}
