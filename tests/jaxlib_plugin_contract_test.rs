use jaxlib::{
    gpu_solver, gpu_sparse, gpu_triton, lapack,
    plugin_support::{self, PluginSupportError},
};

#[test]
fn plugin_module_and_gpu_registration_contracts_match_source() {
    assert_eq!(
        plugin_support::plugin_module_names("cuda").unwrap(),
        &["jax_cuda13_plugin", "jax_cuda12_plugin"]
    );
    assert!(matches!(
        plugin_support::plugin_module_names("unknown"),
        Err(PluginSupportError::UnknownPlugin(_))
    ));
    assert_eq!(gpu_solver::registration_platforms(), &["CUDA", "ROCM", "ONEAPI"]);
    assert_eq!(gpu_solver::registration_api_version("foo_ffi"), 1);
    assert_eq!(gpu_solver::registration_api_version("foo"), 0);
    assert!(gpu_solver::has_magma() == false);
    assert_eq!(gpu_sparse::registration_platforms(), &["CUDA", "ROCM"]);
    assert!(gpu_sparse::is_batch_partitionable_target("gtsv2_ffi"));
    assert!(!gpu_sparse::is_batch_partitionable_target("gtsv2"));
    assert_eq!(gpu_triton::custom_call_target(), "triton_kernel_call");
    assert_eq!(gpu_triton::registration_api_version(), 1);
}

#[test]
fn lapack_dtype_contract_preserves_source_prefixes() {
    assert_eq!(lapack::build_lapack_fn_target("geqrf", "float32").unwrap(), "lapack_sgeqrf");
    assert_eq!(lapack::build_lapack_fn_target("geqrf", "complex128").unwrap(), "lapack_zgeqrf");
    assert!(lapack::build_lapack_fn_target("geqrf", "int32").is_err());
    assert!(lapack::has_lapack_export("prepare_lapack_call"));
}

#[test]
fn plugin_version_contract_matches_rocm_bypass_and_exact_versions() {
    assert_eq!(
        plugin_support::check_plugin_version("jax_cuda12_plugin", "0.12.1", "0.12.1").unwrap(),
        true
    );
    assert_eq!(
        plugin_support::check_plugin_version("jax_cuda12_plugin", "0.12.1", "0.12.2").unwrap(),
        false
    );
    assert_eq!(
        plugin_support::check_plugin_version("jax_rocm10_plugin", "0.12.1", "0.1").unwrap(),
        true
    );
    assert!(matches!(
        plugin_support::check_plugin_version("jax_cuda12_plugin", "dev", "0.12.1"),
        Err(PluginSupportError::UnableToParseVersion(_))
    ));
}
