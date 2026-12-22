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

#[test]
fn plugin_submodule_resolution_preserves_candidate_order_and_version_gate() {
    let installed = [
        plugin_support::PluginSubmodule {
            plugin_module: "jax_cuda13_plugin".into(),
            submodule_name: "_solver".into(),
            version: Some("0.12.0".into()),
        },
        plugin_support::PluginSubmodule {
            plugin_module: "jax_cuda12_plugin".into(),
            submodule_name: "_solver".into(),
            version: Some("0.12.1".into()),
        },
    ];
    let resolved = plugin_support::import_from_plugin(
        "cuda",
        "_solver",
        true,
        "0.12.1",
        &installed,
    )
    .unwrap()
    .unwrap();
    assert_eq!(resolved.plugin_module, "jax_cuda12_plugin");
    assert!(plugin_support::import_from_plugin("cuda", "_missing", true, "0.12.1", &installed)
        .unwrap()
        .is_none());
}

#[test]
fn optional_plugin_frontends_preserve_paths_metadata_and_version_checks() {
    let root = std::env::temp_dir().join(format!("rust-jax-plugins-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("xla_cuda_plugin.so"), []).unwrap();
    let cuda = jax::jax_plugins::cuda::initialize(&root, None).unwrap();
    assert_eq!(cuda.name, "cuda");
    assert_eq!(cuda.platform_name, "CUDA");
    assert_eq!(
        jax::jax_plugins::cuda::plugin_setup::package_name("12"),
        "jax_cuda12_plugin"
    );
    assert_eq!(
        jax::jax_plugins::oneapi::plugin_setup::RUNTIME_VERSIONS
            .iter()
            .find(|(name, _)| *name == "mkl")
            .unwrap()
            .1,
        "==2025.1.0"
    );
    assert_eq!(
        jax::jax_plugins::rocm::rocm_version::_rocm_version_from_wheel_suffix(
            "0.12.1+devrocm7.14"
        ),
        Some("7.14".to_owned())
    );
    assert_eq!(
        jax::jax_plugins::rocm::rocm_version::detect_rocm_version("/opt/rocm", Some("10")),
        "10"
    );
    let issue = jax::jax_plugins::cuda::_check_cuda_versions(
        &[jax::jax_plugins::cuda::CudaVersionComponent {
            name: "CUDA".to_owned(),
            runtime_version: Some(1200),
            build_version: 12010,
            scale_for_comparison: 10,
            minimum_supported: None,
        }],
        false,
        false,
    )
    .unwrap();
    assert_eq!(issue.len(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn plugin_setup_contracts_preserve_source_metadata_and_dependency_order() {
    assert_eq!(
        jax::jax_plugins::cuda::setup::entry_point("12"),
        "xla_cuda12 = jax_plugins.xla_cuda12"
    );
    assert_eq!(
        jax::jax_plugins::rocm::setup::entry_point("7"),
        "xla_rocm7 = jax_plugins.xla_rocm7"
    );
    assert_eq!(
        jax::jax_plugins::oneapi::setup::ENTRY_POINT,
        "xla_oneapi = jax_plugins.xla_oneapi"
    );
    assert_eq!(
        jax::jax_plugins::cuda::plugin_setup::cuda_extra_requirements(
            "13",
            "-cu13",
            &[("cublas", "==1"), ("cudnn", "==2")],
        )
        .last()
        .map(String::as_str),
        Some("nvidia-nvvm")
    );
    assert!(jax::jax_plugins::oneapi::plugin_setup::runtime_requirements()
        .iter()
        .any(|requirement| requirement == "mkl==2025.1.0"));
    assert_eq!(
        jax::jax_plugins::oneapi::plugin_setup::install_requires("0.12.1"),
        "jax-oneapi-pjrt==0.12.1"
    );
    assert_eq!(
        jax::jax_plugins::rocm::plugin_setup::install_requires(7, "0.12.1"),
        "jax-rocm7-pjrt==0.12.1"
    );
    assert!(jax::jax_plugins::rocm::plugin_setup::extra_requirements(7)
        .iter()
        .any(|requirement| requirement == "rocm[device-gfx950]>=7.14,<8"));
}

#[test]
fn cuda_validation_contract_preserves_alias_and_skip_policy() {
    assert!(jax::jax_plugins::cuda::should_validate_cuda(None, false));
    assert!(!jax::jax_plugins::cuda::should_validate_cuda(Some("cpu"), false));
    assert!(jax::jax_plugins::cuda::should_validate_cuda(Some("gpu"), false));
    assert!(!jax::jax_plugins::cuda::should_validate_cuda(Some("cuda"), true));
    assert_eq!(jax::jax_plugins::cuda::_load_nvidia_libraries().len(), 18);
}

#[test]
fn cuda_version_issue_contract_preserves_source_error_metadata() {
    let issues = jax::jax_plugins::cuda::_check_cuda_versions(
        &[jax::jax_plugins::cuda::CudaVersionComponent {
            name: "cuBLAS".to_owned(),
            runtime_version: Some(1200),
            build_version: 120900,
            scale_for_comparison: 100,
            minimum_supported: None,
        }],
        false,
        false,
    )
    .unwrap();
    assert_eq!(issues[0].minimum_supported, Some(1209));
    assert!(!issues[0].passed);
    assert!(issues[0]
        .message
        .contains("The local installation version must be no lower than 1209."));
}
