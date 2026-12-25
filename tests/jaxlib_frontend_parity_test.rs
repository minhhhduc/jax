//! Python-free checks of jaxlib plugin selection and custom-call metadata.
use jaxlib::{
    gpu_rnn::RnnCallContract,
    gpu_solver, gpu_sparse, lapack,
    plugin_support::{PluginSubmodule, check_plugin_version, import_from_plugin},
};
fn module(name: &str, version: Option<&str>) -> PluginSubmodule {
    PluginSubmodule {
        plugin_module: name.into(),
        submodule_name: "_solver".into(),
        version: version.map(String::from),
    }
}
#[test]
fn relative_plugin_precedes_wheels() {
    for (family, wheel) in [
        ("cuda", "jax_cuda13_plugin"),
        ("rocm", "jax_rocm10_plugin"),
        ("oneapi", "jax_oneapi_plugin"),
    ] {
        let local = module(&format!(".{family}"), None);
        let installed = [module(wheel, Some("0.12.1")), local.clone()];
        assert_eq!(
            import_from_plugin(family, "_solver", true, "0.12.1", &installed).unwrap(),
            Some(local)
        );
    }
}
#[test]
fn fallback_after_version_mismatch() {
    let installed = [
        module("jax_cuda12_plugin", None),
        module("jax_cuda13_plugin", Some("0.11")),
    ];
    for (check, index) in [(true, 0), (false, 1)] {
        assert_eq!(
            import_from_plugin("cuda", "_solver", check, "0.12", &installed)
                .unwrap()
                .as_ref(),
            Some(&installed[index])
        );
    }
}
#[test]
fn version_stops_at_first_incomplete_component() {
    assert!(check_plugin_version("cuda", "1.2", "1.2..3").unwrap());
}
#[test]
fn version_components_are_python_integers() {
    let v = "1.18446744073709551616";
    assert!(check_plugin_version("cuda", v, v).unwrap());
}
#[test]
fn version_suffix_and_tuple_length() {
    assert!(check_plugin_version("cuda", "1.2rc1", "1.2+vendor").unwrap());
    assert!(!check_plugin_version("cuda", "1.2", "1.2.0").unwrap());
    assert_eq!(
        check_plugin_version("cuda", "1.2", "v2")
            .unwrap_err()
            .to_string(),
        "Unable to parse version string 'v2'"
    );
}
#[test]
fn rocm_skips_version_parsing_for_known_wheels_only() {
    for n in ["jax_rocm10_plugin", "jax_rocm7_plugin", "jax_rocm60_plugin"] {
        assert!(check_plugin_version(n, "invalid", "").unwrap());
    }
    assert!(check_plugin_version("jax_rocm99_plugin", "invalid", "").is_err());
}
#[test]
fn lapack_prefixes() {
    for (dtype, prefix) in [
        ("float32", "s"),
        ("float64", "d"),
        ("complex64", "c"),
        ("complex128", "z"),
    ] {
        assert_eq!(
            lapack::build_lapack_fn_target("getrf_ffi", dtype).unwrap(),
            format!("lapack_{prefix}getrf_ffi")
        );
    }
}
#[test]
fn lapack_normalizes_numpy_dtype_codes() {
    for (dtype, prefix) in [("f4", "s"), ("f8", "d"), ("c8", "c"), ("c16", "z")] {
        assert_eq!(
            lapack::build_lapack_fn_target("getrf_ffi", dtype).unwrap(),
            format!("lapack_{prefix}getrf_ffi")
        );
    }
}
#[test]
fn lapack_unsupported_dtype_diagnostic() {
    assert_eq!(
        lapack::build_lapack_fn_target("getrf_ffi", "int32").unwrap_err(),
        "Unsupported dtype int32 for LAPACK operations. Supported dtypes are float32, float64, complex64, complex128. Please cast the input to a supported type."
    );
}
#[test]
fn rnn_targets() {
    for platform in ["cu", "hip"] {
        for backward in [false, true] {
            let call = RnnCallContract {
                platform: platform.into(),
                backward,
                api_version: 1,
            };
            let suffix = if backward { "_bwd" } else { "" };
            assert_eq!(
                call.target_name().unwrap(),
                format!("{platform}dnn_rnn{suffix}_ffi")
            );
        }
    }
}
#[test]
fn solver_registration_and_sparse_partitionability() {
    for (name, version, partitionable) in [
        ("cusparse_gtsv2_ffi", 1, true),
        ("hipsolver_getrf_ffi", 1, false),
        ("gtsv2_ffi_v2", 0, false),
        ("ffi", 0, false),
    ] {
        assert_eq!(gpu_solver::registration_api_version(name), version);
        assert_eq!(
            gpu_sparse::is_batch_partitionable_target(name),
            partitionable
        );
    }
}
