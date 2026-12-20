use jax::_src::xla_bridge::{
    PJRT_PLUGIN_PATH_ENV, PjrtBackend, canonicalize_platform, default_backend_plugin_path,
    expand_platform_alias, get_num_nodes_from_gpu_topology, is_known_platform, known_platforms,
};

#[test]
fn missing_plugin_path_returns_loader_error() {
    let err = unsafe { PjrtBackend::load("nonexistent_pjrt_plugin_12345.so") }
        .err()
        .expect("missing plugin must fail");
    assert!(
        err.to_string().contains("xla_bridge loader error"),
        "unexpected error: {err}"
    );
}

#[test]
fn platform_contracts_preserve_alias_and_topology_validation() {
    assert_eq!(get_num_nodes_from_gpu_topology("2x3x8").unwrap(), 6);
    assert_eq!(get_num_nodes_from_gpu_topology(" 2 x 3 x 8 ").unwrap(), 6);
    let error = get_num_nodes_from_gpu_topology("2x3").unwrap_err();
    assert!(error.to_string().contains("Mock topology must be of the form"));

    assert_eq!(
        expand_platform_alias("gpu"),
        ["cuda", "rocm", "oneapi"]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    );
    assert_eq!(expand_platform_alias("cpu"), ["cpu"].map(str::to_owned));

    let registered = vec!["custom".to_owned()];
    assert!(is_known_platform("custom", &registered));
    assert!(known_platforms(&registered).contains("gpu"));
    assert_eq!(
        canonicalize_platform("gpu", &["rocm".to_owned(), "cpu".to_owned()]).unwrap(),
        "rocm"
    );
    assert!(canonicalize_platform("gpu", &["cpu".to_owned()]).is_err());
}

#[test]
fn optional_live_plugin_initializes_and_reports_devices() {
    if std::env::var_os(PJRT_PLUGIN_PATH_ENV).is_none() {
        return;
    }
    let path = default_backend_plugin_path().expect("non-empty plugin path");
    let backend = unsafe { PjrtBackend::load(path) }.expect("load real PJRT plugin");
    assert!(backend.loader.is_pinned());
    let platform = backend.platform().expect("platform");
    assert!(!platform.is_empty());
    let count = backend.device_count().expect("device count");
    assert!(count >= 1);
    let local = backend.local_device_count().expect("local device count");
    assert!(local >= 1);
    let _ = backend.process_index().expect("process index");
}
