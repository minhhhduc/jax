use jax::_src::xla_bridge::{
    BackendRegistration, BackendRegistry, PJRT_PLUGIN_PATH_ENV, PjrtBackend, XlaBridgeError,
    canonicalize_platform, default_backend_plugin_path, expand_platform_alias,
    get_num_nodes_from_gpu_topology, get_pjrt_plugin_config, is_known_platform, known_platforms,
    parse_pjrt_plugin_config, parse_pjrt_plugin_names_and_library_paths,
    resolve_pjrt_plugin_config, resolve_pjrt_plugin_configs_from_env,
};
use jaxlib::pjrt_plugin::PjrtNamedValueValue;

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
    assert_eq!(get_num_nodes_from_gpu_topology("2x3xignored").unwrap(), 6);
    let error = get_num_nodes_from_gpu_topology("2x3").unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Mock topology must be of the form")
    );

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
    assert_eq!(
        canonicalize_platform("gpu", &["rocm".to_owned(), "cuda".to_owned()]).unwrap(),
        "cuda"
    );
    assert!(canonicalize_platform("gpu", &["cpu".to_owned()]).is_err());
}

#[test]
fn plugin_registration_contracts_parse_paths_and_name_values() {
    let separator = if cfg!(windows) { ';' } else { ':' };
    let entries = parse_pjrt_plugin_names_and_library_paths(&format!(
        "cpu{separator}/root/cpu.so,bad,cuda{separator}/root/old.so,cuda{separator}/root/new.so,rocm{separator}/root/a{separator}extra"
    ));
    assert_eq!(
        entries,
        vec![
            ("cpu".to_owned(), "/root/cpu.so".into()),
            ("cuda".to_owned(), "/root/new.so".into()),
        ]
    );

    let config = parse_pjrt_plugin_config(
        "plugin.json",
        r#"{"library_path":"/root/cpu.so","create_options":{
          "mode":"async","replicas":3,"tiles":[0,2],"ratio":1.5,"enabled":true
        }}"#,
    )
    .unwrap();
    assert_eq!(
        config.library_path,
        std::path::PathBuf::from("/root/cpu.so")
    );
    assert_eq!(config.create_options.len(), 5);
    assert!(config.create_options.iter().any(|option| {
        option.name == b"replicas" && option.value == PjrtNamedValueValue::Int64(3)
    }));
    assert!(config.create_options.iter().any(|option| {
        option.name == b"tiles" && option.value == PjrtNamedValueValue::Int64List(vec![0, 2])
    }));

    let plain = resolve_pjrt_plugin_config("/root/cpu.so").unwrap();
    assert!(plain.create_options.is_empty());

    let resolved = resolve_pjrt_plugin_configs_from_env(&format!(
        "cpu{separator}/root/cpu.so,cuda{separator}/root/cuda.so,cpu{separator}/root/new.so"
    ))
    .unwrap();
    assert_eq!(resolved.len(), 2);
    assert_eq!(resolved[0].0, "cpu");
    assert_eq!(
        resolved[0].1.library_path,
        std::path::PathBuf::from("/root/new.so")
    );
    assert_eq!(resolved[1].0, "cuda");
}

#[test]
fn plugin_config_file_preserves_missing_library_path_error() {
    let path = std::env::temp_dir().join(format!(
        "rust_jax_pjrt_plugin_{}_{}.json",
        std::process::id(),
        "missing-library"
    ));
    std::fs::write(&path, "{}").unwrap();
    let error = get_pjrt_plugin_config(&path).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert!(
        error
            .to_string()
            .contains("PJRT plugin config file should contain \"library_path\" field.")
    );
}

#[test]
fn plugin_config_rejects_numeric_values_not_representable_by_pjrt() {
    let integer = parse_pjrt_plugin_config(
        "plugin.json",
        r#"{"library_path":"/root/cpu.so","create_options":{"too_large":18446744073709551615}}"#,
    )
    .unwrap_err();
    assert!(integer.to_string().contains("integer must fit in int64"));

    let float = parse_pjrt_plugin_config(
        "plugin.json",
        r#"{"library_path":"/root/cpu.so","create_options":{"too_large":1e100}}"#,
    )
    .unwrap_err();
    assert!(float.to_string().contains("float must fit in float32"));
}

fn failing_backend_factory() -> Result<PjrtBackend, XlaBridgeError> {
    Err(XlaBridgeError::NoDefaultBackend)
}

#[test]
fn backend_registry_preserves_source_registration_and_failure_contracts() {
    let mut registry = BackendRegistry::new();
    registry
        .register_backend_factory(
            "cpu",
            BackendRegistration::new(failing_backend_factory, 0, true, false),
        )
        .unwrap();
    assert_eq!(registry.registered_platforms(), ["cpu".to_owned()]);
    assert!(!registry.backends_are_initialized());

    let error = registry.initialize(None).unwrap_err();
    assert_eq!(error.to_string(), "No backend is available");
    assert_eq!(
        registry.backend_errors().get("cpu").map(String::as_str),
        Some("No backend is available")
    );
    assert!(registry.default_backend().is_err());

    let error = registry.initialize(Some("cpu")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unable to initialize backend 'cpu'")
    );
    registry.clear_backends();
    assert_eq!(registry.registered_platforms(), ["cpu".to_owned()]);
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
