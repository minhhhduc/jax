use std::ffi::OsString;
use std::sync::Mutex;

use jax::_src::xla_bridge::{
    BackendRegistration, BackendRegistry, CPU_DEVICE_COUNT_OPTION, DEFAULT_NUM_CPU_DEVICES,
    JAX_NUM_CPU_DEVICES_ENV, PJRT_PLUGIN_PATH_ENV, PjrtBackend, XlaBridgeError,
    canonicalize_platform, default_backend_plugin_path, expand_platform_alias,
    get_num_nodes_from_gpu_topology, get_pjrt_plugin_config, is_cpu_plugin_path, is_known_platform,
    jax_num_cpu_devices, known_platforms, parse_jax_num_cpu_devices, parse_pjrt_plugin_config,
    parse_pjrt_plugin_names_and_library_paths, resolve_cpu_client_options,
    resolve_cpu_client_options_from_env, resolve_pjrt_plugin_config,
    resolve_pjrt_plugin_configs_from_env,
};
use jaxlib::pjrt_plugin::{PjrtNamedValueInput, PjrtNamedValueValue};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvVarGuard {
    key: &'static str,
    previous: Option<OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: Option<&str>) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: All tests touching `JAX_NUM_CPU_DEVICES` hold `ENV_LOCK`.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
        Self { key, previous }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: All tests touching `JAX_NUM_CPU_DEVICES` hold `ENV_LOCK`.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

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
fn cpu_client_options_follow_upstream_jax_num_cpu_devices_precedence() {
    assert_eq!(DEFAULT_NUM_CPU_DEVICES, -1);
    assert_eq!(parse_jax_num_cpu_devices(None).unwrap(), -1);
    assert_eq!(parse_jax_num_cpu_devices(Some("-1")).unwrap(), -1);
    assert_eq!(parse_jax_num_cpu_devices(Some("0")).unwrap(), 0);
    assert_eq!(parse_jax_num_cpu_devices(Some(" 2 ")).unwrap(), 2);
    assert_eq!(parse_jax_num_cpu_devices(Some("+4")).unwrap(), 4);

    // Default (-1) and explicit negative values omit `cpu_device_count` so XLA
    // resolves `XLA_FLAGS=--xla_force_host_platform_device_count` natively.
    assert!(resolve_cpu_client_options_from_env(&[], None).unwrap().is_empty());
    assert!(
        resolve_cpu_client_options_from_env(&[], Some("-1"))
            .unwrap()
            .is_empty()
    );
    assert!(
        resolve_cpu_client_options_from_env(&[], Some("-3"))
            .unwrap()
            .is_empty()
    );

    // Non-negative `JAX_NUM_CPU_DEVICES` appends `cpu_device_count`.
    let with_env = resolve_cpu_client_options_from_env(&[], Some("2")).unwrap();
    assert_eq!(
        with_env,
        vec![PjrtNamedValueInput::new(
            CPU_DEVICE_COUNT_OPTION.to_vec(),
            PjrtNamedValueValue::Int64(2),
        )]
    );
    let with_zero = resolve_cpu_client_options_from_env(&[], Some("0")).unwrap();
    assert_eq!(
        with_zero,
        vec![PjrtNamedValueInput::new(
            CPU_DEVICE_COUNT_OPTION.to_vec(),
            PjrtNamedValueValue::Int64(0),
        )]
    );

    // Existing unrelated options are preserved alongside `cpu_device_count`.
    let extra = vec![PjrtNamedValueInput::new(
        b"mode".to_vec(),
        PjrtNamedValueValue::String(b"async".to_vec()),
    )];
    let with_extra = resolve_cpu_client_options_from_env(&extra, Some("2")).unwrap();
    assert_eq!(with_extra.len(), 2);
    assert_eq!(with_extra[0], extra[0]);
    assert_eq!(
        with_extra[1],
        PjrtNamedValueInput::new(
            CPU_DEVICE_COUNT_OPTION.to_vec(),
            PjrtNamedValueValue::Int64(2),
        )
    );

    // Caller-supplied `cpu_device_count` always wins untouched.
    let caller_override = vec![PjrtNamedValueInput::new(
        CPU_DEVICE_COUNT_OPTION.to_vec(),
        PjrtNamedValueValue::Int64(8),
    )];
    assert_eq!(
        resolve_cpu_client_options_from_env(&caller_override, Some("2")).unwrap(),
        caller_override
    );
    assert_eq!(
        resolve_cpu_client_options_from_env(&caller_override, None).unwrap(),
        caller_override
    );
}

#[test]
fn invalid_jax_num_cpu_devices_returns_upstream_error() {
    for invalid in ["", "   ", "abc", "2.5", "999999999999999999999999"] {
        let error = resolve_cpu_client_options_from_env(&[], Some(invalid)).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("Invalid value \"{invalid}\" for JAX flag jax_num_cpu_devices")
        );
    }
}

#[test]
fn cpu_plugin_path_detection_excludes_non_cpu_plugins() {
    assert!(is_cpu_plugin_path("/root/pjrt_c_api_cpu_plugin.so"));
    assert!(is_cpu_plugin_path(r"C:\plugins\pjrt_c_api_cpu_plugin.dll"));
    assert!(is_cpu_plugin_path("libpjrt_cpu.dylib"));
    assert!(is_cpu_plugin_path("libcpu.so"));
    assert!(is_cpu_plugin_path("cpu.so"));

    assert!(!is_cpu_plugin_path("/root/pjrt_c_api_gpu_plugin.so"));
    assert!(!is_cpu_plugin_path("/root/pjrt_c_api_cuda_plugin.so"));
    assert!(!is_cpu_plugin_path("/root/pjrt_c_api_rocm_plugin.so"));
    assert!(!is_cpu_plugin_path("/home/cpu_user/libtpu.so"));
    assert!(!is_cpu_plugin_path("nonexistent_pjrt_plugin_12345.so"));
}

#[test]
fn env_jax_num_cpu_devices_controls_cpu_option_resolution_without_polluting_non_cpu() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    {
        let _guard = EnvVarGuard::set(JAX_NUM_CPU_DEVICES_ENV, None);
        assert_eq!(jax_num_cpu_devices().unwrap(), -1);
        assert!(resolve_cpu_client_options(&[]).unwrap().is_empty());
    }

    {
        let _guard = EnvVarGuard::set(JAX_NUM_CPU_DEVICES_ENV, Some("2"));
        assert_eq!(jax_num_cpu_devices().unwrap(), 2);
        assert_eq!(
            resolve_cpu_client_options(&[]).unwrap(),
            vec![PjrtNamedValueInput::new(
                CPU_DEVICE_COUNT_OPTION.to_vec(),
                PjrtNamedValueValue::Int64(2),
            )]
        );
        let caller = vec![PjrtNamedValueInput::new(
            CPU_DEVICE_COUNT_OPTION.to_vec(),
            PjrtNamedValueValue::Int64(4),
        )];
        assert_eq!(resolve_cpu_client_options(&caller).unwrap(), caller);
    }

    {
        let _guard = EnvVarGuard::set(JAX_NUM_CPU_DEVICES_ENV, Some("not-an-int"));
        let err = jax_num_cpu_devices().unwrap_err();
        assert_eq!(
            err.to_string(),
            "Invalid value \"not-an-int\" for JAX flag jax_num_cpu_devices"
        );

        // CPU plugin load validates `JAX_NUM_CPU_DEVICES` cleanly.
        let cpu_err = unsafe { PjrtBackend::load("nonexistent_pjrt_c_api_cpu_plugin.so") }
            .err()
            .expect("invalid JAX_NUM_CPU_DEVICES must fail CPU load");
        assert_eq!(
            cpu_err.to_string(),
            "Invalid value \"not-an-int\" for JAX flag jax_num_cpu_devices"
        );

        // Non-CPU plugin load is not polluted by `JAX_NUM_CPU_DEVICES`.
        let cuda_err = unsafe { PjrtBackend::load("nonexistent_pjrt_c_api_cuda_plugin.so") }
            .err()
            .expect("missing non-CPU plugin must fail in loader");
        assert!(
            cuda_err.to_string().contains("xla_bridge loader error"),
            "unexpected non-CPU error: {cuda_err}"
        );
    }
}

#[test]
fn optional_live_plugin_initializes_and_reports_devices() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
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
