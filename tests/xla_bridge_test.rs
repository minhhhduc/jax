use jax::_src::xla_bridge::{PJRT_PLUGIN_PATH_ENV, PjrtBackend, default_backend_plugin_path};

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
