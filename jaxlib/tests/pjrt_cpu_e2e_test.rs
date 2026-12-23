#![cfg(unix)]

use std::path::PathBuf;

use jaxlib::pjrt_client::PjrtClient;
use jaxlib::pjrt_loader::PjrtApiLoader;
use jaxlib::pjrt_plugin::initialize_pjrt_plugin;

const DEFAULT_CPU_PLUGIN: &str = "/root/pjrt_c_api_cpu_plugin.so";
const DEFAULT_XLA_FLAGS: &str = "--xla_force_host_platform_device_count=4";

fn cpu_plugin_path() -> PathBuf {
    std::env::var_os("PJRT_CPU_PLUGIN_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CPU_PLUGIN))
}

fn ensure_xla_flags() {
    if std::env::var_os("XLA_FLAGS").is_none() {
        // SAFETY: This single-purpose integration binary sets the process
        // configuration before loading PJRT and creates no concurrent threads.
        unsafe { std::env::set_var("XLA_FLAGS", DEFAULT_XLA_FLAGS) };
    }
}

#[test]
fn cpu_pjrt_plugin_loads_and_exposes_addressable_devices() {
    ensure_xla_flags();
    let path = cpu_plugin_path();
    assert!(path.is_file(), "PJRT CPU plugin not found: {}", path.display());

    // SAFETY: The path is an explicitly supplied trusted PJRT C API plugin;
    // the loader validates the table before retaining any callback.
    let loader = unsafe { PjrtApiLoader::load(&path) }.expect("load PJRT CPU plugin");
    loader.pin_for_process();
    assert!(loader.is_pinned());

    let api = loader.api().expect("open PJRT API view");
    // SAFETY: The loader keeps the validated API table and native library live.
    unsafe { initialize_pjrt_plugin(&api) }.expect("initialize PJRT CPU plugin");
    // SAFETY: The client uses the same validated, pinned API view and no
    // provider callbacks are needed for a local CPU client.
    let client = unsafe { PjrtClient::create(&api, &[], None) }.expect("create PJRT CPU client");

    assert_eq!(client.platform().expect("read platform"), "cpu");
    let devices = client.addressable_devices().expect("list addressable devices");
    assert!(!devices.is_empty(), "PJRT CPU plugin returned no addressable devices");
    assert!(devices.iter().all(|device| device.is_addressable().unwrap_or(false)));
}
