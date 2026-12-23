//! oneAPI PJRT plugin frontend contracts.

use std::path::{Path, PathBuf};

use super::{registration, PluginRegistration};

pub mod plugin_setup;
pub mod setup;

pub const PLUGIN_PACKAGES: &[&str] = &["jax_oneapi_plugin", "jax_oneapi_pjrt", "jaxlib.oneapi"];

pub fn _load_oneapi_plugin_extension() -> &'static [&'static str] {
    PLUGIN_PACKAGES
}

pub fn _get_library_path(package_dir: impl AsRef<Path>, runfiles_dir: Option<&Path>) -> Option<PathBuf> {
    let package_dir = package_dir.as_ref();
    let installed = package_dir.join("xla_oneapi_plugin.so");
    if installed.exists() {
        return Some(installed);
    }
    let local = package_dir.join("pjrt_c_api_gpu_plugin.so");
    if local.exists() {
        return Some(local);
    }
    runfiles_dir
        .map(|root| root.join("__main__/jax_plugins/oneapi/pjrt_c_api_gpu_plugin.so"))
        .filter(|path| path.exists())
}

pub fn initialize(
    package_dir: impl AsRef<Path>,
    runfiles_dir: Option<&Path>,
) -> Option<PluginRegistration> {
    _get_library_path(package_dir, runfiles_dir)
        .map(|path| registration("oneapi", path, "SYCL"))
}
