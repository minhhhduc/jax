//! ROCm PJRT plugin frontend contracts.

use std::path::{Path, PathBuf};

use super::{registration, PluginRegistration};

pub mod plugin_setup;
pub mod rocm_version;
pub mod setup;

pub const MIN_SHM_SIZE_MB: u64 = 64;
pub const PLUGIN_PACKAGES: &[&str] = &[
    "jax_rocm10_plugin",
    "jax_rocm7_plugin",
    "jax_rocm60_plugin",
    "jaxlib.rocm",
];

pub fn _get_library_path(package_dir: impl AsRef<Path>) -> Option<PathBuf> {
    let path = package_dir.as_ref().join("xla_rocm_plugin.so");
    path.exists().then_some(path)
}

pub fn initialize(
    package_dir: impl AsRef<Path>,
    gpu_count: usize,
    shm_size_mb: Option<u64>,
) -> Result<Option<PluginRegistration>, String> {
    let Some(path) = _get_library_path(package_dir) else {
        return Ok(None);
    };
    if gpu_count == 0 {
        return Err("No AMD GPUs were found, skipping ROCm plugin initialization".to_owned());
    }
    let _warn_low_shm = gpu_count > 1 && shm_size_mb.is_some_and(|size| size <= MIN_SHM_SIZE_MB);
    Ok(Some(registration("rocm", path, "ROCM")))
}
