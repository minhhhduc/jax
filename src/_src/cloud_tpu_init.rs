//! Port of `jax/_src/cloud_tpu_init.py` (Cloud TPU environment helpers).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

static RUNNING_IN_CLOUD_TPU_VM: AtomicBool = AtomicBool::new(false);

/// Returns whether `cloud_tpu_init` detected a Cloud TPU VM environment.
pub fn running_in_cloud_tpu_vm() -> bool {
    RUNNING_IN_CLOUD_TPU_VM.load(Ordering::Relaxed)
}

/// Returns true if `JAX_FORCE_TPU_INIT` is present in the environment.
pub fn jax_force_tpu_init() -> bool {
    std::env::var_os("JAX_FORCE_TPU_INIT").is_some()
}

/// Resolves `TPU_LIBRARY_PATH` if set and pointing to an existing file.
pub fn get_tpu_library_path() -> Option<String> {
    let path_from_env = std::env::var("TPU_LIBRARY_PATH").ok()?;
    if Path::new(&path_from_env).is_file() {
        Some(path_from_env)
    } else {
        None
    }
}

/// Marks whether this process is running in a Cloud TPU VM.
pub fn set_running_in_cloud_tpu_vm(value: bool) {
    RUNNING_IN_CLOUD_TPU_VM.store(value, Ordering::Relaxed);
}

/// Parse the numeric prefix of a libtpu version (`_parse_version`).
pub fn parse_version(version: &str) -> Result<Vec<u32>, String> {
    let numeric = version
        .split_once("rc")
        .or_else(|| version.split_once("dev"))
        .map_or(version, |(prefix, _)| prefix);
    let numeric = numeric
        .chars()
        .take_while(|character| character.is_ascii_digit() || *character == '.')
        .collect::<String>();
    let numeric = numeric.trim_end_matches('.');
    if numeric.is_empty() {
        return Err(format!("Unable to parse version {version:?}"));
    }
    numeric
        .split('.')
        .map(|part| {
            part.parse::<u32>()
                .map_err(|_| format!("Unable to parse version {version:?}"))
        })
        .collect()
}

/// Compare two libtpu version strings without importing the Python package.
pub fn is_libtpu_version_at_least(actual: &str, required: &str) -> Result<bool, String> {
    Ok(parse_version(actual)? >= parse_version(required)?)
}
