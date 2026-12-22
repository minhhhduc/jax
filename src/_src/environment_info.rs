//! Port of `jax/_src/environment_info.py` (Python-free environment report).

use std::process::Command;

use crate::version;

/// Attempt to run `nvidia-smi` and return its UTF-8 stdout, or `None` on failure.
pub fn try_nvidia_smi() -> Option<String> {
    let output = Command::new("nvidia-smi").output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

/// Format local environment & JAX information (source `print_environment_info`).
///
/// When `return_string` is `false`, prints the report to stdout and returns `None`.
pub fn print_environment_info(return_string: bool) -> Option<String> {
    let mut info = format!(
        "jax:    {}\njaxlib: 0.12.1\nplatform: {}-{}",
        version::VERSION,
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let mut env_vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("JAX_") || k.starts_with("XLA_"))
        .collect();
    env_vars.sort();
    for (key, value) in env_vars {
        info.push('\n');
        info.push_str(&key);
        info.push('=');
        info.push_str(&value);
    }
    if let Some(nvidia_smi) = try_nvidia_smi() {
        info.push_str("\n\n$ nvidia-smi\n");
        info.push_str(&nvidia_smi);
    }
    if return_string {
        Some(info)
    } else {
        println!("{info}");
        None
    }
}
