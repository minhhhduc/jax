//! Port of `jax/_src/gpu_info.py` (host GPU detection helpers).

use std::process::Command;

/// Query visible NVIDIA GPU names via `nvidia-smi`, or return an empty list.
pub fn get_gpu_names() -> Vec<String> {
    let Ok(output) = Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8(output.stdout)
        .map(|s| {
            s.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}
