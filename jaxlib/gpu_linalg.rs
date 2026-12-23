//! Port of `jaxlib/gpu_linalg.py`.
pub const GPU_LINALG_AVAILABLE: bool = false;

pub const GPU_LINALG_PUBLIC_EXPORTS: &[&str] =
    &["registrations", "batch_partitionable_targets"];

pub fn has_gpu_linalg_export(name: &str) -> bool {
    GPU_LINALG_PUBLIC_EXPORTS.contains(&name)
}

pub fn registration_platforms() -> &'static [&'static str] {
    &["CUDA", "ROCM", "ONEAPI"]
}

pub fn registration_api_version() -> u32 {
    1
}

pub fn batch_partitionable_targets() -> Vec<&'static str> {
    Vec::new()
}
