//! Port of `jaxlib/gpu_sparse.py`.
pub const GPU_SPARSE_AVAILABLE: bool = false;

pub const GPU_SPARSE_PUBLIC_EXPORTS: &[&str] =
    &["registrations", "batch_partitionable_targets"];

pub fn has_gpu_sparse_export(name: &str) -> bool {
    GPU_SPARSE_PUBLIC_EXPORTS.contains(&name)
}

pub fn registration_platforms() -> &'static [&'static str] {
    &["CUDA", "ROCM"]
}

pub fn registration_api_version() -> u32 {
    1
}

pub fn is_batch_partitionable_target(name: &str) -> bool {
    name.ends_with("gtsv2_ffi")
}
