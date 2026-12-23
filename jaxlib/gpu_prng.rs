//! Port of `jaxlib/gpu_prng.py`.
pub const GPU_PRNG_AVAILABLE: bool = false;

pub const GPU_PRNG_PUBLIC_EXPORTS: &[&str] = &["registrations"];

pub fn has_gpu_prng_export(name: &str) -> bool {
    GPU_PRNG_PUBLIC_EXPORTS.contains(&name)
}

pub fn registration_platforms() -> &'static [&'static str] {
    &["CUDA", "ROCM", "ONEAPI"]
}

pub fn registration_api_version() -> u32 {
    1
}

pub fn ffi_api_version(target_name: &str) -> u32 {
    u32::from(target_name.ends_with("_ffi"))
}
