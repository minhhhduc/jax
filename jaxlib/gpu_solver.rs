//! Port of `jaxlib/gpu_solver.py`.
pub const GPU_SOLVER_AVAILABLE: bool = false;

pub const GPU_SOLVER_PUBLIC_EXPORTS: &[&str] = &[
    "registrations",
    "batch_partitionable_targets",
    "initialize_hybrid_kernels",
    "has_magma",
];

pub fn has_gpu_solver_export(name: &str) -> bool {
    GPU_SOLVER_PUBLIC_EXPORTS.contains(&name)
}

pub fn registration_platforms() -> &'static [&'static str] {
    &["CUDA", "ROCM", "ONEAPI"]
}

pub fn registration_api_version(target_name: &str) -> u32 {
    u32::from(target_name.ends_with("_ffi"))
}

pub fn batch_partitionable_targets() -> Vec<&'static str> {
    Vec::new()
}

pub fn initialize_hybrid_kernels() {}

pub fn has_magma() -> bool {
    false
}
