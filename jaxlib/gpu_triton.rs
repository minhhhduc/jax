//! Port of `jaxlib/gpu_triton.py`.
pub const GPU_TRITON_AVAILABLE: bool = false;

pub const GPU_TRITON_PUBLIC_EXPORTS: &[&str] = &[
    "TritonKernelCall",
    "TritonAutotunedKernelCall",
    "TritonKernel",
    "create_array_parameter",
    "create_tma_descriptor_parameter",
    "create_scalar_parameter",
    "get_compute_capability",
    "get_arch_details",
    "get_custom_call",
    "get_serialized_metadata",
];

pub fn has_gpu_triton_export(name: &str) -> bool {
    GPU_TRITON_PUBLIC_EXPORTS.contains(&name)
}

pub fn registration_platforms() -> &'static [&'static str] {
    &["CUDA", "ROCM"]
}

pub fn custom_call_target() -> &'static str {
    "triton_kernel_call"
}

pub fn registration_api_version() -> u32 {
    1
}
