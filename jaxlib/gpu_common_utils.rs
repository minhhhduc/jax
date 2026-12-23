//! Port of `jaxlib/gpu_common_utils.py` (GPU backend availability helpers).

pub fn get_cuda_versions() -> Option<(u32, u32)> {
    None
}

pub const GPU_LIB_NOT_LINKED_ERROR_MSG: &str =
    "JAX was not built with GPU support. Please use a GPU-enabled JAX to use this function.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuLibNotLinkedError;

impl std::fmt::Display for GpuLibNotLinkedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(GPU_LIB_NOT_LINKED_ERROR_MSG)
    }
}

impl std::error::Error for GpuLibNotLinkedError {}

pub fn gpu_lib_not_linked_error() -> GpuLibNotLinkedError {
    GpuLibNotLinkedError
}

pub const GPU_COMMON_PUBLIC_EXPORTS: &[&str] =
    &["GpuLibNotLinkedError", "get_cuda_versions"];

pub fn has_gpu_common_export(name: &str) -> bool {
    GPU_COMMON_PUBLIC_EXPORTS.contains(&name)
}
