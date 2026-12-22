//! CUDA plugin wheel metadata.

pub const PROJECT_NAME_PREFIX: &str = "jax-cuda";
pub const PACKAGE_NAME_PREFIX: &str = "jax_cuda";
pub const NVIDIA_VERSION_FIELDS: &[&str] = &[
    "cublas", "cuda_cupti", "cuda_nvcc", "cuda_runtime", "cudnn", "cufft",
    "cusolver", "cusparse", "nccl", "nvjitlink", "cuda_nvrtc", "nvshmem",
];

pub fn project_name(cuda_version: &str) -> String {
    format!("jax-cuda{cuda_version}-plugin")
}

pub fn package_name(cuda_version: &str) -> String {
    format!("jax_cuda{cuda_version}_plugin")
}

pub fn install_requires(cuda_version: &str, version: &str) -> String {
    format!("jax-cuda{cuda_version}-pjrt=={version}")
}

pub const HAS_EXT_MODULES: bool = true;
