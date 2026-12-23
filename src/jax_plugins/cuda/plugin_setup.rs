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

pub fn cuda_extra_requirements(
    cuda_version: &str,
    wheel_suffix: &str,
    versions: &[(&str, &str)],
) -> Vec<String> {
    let version = |field: &str| {
        versions
            .iter()
            .find_map(|(name, value)| (*name == field).then_some(*value))
            .unwrap_or("")
    };
    let mut requirements = vec![
        format!("nvidia-cublas{wheel_suffix}{}", version("cublas")),
        format!("nvidia-cuda-cupti{wheel_suffix}{}", version("cuda_cupti")),
        format!("nvidia-cuda-nvcc{wheel_suffix}{}", version("cuda_nvcc")),
        format!("nvidia-cuda-runtime{wheel_suffix}{}", version("cuda_runtime")),
        format!("nvidia-cudnn-cu{cuda_version}{}", version("cudnn")),
        format!("nvidia-cufft{wheel_suffix}{}", version("cufft")),
        format!("nvidia-cusolver{wheel_suffix}{}", version("cusolver")),
        format!("nvidia-cusparse{wheel_suffix}{}", version("cusparse")),
        format!("nvidia-nccl-cu{cuda_version}{}", version("nccl")),
        format!("nvidia-nvjitlink{wheel_suffix}{}", version("nvjitlink")),
        format!("nvidia-cuda-nvrtc{wheel_suffix}{}", version("cuda_nvrtc")),
        format!("nvidia-nvshmem-cu{cuda_version}{}", version("nvshmem")),
    ];
    if cuda_version == "13" {
        requirements.push("nvidia-nvvm".to_owned());
    }
    requirements
}

pub const HAS_EXT_MODULES: bool = true;
