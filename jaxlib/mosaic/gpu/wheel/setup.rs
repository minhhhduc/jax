//! Contract for `jax/jaxlib/mosaic/gpu/wheel/setup.py`.
//!
//! The upstream file supplies setuptools metadata for the generated CUDA
//! namespace package. Rust exposes that metadata without invoking Python or
//! rebuilding the native Mosaic GPU implementation.

pub const CUDA_VERSION: u32 = 0;
pub const PROJECT_NAME: &str = "mosaic_gpu-cuda0";
pub const PACKAGE_NAME: &str = "mosaic_gpu.mosaic_gpu_cuda0";
pub const DESCRIPTION: &str = "Mosaic GPU Support Plugin";
pub const URL: &str = "https://github.com/jax-ml/jax";
pub const LICENSE: &str = "Apache-2.0";
pub const PACKAGE_DATA: &[&str] = &["*.so"];
pub const ZIP_SAFE: bool = false;
pub const ENTRY_POINT_GROUP: &str = "mosaic_gpu";
pub const ENTRY_POINT: &str = "mosaic_gpu_cuda0 = mosaic_gpu.mosaic_gpu_cuda0";
pub const INSTALL_REQUIRES: &[&str] = &[];
pub const CLASSIFIERS: &[&str] = &[
    "Development Status :: 5 - Production/Stable",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: Free Threading :: 3 - Stable",
];

/// The two namespace patterns passed to `find_namespace_packages` upstream.
pub const PACKAGE_PATTERNS: &[&str] = &[
    "mosaic_gpu.mosaic_gpu_cuda0",
    "mosaic_gpu.mosaic_gpu_cuda0.*",
];

/// The generated version module resolves to the pinned jaxlib version in the
/// Python-free Rust package.
pub const fn version_for_build() -> &'static str {
    crate::init::__version__
}

/// CUDA extras with the source file's placeholder CUDA-0 and empty version
/// suffixes. CUDA 12/13 packaging supplies the generated values at build time.
pub fn cuda_extra_requirements() -> Vec<String> {
    [
        "nvidia-cublas",
        "nvidia-cuda-cupti",
        "nvidia-cuda-nvcc",
        "nvidia-cuda-runtime",
        "nvidia-cudnn-cu0",
        "nvidia-cufft",
        "nvidia-cusolver",
        "nvidia-cusparse",
        "nvidia-nccl-cu0",
        "nvidia-nvjitlink",
        "nvidia-cuda-nvrtc",
        "nvidia-nvshmem-cu0",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}
