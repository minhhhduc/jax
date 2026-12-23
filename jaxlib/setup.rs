//! Python-free distribution metadata for `jax/jaxlib/setup.py`.

use crate::init;

pub const PROJECT_NAME: &str = "jaxlib";
pub const DESCRIPTION: &str = "XLA library for JAX";
pub const LONG_DESCRIPTION_FILE: &str = "README.md";
pub const LONG_DESCRIPTION_CONTENT_TYPE: &str = "text/markdown";
pub const AUTHOR: &str = "JAX team";
pub const AUTHOR_EMAIL: &str = "jax-dev@google.com";
pub const URL: &str = "https://github.com/jax-ml/jax";
pub const LICENSE: &str = "Apache-2.0";
pub const PACKAGES: &[&str] = &["jaxlib"];
pub const PYTHON_REQUIRES: &str = ">=3.12";
pub const INSTALL_REQUIRES: &[&str] = &["scipy>=1.14", "numpy>=2.0", "ml_dtypes>=0.5.0"];
pub const ZIP_SAFE: bool = false;
pub const HAS_EXT_MODULES: bool = true;
pub const CLASSIFIERS: &[&str] = &[
    "Development Status :: 5 - Production/Stable",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Python :: 3.14",
    "Programming Language :: Python :: 3.15",
    "Programming Language :: Python :: Free Threading :: 3 - Stable",
];

pub const PACKAGE_DATA: &[&str] = &[
    "*.so",
    "*.dylib",
    "*.dll",
    "*.pyd*",
    "py.typed",
    "cpu/*",
    "cuda/*",
    "cuda/nvvm/libdevice/libdevice*",
    "mosaic/*.py",
    "mosaic/dialect/gpu/*.py",
    "mosaic/gpu/*.so",
    "mosaic/python/*.py",
    "mosaic/python/*.so",
    "mlir/*.py",
    "mlir/*.pyi",
    "mlir/dialects/*.py",
    "mlir/dialects/gpu/*.py",
    "mlir/dialects/gpu/passes/*.py",
    "mlir/extras/*.py",
    "mlir/_mlir_libs/*.dll",
    "mlir/_mlir_libs/*.dylib",
    "mlir/_mlir_libs/*.so",
    "mlir/_mlir_libs/*.pyd",
    "mlir/_mlir_libs/*.py",
    "mlir/_mlir_libs/*.pyi",
    "mlir/_mlir_libs/**/*.pyi",
    "rocm/*",
    "oneapi/*",
    "triton/*.py",
    "triton/*.pyi",
    "triton/*.pyd",
    "triton/*.so",
    "thunky/*.py",
    "thunky/dialect/*.py",
    "thunky/python/*.py",
    "include/xla/ffi/api/*.h",
];

/// Reproduce the source build-version suffixes without invoking setuptools.
pub fn distribution_version(
    cuda_version: Option<&str>,
    cudnn_version: Option<&str>,
    rocm_version: Option<&str>,
) -> String {
    let mut version = init::__version__.to_owned();
    let cuda = cuda_version.filter(|value| !value.is_empty());
    let cudnn = cudnn_version.filter(|value| !value.is_empty());
    if let (Some(cuda), Some(cudnn)) = (cuda, cudnn) {
        version.push_str("+cuda");
        version.push_str(&cuda.replace('.', ""));
        version.push_str("-cudnn");
        version.push_str(&cudnn.replace('.', ""));
    }
    if let Some(rocm) = rocm_version.filter(|value| !value.is_empty()) {
        version.push_str("+rocm");
        version.push_str(&rocm.replace('.', ""));
    }
    version
}
