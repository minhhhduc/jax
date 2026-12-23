//! Contract for jaxlib/tools/build_gpu_kernels_wheel.py.

use std::path::{Path, PathBuf};

use super::build_utils::{
    self, platform_tag, setup_cfg as render_setup_cfg, validate_cuda_versions,
    validate_required, BuildToolsError, WheelBuildPlan,
};

pub const SOURCE_ARGUMENTS: &[&str] = &[
    "output_path",
    "jaxlib_git_hash",
    "cpu",
    "platform_version",
    "editable",
    "enable-cuda",
    "enable-rocm",
    "enable-oneapi",
    "srcs",
    "nvidia_wheel_versions_data",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuKernelWheelOptions {
    pub output_path: String,
    pub jaxlib_git_hash: String,
    pub cpu: String,
    pub platform_version: String,
    pub editable: bool,
    pub enable_cuda: bool,
    pub enable_rocm: bool,
    pub enable_oneapi: bool,
    pub srcs: Vec<String>,
    pub nvidia_wheel_versions_data: Option<String>,
}

impl GpuKernelWheelOptions {
    pub fn validate(&self) -> Result<(), BuildToolsError> {
        validate_required(&self.output_path, "output_path")?;
        validate_required(&self.cpu, "cpu")?;
        validate_required(&self.platform_version, "platform_version")?;
        validate_cuda_versions(self.enable_cuda, self.nvidia_wheel_versions_data.as_deref())
    }

    pub fn accelerator(&self) -> Option<&'static str> {
        if self.enable_cuda {
            Some("cuda")
        } else if self.enable_rocm {
            Some("rocm")
        } else if self.enable_oneapi {
            Some("oneapi")
        } else {
            None
        }
    }
}

fn prepare(
    options: &GpuKernelWheelOptions,
    accelerator: &str,
) -> Result<WheelBuildPlan, BuildToolsError> {
    options.validate()?;
    let package_name = format!("jax {accelerator}{} plugin", options.platform_version);
    if options.editable {
        build_utils::build_editable("<temporary>", &options.output_path, &package_name)
    } else {
        build_utils::build_wheel(
            "<temporary>",
            &options.output_path,
            &package_name,
            &options.jaxlib_git_hash,
        )
    }
}

pub fn prepare_wheel_cuda(
    options: &GpuKernelWheelOptions,
) -> Result<WheelBuildPlan, BuildToolsError> {
    prepare(options, "cuda")
}

pub fn prepare_wheel_rocm(
    options: &GpuKernelWheelOptions,
) -> Result<WheelBuildPlan, BuildToolsError> {
    prepare(options, "rocm")
}

pub fn prepare_wheel_oneapi(
    options: &GpuKernelWheelOptions,
) -> Result<WheelBuildPlan, BuildToolsError> {
    prepare(options, "oneapi")
}

pub fn setup_cfg(options: &GpuKernelWheelOptions) -> Result<String, BuildToolsError> {
    let accelerator = options.accelerator().unwrap_or("none");
    Ok(render_setup_cfg(&platform_tag(&options.cpu, accelerator)?, false))
}

pub fn write_setup_cfg(
    sources_path: &Path,
    options: &GpuKernelWheelOptions,
) -> Result<PathBuf, BuildToolsError> {
    std::fs::create_dir_all(sources_path)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let path = sources_path.join("setup.cfg");
    let accelerator = options.accelerator().unwrap_or("none");
    std::fs::write(
        &path,
        render_setup_cfg(&platform_tag(&options.cpu, accelerator)?, false),
    )
    .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    Ok(path)
}

