//! Contract for jaxlib/tools/build_gpu_plugin_wheel.py.

use std::path::{Path, PathBuf};

use super::build_utils::{
    self, platform_tag, setup_cfg as render_setup_cfg, validate_cuda_versions,
    validate_required, BuildToolsError, WheelBuildPlan,
};

pub const SOURCE_ARGUMENTS: &[&str] = &[
    "sources_path",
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
pub struct GpuPluginWheelOptions {
    pub sources_path: Option<String>,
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

impl GpuPluginWheelOptions {
    pub fn validate(&self) -> Result<(), BuildToolsError> {
        validate_required(&self.output_path, "output_path")?;
        validate_required(&self.cpu, "cpu")?;
        validate_required(&self.platform_version, "platform_version")?;
        validate_cuda_versions(self.enable_cuda, self.nvidia_wheel_versions_data.as_deref())?;
        if !self.enable_cuda && !self.enable_rocm && !self.enable_oneapi {
            return Err(BuildToolsError::MissingArgument("backend"));
        }
        Ok(())
    }

    pub fn accelerator(&self) -> &'static str {
        if self.enable_cuda {
            "cuda"
        } else if self.enable_rocm {
            "rocm"
        } else {
            "oneapi"
        }
    }
}

pub fn prepare_plugin_wheel(
    options: &GpuPluginWheelOptions,
) -> Result<WheelBuildPlan, BuildToolsError> {
    options.validate()?;
    let package_name = format!("jax {} plugin", options.accelerator());
    let sources_path = options.sources_path.as_deref().unwrap_or("<temporary>");
    if options.editable {
        build_utils::build_editable(sources_path, &options.output_path, &package_name)
    } else {
        build_utils::build_wheel(
            sources_path,
            &options.output_path,
            &package_name,
            &options.jaxlib_git_hash,
        )
    }
}

pub fn setup_cfg(options: &GpuPluginWheelOptions) -> Result<String, BuildToolsError> {
    Ok(render_setup_cfg(
        &platform_tag(&options.cpu, options.accelerator())?,
        true,
    ))
}

pub fn write_setup_cfg(
    sources_path: &Path,
    options: &GpuPluginWheelOptions,
) -> Result<PathBuf, BuildToolsError> {
    std::fs::create_dir_all(sources_path)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let path = sources_path.join("setup.cfg");
    std::fs::write(
        &path,
        render_setup_cfg(&platform_tag(&options.cpu, options.accelerator())?, true),
    )
    .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    Ok(path)
}

