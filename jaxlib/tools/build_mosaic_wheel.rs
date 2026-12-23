//! Contract for jaxlib/tools/build_mosaic_wheel.py.

use std::path::{Path, PathBuf};

use super::build_utils::{
    self, platform_tag, setup_cfg as render_setup_cfg, validate_required, BuildToolsError,
    WheelBuildPlan,
};

pub const SOURCE_ARGUMENTS: &[&str] = &[
    "sources_path",
    "output_path",
    "jaxlib_git_hash",
    "cpu",
    "platform_version",
    "editable",
    "srcs",
    "nvidia_wheel_versions_data",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MosaicWheelOptions {
    pub sources_path: Option<String>,
    pub output_path: String,
    pub jaxlib_git_hash: String,
    pub cpu: String,
    pub platform_version: String,
    pub editable: bool,
    pub srcs: Vec<String>,
    pub nvidia_wheel_versions_data: String,
}

impl MosaicWheelOptions {
    pub fn validate(&self) -> Result<(), BuildToolsError> {
        validate_required(&self.output_path, "output_path")?;
        validate_required(&self.cpu, "cpu")?;
        validate_required(&self.platform_version, "platform_version")?;
        validate_required(&self.nvidia_wheel_versions_data, "nvidia_wheel_versions_data")
    }
}

pub fn assemble_sources(
    options: &MosaicWheelOptions,
) -> Result<WheelBuildPlan, BuildToolsError> {
    options.validate()?;
    let sources_path = options.sources_path.as_deref().unwrap_or("<temporary>");
    if options.editable {
        build_utils::build_editable(sources_path, &options.output_path, "mosaic_gpu")
    } else {
        build_utils::build_wheel(
            sources_path,
            &options.output_path,
            "mosaic_gpu",
            &options.jaxlib_git_hash,
        )
    }
}

pub fn setup_cfg(options: &MosaicWheelOptions) -> Result<String, BuildToolsError> {
    Ok(render_setup_cfg(&platform_tag(&options.cpu, "none")?, true))
}

pub fn write_setup_cfg(
    sources_path: &Path,
    options: &MosaicWheelOptions,
) -> Result<PathBuf, BuildToolsError> {
    std::fs::create_dir_all(sources_path)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let path = sources_path.join("setup.cfg");
    std::fs::write(&path, render_setup_cfg(&platform_tag(&options.cpu, "none")?, true))
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    Ok(path)
}

