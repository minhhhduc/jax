//! Contract for jaxlib/tools/build_wheel.py.

use super::build_utils::{
    self, platform_tag, setup_cfg as render_setup_cfg, validate_required, BuildToolsError,
    WheelBuildPlan,
};

pub const SOURCE_ARGUMENTS: &[&str] = &[
    "sources_path",
    "output_path",
    "jaxlib_git_hash",
    "cpu",
    "editable",
    "srcs",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaxlibWheelOptions {
    pub sources_path: Option<String>,
    pub output_path: String,
    pub jaxlib_git_hash: String,
    pub cpu: String,
    pub editable: bool,
    pub srcs: Vec<String>,
}

impl JaxlibWheelOptions {
    pub fn validate(&self) -> Result<(), BuildToolsError> {
        validate_required(&self.output_path, "output_path")?;
        validate_required(&self.cpu, "cpu")
    }
}

pub fn prepare_wheel(options: &JaxlibWheelOptions) -> Result<WheelBuildPlan, BuildToolsError> {
    options.validate()?;
    let sources_path = options.sources_path.as_deref().unwrap_or("<temporary>");
    if options.editable {
        build_utils::build_editable(sources_path, &options.output_path, "jaxlib")
    } else {
        build_utils::build_wheel(
            sources_path,
            &options.output_path,
            "jaxlib",
            &options.jaxlib_git_hash,
        )
    }
}

pub fn setup_cfg(options: &JaxlibWheelOptions) -> Result<String, BuildToolsError> {
    Ok(render_setup_cfg(&platform_tag(&options.cpu, "none")?, false))
}

