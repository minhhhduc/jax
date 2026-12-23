//! Contract for jaxlib/tools/build_wheel.py.

use std::{collections::BTreeMap, path::{Path, PathBuf}};

use super::build_utils::{
    self, platform_tag, setup_cfg as render_setup_cfg, validate_required, BuildToolsError,
    WheelBuildPlan, MAIN_RUNFILES_DIR,
};

pub const SOURCE_ARGUMENTS: &[&str] = &[
    "sources_path",
    "output_path",
    "jaxlib_git_hash",
    "cpu",
    "editable",
    "srcs",
];

pub const SO_EXTENSION: &str = if cfg!(windows) {
    "dll"
} else if cfg!(target_os = "macos") {
    "dylib"
} else {
    "so"
};

pub const PY_EXTENSION: &str = if cfg!(windows) { "pyd" } else { "so" };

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

pub fn is_mac() -> bool {
    cfg!(target_os = "macos")
}

pub fn get_file_path(
    src_file: &str,
    wheel_sources_map: Option<&BTreeMap<String, String>>,
) -> Result<PathBuf, BuildToolsError> {
    let key = src_file.strip_prefix(MAIN_RUNFILES_DIR).unwrap_or(src_file);
    match wheel_sources_map {
        Some(map) => map
            .get(key)
            .map(PathBuf::from)
            .ok_or_else(|| BuildToolsError::MissingSource(key.to_owned())),
        None => Ok(PathBuf::from(key)),
    }
}

pub fn patch_copy_mlir_import(
    src_file: &str,
    dst_dir: &Path,
    wheel_sources_map: Option<&BTreeMap<String, String>>,
) -> Result<PathBuf, BuildToolsError> {
    let source = get_file_path(src_file, wheel_sources_map)?;
    let content = std::fs::read_to_string(&source)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let patched = content
        .lines()
        .map(|line| {
            line.strip_prefix("from mlir")
                .filter(|rest| rest.contains(" import "))
                .map_or_else(|| line.to_owned(), |rest| format!("from jaxlib.mlir{rest}"))
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::create_dir_all(dst_dir).map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let destination = dst_dir.join(
        source
            .file_name()
            .ok_or_else(|| BuildToolsError::MissingSource(src_file.to_owned()))?,
    );
    std::fs::write(&destination, patched).map_err(|error| BuildToolsError::Io(error.to_string()))?;
    Ok(destination)
}

pub fn verify_mac_libraries_dont_reference_chkstack(
    src_file: &str,
    wheel_sources_map: Option<&BTreeMap<String, String>>,
) -> Result<(), BuildToolsError> {
    if !is_mac() {
        return Ok(());
    }
    let path = get_file_path(src_file, wheel_sources_map)?;
    let contents = std::fs::read(&path).map_err(|error| BuildToolsError::Io(error.to_string()))?;
    if contents
        .windows(b"____chkstk_darwin".len())
        .any(|window| window == b"____chkstk_darwin")
    {
        return Err(BuildToolsError::Runtime(
            "Mac wheel incorrectly depends on symbol ____chkstk_darwin, which means that it isn't compatible with older MacOS versions.".to_owned(),
        ));
    }
    Ok(())
}

pub fn write_setup_cfg(
    sources_path: &Path,
    cpu: &str,
) -> Result<PathBuf, BuildToolsError> {
    let path = sources_path.join("setup.cfg");
    std::fs::create_dir_all(sources_path)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    std::fs::write(&path, render_setup_cfg(&platform_tag(cpu, "none")?, false))
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    Ok(path)
}

