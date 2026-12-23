//! Rust contract helpers for `jax/build/rocm/tools/fixwheel.py`.

use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum WheelError {
    InvalidName(PathBuf),
    InvalidArgument(String),
}

impl std::fmt::Display for WheelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidName(path) => write!(f, "invalid wheel name {}", path.display()),
            Self::InvalidArgument(value) => f.write_str(value),
        }
    }
}
impl std::error::Error for WheelError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WheelName {
    pub components: Vec<String>,
    pub platform_tag: String,
}

pub fn parse_wheel_name(path: &Path) -> Result<WheelName, WheelError> {
    let name = path.file_name().and_then(|name| name.to_str()).ok_or_else(|| WheelError::InvalidName(path.into()))?;
    let stem = name.strip_suffix(".whl").ok_or_else(|| WheelError::InvalidName(path.into()))?;
    let components = stem.split('-').map(str::to_owned).collect::<Vec<_>>();
    let platform_tag = components.get(4).cloned().ok_or_else(|| WheelError::InvalidName(path.into()))?;
    Ok(WheelName { components, platform_tag })
}

pub fn normalized_platform(path: &Path) -> Result<String, WheelError> {
    let wheel = parse_wheel_name(path)?;
    Ok(if wheel.platform_tag.contains("manylinux2014") { "linux_x86_64".into() } else { wheel.platform_tag })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepairPlan {
    pub wheel_path: PathBuf,
    pub platform: String,
    pub excluded_libraries: Vec<String>,
    pub command: Vec<String>,
}

pub fn repair_plan(path: &Path, external_libraries: impl IntoIterator<Item = String>) -> Result<RepairPlan, WheelError> {
    let libraries = external_libraries.into_iter().collect::<Vec<_>>();
    let mut command = vec!["auditwheel".into(), "-v".into(), "repair".into(), "--plat".into(), "manylinux_2_28_x86_64".into(), "--only-plat".into()];
    for library in &libraries { command.extend(["--exclude".into(), library.clone()]); }
    command.push(path.display().to_string());
    Ok(RepairPlan { wheel_path: path.into(), platform: "manylinux_2_28_x86_64".into(), excluded_libraries: libraries, command })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ElfInspectionPlan {
    pub wheel_path: PathBuf,
    pub auditwheel_tool: String,
}

pub fn tree_plan(path: &Path) -> ElfInspectionPlan {
    ElfInspectionPlan { wheel_path: path.into(), auditwheel_tool: "auditwheel lddtree".into() }
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<PathBuf, WheelError> {
    let mut args = args.into_iter();
    match (args.next(), args.next()) {
        (Some(path), None) => Ok(path.into()),
        _ => Err(WheelError::InvalidArgument("usage: fixwheel <wheel_path>".into())),
    }
}

pub fn main() -> Result<(), WheelError> {
    let path = parse_args(std::env::args().skip(1))?;
    let _plan = repair_plan(&path, std::iter::empty())?;
    Ok(())
}
