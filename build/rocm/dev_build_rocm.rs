//! Rust contract helpers for `jax/build/rocm/dev_build_rocm.py`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum DevBuildError {
    Io(io::Error),
    InvalidArgument(String),
    MissingValue(String),
}

impl std::fmt::Display for DevBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::InvalidArgument(value) => f.write_str(value),
            Self::MissingValue(value) => write!(f, "missing value for {value}"),
        }
    }
}
impl std::error::Error for DevBuildError {}
impl From<io::Error> for DevBuildError { fn from(error: io::Error) -> Self { Self::Io(error) } }

pub fn parse_rocm_version(content: &str) -> Option<String> {
    content.lines().next().and_then(|line| line.split('-').next()).map(str::trim).filter(|value| !value.is_empty()).map(str::to_owned)
}

pub fn parse_rocm_target(output: &str) -> Option<String> {
    output.lines().find_map(|line| line.split_whitespace().nth(1).filter(|value| value.starts_with("gfx")).map(str::to_owned))
}

pub fn read_rocm_version(path: &Path) -> io::Result<Option<String>> { Ok(parse_rocm_version(&fs::read_to_string(path)?)) }

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DevBuildConfig {
    pub clang_path: Option<PathBuf>,
    pub skip_uninstall: bool,
    pub use_clang: bool,
    pub xla_path: Option<PathBuf>,
}

impl Default for DevBuildConfig {
    fn default() -> Self { Self { clang_path: None, skip_uninstall: false, use_clang: false, xla_path: None } }
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<DevBuildConfig, DevBuildError> {
    let args = args.into_iter().collect::<Vec<_>>();
    let mut config = DevBuildConfig::default();
    let mut index = 0;
    while index < args.len() {
        let value = &args[index];
        let mut next = |name: &str| -> Result<String, DevBuildError> { index += 1; args.get(index).cloned().ok_or_else(|| DevBuildError::MissingValue(name.into())) };
        match value.as_str() {
            "--skip-uninstall" => config.skip_uninstall = true,
            "--use-clang" => config.use_clang = true,
            "--clang-path" => config.clang_path = Some(next(value)?.into()),
            "--xla-path" => config.xla_path = Some(next(value)?.into()),
            value if value.starts_with("--clang-path=") => config.clang_path = Some(value.strip_prefix("--clang-path=").unwrap_or_default().into()),
            value if value.starts_with("--xla-path=") => config.xla_path = Some(value.strip_prefix("--xla-path=").unwrap_or_default().into()),
            value if value.starts_with("--use-clang=") => config.use_clang = value.strip_prefix("--use-clang=").unwrap_or_default().eq_ignore_ascii_case("true"),
            value => return Err(DevBuildError::InvalidArgument(value.into())),
        }
        index += 1;
    }
    Ok(config)
}

pub fn uninstall_command(packages: &[&str]) -> Vec<String> {
    let mut command = vec!["uv".into(), "pip".into(), "uninstall".into(), "-y".into()];
    command.extend(packages.iter().map(|package| (*package).into()));
    command
}

pub fn build_command(config: &DevBuildConfig, rocm_version: &str, rocm_target: &str) -> Vec<String> {
    let mut command = vec![
        "jax_build".into(), "build".into(), format!("--use_clang={}", config.use_clang),
        "--wheels=jaxlib,jax-rocm-plugin,jax-rocm-pjrt".into(), format!("--rocm_path=/opt/rocm-{rocm_version}/"),
        "--rocm_version=60".into(), format!("--rocm_amdgpu_targets={rocm_target}"), "--verbose".into(),
    ];
    if let Some(path) = &config.xla_path { command.push(format!("--bazel_options=--override_repository=xla={}", path.display())); command.push(format!("--bazel_options=--override_module=xla={}", path.display())); }
    if let Some(path) = &config.clang_path { command.push(format!("--clang_path={}", path.display())); }
    command
}

pub fn install_wheel_command() -> Vec<String> { vec!["uv".into(), "pip".into(), "install".into(), "dist/*.whl".into()] }

pub fn clean_dist(path: &Path) -> io::Result<bool> {
    if !path.exists() { return Ok(false); }
    fs::remove_dir_all(path)?;
    Ok(true)
}

pub fn main() -> Result<(), DevBuildError> {
    let config = parse_args(std::env::args().skip(1))?;
    let version = read_rocm_version(Path::new("/opt/rocm/.info/version"))?.ok_or_else(|| DevBuildError::InvalidArgument("ROCm version unavailable".into()))?;
    let target = parse_rocm_target("").ok_or_else(|| DevBuildError::InvalidArgument("ROCm target unavailable".into()))?;
    let _ = build_command(&config, &version, &target);
    Ok(())
}
