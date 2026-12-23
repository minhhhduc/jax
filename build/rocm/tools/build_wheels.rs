//! Rust contract helpers for `jax/build/rocm/tools/build_wheels.py`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const GPU_DEVICE_TARGETS: &str = "gfx900 gfx906 gfx908 gfx90a gfx940 gfx941 gfx942 gfx1030 gfx1100 gfx1200 gfx1201";

#[derive(Debug)]
pub enum RocmBuildError {
    Io(io::Error),
    InvalidPythonVersion(String),
    InvalidCompiler(String),
    MissingWheelOutput,
    InvalidArgument(String),
}

impl std::fmt::Display for RocmBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::InvalidPythonVersion(value) => write!(f, "invalid Python version {value}"),
            Self::InvalidCompiler(value) => write!(f, "invalid compiler {value}"),
            Self::MissingWheelOutput => f.write_str("No wheel name found in output"),
            Self::InvalidArgument(value) => f.write_str(value),
        }
    }
}

impl std::error::Error for RocmBuildError {}
impl From<io::Error> for RocmBuildError { fn from(error: io::Error) -> Self { Self::Io(error) } }

pub fn build_rocm_path(version: &str) -> PathBuf {
    let versioned = PathBuf::from(format!("/opt/rocm-{version}"));
    if versioned.exists() { versioned } else { fs::canonicalize("/opt/rocm").unwrap_or_else(|_| PathBuf::from("/opt/rocm")) }
}

pub fn update_rocm_targets(rocm_path: &Path, targets: &str) -> io::Result<()> {
    fs::create_dir_all(rocm_path.join("bin"))?;
    fs::write(rocm_path.join("bin/target.lst"), format!("{targets}\n"))?;
    fs::OpenOptions::new().create(true).append(true).open(rocm_path.join(".info/version"))?;
    Ok(())
}

pub fn find_clang_path() -> Option<PathBuf> {
    let base = Path::new("/usr/lib");
    let mut llvm_dirs = fs::read_dir(base).ok()?.filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("llvm-")).collect::<Vec<_>>();
    llvm_dirs.sort_by_key(|entry| std::cmp::Reverse(entry.file_name()));
    for directory in llvm_dirs {
        let bin = directory.path().join("bin");
        let entries = fs::read_dir(&bin).ok()?.filter_map(Result::ok).collect::<Vec<_>>();
        if let Some(path) = entries.iter().map(|entry| entry.path()).find(|path| {
            let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
            name.starts_with("clang-") && name[6..].chars().all(|char| char.is_ascii_digit())
        }) { return Some(path); }
        if let Some(path) = entries.into_iter().map(|entry| entry.path()).find(|path| path.file_name().is_some_and(|name| name == "clang")) { return Some(path); }
    }
    None
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WheelCommandPlan {
    pub command: Vec<String>,
    pub cwd: PathBuf,
    pub python_path: PathBuf,
    pub capture: &'static str,
}

pub fn to_cpy_ver(python_version: &str) -> Result<String, RocmBuildError> {
    let mut parts = python_version.split('.');
    let major = parts.next().and_then(|value| value.parse::<u32>().ok());
    let minor = parts.next().and_then(|value| value.parse::<u32>().ok());
    match (major, minor) {
        (Some(major), Some(minor)) => Ok(format!("cp{major}{minor}")),
        _ => Err(RocmBuildError::InvalidPythonVersion(python_version.into())),
    }
}

pub fn build_jaxlib_wheel_plan(
    jax_path: &Path,
    rocm_path: &Path,
    python_version: &str,
    xla_path: Option<&Path>,
    compiler: &str,
) -> Result<WheelCommandPlan, RocmBuildError> {
    let use_clang = match compiler { "gcc" => "false", "clang" => "true", value => return Err(RocmBuildError::InvalidCompiler(value.into())) };
    let cpy = to_cpy_ver(python_version)?;
    let python_path = PathBuf::from(format!("/opt/python/{cpy}-{cpy}/bin"));
    let mut command = vec![
        "jax_build".into(), "build".into(), "--wheels=jaxlib,jax-rocm-plugin,jax-rocm-pjrt".into(),
        format!("--rocm_path={}", rocm_path.display()), "--rocm_version=60".into(), format!("--use_clang={use_clang}"), "--verbose".into(),
    ];
    if compiler == "clang" {
        let clang = find_clang_path().ok_or_else(|| RocmBuildError::InvalidArgument("Clang binary not found in /usr/lib/llvm-*".into()))?;
        command.push(format!("--clang_path={}", clang.display()));
    }
    if let Some(path) = xla_path {
        command.push(format!("--bazel_options=--override_repository=xla={}", path.display()));
        command.push(format!("--bazel_options=--override_module=xla={}", path.display()));
    }
    Ok(WheelCommandPlan { command, cwd: jax_path.into(), python_path, capture: "stderr" })
}

pub fn build_jax_wheel_plan(jax_path: &Path, python_version: &str) -> Result<WheelCommandPlan, RocmBuildError> {
    let cpy = to_cpy_ver(python_version)?;
    let python_path = PathBuf::from(format!("/opt/python/{cpy}-{cpy}/bin"));
    Ok(WheelCommandPlan { command: vec!["cargo_jax_build".into()], cwd: jax_path.into(), python_path, capture: "stdout" })
}

pub fn scan_for_wheels(output: &str, capture: &str) -> Result<Vec<String>, RocmBuildError> {
    let wheels = output.lines().filter_map(|line| {
        if capture == "stderr" { line.strip_prefix("Output wheel: ").map(str::trim).filter(|name| name.ends_with(".whl")).map(str::to_owned) }
        else { line.split(" and ").nth(1).map(str::trim).filter(|name| name.starts_with("jax-") && name.ends_with(".whl")).map(str::to_owned) }
    }).collect::<Vec<_>>();
    (!wheels.is_empty()).then_some(wheels).ok_or(RocmBuildError::MissingWheelOutput)
}

pub fn fix_wheel_command(path: &Path, jax_path: &Path) -> Vec<String> {
    vec!["fixwheel".into(), path.display().to_string(), jax_path.display().to_string()]
}

pub fn find_wheels(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut wheels = fs::read_dir(path)?.filter_map(Result::ok).map(|entry| entry.path()).filter(|path| path.extension().is_some_and(|extension| extension == "whl")).collect::<Vec<_>>();
    wheels.sort();
    Ok(wheels)
}

pub fn main() -> Result<(), RocmBuildError> {
    let args = BuildArgs::parse_from(std::env::args().skip(1))?;
    let rocm_path = build_rocm_path(&args.rocm_version);
    for version in &args.python_versions {
        let _ = build_jaxlib_wheel_plan(&args.jax_path, &rocm_path, version, args.xla_path.as_deref(), &args.compiler)?;
    }
    let _ = build_jax_wheel_plan(&args.jax_path, args.python_versions.last().map(String::as_str).ok_or_else(|| RocmBuildError::InvalidArgument("python_versions is empty".into()))?)?;
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildArgs {
    pub rocm_version: String,
    pub python_versions: Vec<String>,
    pub xla_path: Option<PathBuf>,
    pub compiler: String,
    pub jax_path: PathBuf,
}

impl BuildArgs {
    pub fn parse_from(args: impl IntoIterator<Item = String>) -> Result<Self, RocmBuildError> {
        let mut args = args.into_iter().collect::<Vec<_>>();
        let jax_path = args.pop().ok_or_else(|| RocmBuildError::InvalidArgument("missing jax_path".into()))?;
        let mut parsed = Self { rocm_version: "6.1.1".into(), python_versions: ["3.12", "3.13", "3.14", "3.15"].into_iter().map(str::to_owned).collect(), xla_path: None, compiler: "gcc".into(), jax_path: jax_path.into() };
        let mut index = 0;
        while index < args.len() {
            let value = &args[index];
            let mut next = |name: &str| -> Result<String, RocmBuildError> { index += 1; args.get(index).cloned().ok_or_else(|| RocmBuildError::InvalidArgument(format!("missing value for {name}"))) };
            let assign = |value: &str, name: &str| value.strip_prefix(&format!("{name}=")).map(str::to_owned);
            match value.as_str() {
                "--rocm-version" => parsed.rocm_version = next(value)?,
                "--python-versions" => parsed.python_versions = next(value)?.split(',').map(str::to_owned).collect(),
                "--xla-path" => parsed.xla_path = Some(next(value)?.into()),
                "--compiler" => parsed.compiler = next(value)?,
                value if value.starts_with("--rocm-version=") => parsed.rocm_version = assign(value, "--rocm-version").unwrap(),
                value if value.starts_with("--python-versions=") => parsed.python_versions = assign(value, "--python-versions").unwrap().split(',').map(str::to_owned).collect(),
                value if value.starts_with("--xla-path=") => parsed.xla_path = Some(assign(value, "--xla-path").unwrap().into()),
                value if value.starts_with("--compiler=") => parsed.compiler = assign(value, "--compiler").unwrap(),
                value => return Err(RocmBuildError::InvalidArgument(value.into())),
            }
            index += 1;
        }
        Ok(parsed)
    }
}
