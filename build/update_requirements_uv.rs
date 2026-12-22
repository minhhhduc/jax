//! Rust replacement for `jax/build/update_requirements_uv.py`.

#[path = "tools/command.rs"]
pub mod command;

use command::{CommandError, CommandBuilder, CommandResult, SubprocessExecutor};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const PYTHON_VERSIONS: &[(&str, &str)] = &[
    ("3.12", "build/requirements_lock_3_12.txt"),
    ("3.13", "build/requirements_lock_3_13.txt"),
    ("3.14", "build/requirements_lock_3_14.txt"),
    ("3.15", "build/requirements_lock_3_15.txt"),
];

pub const COMMON_SRCS: &[&str] = &[
    "build/requirements.in",
    "build/test-requirements.txt",
    "build/nvidia-requirements.txt",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UpdateOptions {
    pub nightly: bool,
    pub upgrade: bool,
    pub upgrade_package: Vec<String>,
    pub dry_run: bool,
}

impl Default for UpdateOptions {
    fn default() -> Self {
        Self { nightly: false, upgrade: true, upgrade_package: Vec::new(), dry_run: false }
    }
}

#[derive(Debug)]
pub enum RequirementsError {
    UnsupportedPython(String),
    MissingInput(PathBuf),
    Command(CommandError),
    Failed(CommandResult),
    Io(io::Error),
}

impl fmt::Display for RequirementsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPython(version) => write!(f, "Unsupported Python version {version}"),
            Self::MissingInput(path) => write!(f, "Input file {} does not exist", path.display()),
            Self::Command(error) => error.fmt(f),
            Self::Failed(result) => write!(f, "uv failed with return code {}", result.return_code),
            Self::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RequirementsError {}

impl From<CommandError> for RequirementsError {
    fn from(error: CommandError) -> Self { Self::Command(error) }
}

impl From<io::Error> for RequirementsError {
    fn from(error: io::Error) -> Self { Self::Io(error) }
}

pub fn requirements_path(py_ver: &str) -> Option<&'static str> {
    PYTHON_VERSIONS.iter().find(|(version, _)| *version == py_ver).map(|(_, path)| *path)
}

pub fn build_uv_command(py_ver: &str, options: &UpdateOptions) -> Result<CommandBuilder, RequirementsError> {
    let destination = requirements_path(py_ver)
        .ok_or_else(|| RequirementsError::UnsupportedPython(py_ver.to_owned()))?;
    let mut command = CommandBuilder::new("uv");
    command
        .append("pip")
        .append("compile")
        .append("--no-strip-extras")
        .append("--universal");
    for source in COMMON_SRCS {
        command.append(*source);
    }
    command
        .append("-o")
        .append(destination)
        .append("--python-version")
        .append(py_ver);
    if options.nightly {
        command
            .append("--extra-index-url")
            .append("https://pypi.anaconda.org/scientific-python-nightly-wheels/simple")
            .append("--pre")
            .append("--upgrade");
    } else {
        command.append("--generate-hashes");
        if options.upgrade {
            command.append("--upgrade");
        } else {
            for package in &options.upgrade_package {
                command.append("--upgrade-package").append(package);
            }
        }
    }
    Ok(command
        .append("--custom-compile-command")
        .append("python build/update_requirements_uv.py")
        .to_owned())
}

pub fn update_requirements(
    repo_root: &Path,
    py_ver: &str,
    options: &UpdateOptions,
    executor: &SubprocessExecutor,
) -> Result<CommandResult, RequirementsError> {
    let destination = requirements_path(py_ver)
        .ok_or_else(|| RequirementsError::UnsupportedPython(py_ver.to_owned()))?;
    for source in COMMON_SRCS {
        let path = repo_root.join(source);
        if !path.is_file() {
            return Err(RequirementsError::MissingInput(path));
        }
    }
    let command = build_uv_command(py_ver, options)?;
    let result = if options.dry_run {
        executor.run(&command.get_command_as_string(), true, false)?
    } else {
        let mut environment = executor.environment.clone();
        environment.insert("PWD".into(), repo_root.display().to_string());
        SubprocessExecutor::new(Some(environment)).run(&command.get_command_as_string(), false, false)?
    };
    if result.return_code != 0 {
        return Err(RequirementsError::Failed(result));
    }
    if !options.dry_run {
        let source = repo_root.join("build/requirements_lock_3_14.txt");
        let target = repo_root.join("build/requirements_lock_3_14_ft.txt");
        if source.is_file() { fs::copy(source, target)?; }
        let source = repo_root.join("build/requirements_lock_3_15.txt");
        let target = repo_root.join("build/requirements_lock_3_15_ft.txt");
        if source.is_file() { fs::copy(source, target)?; }
    }
    let _ = destination;
    Ok(result)
}

pub fn update_all(
    repo_root: &Path,
    options: &UpdateOptions,
    executor: &SubprocessExecutor,
) -> Result<(), RequirementsError> {
    for (version, _) in PYTHON_VERSIONS {
        update_requirements(repo_root, version, options, executor)?;
    }
    Ok(())
}

pub fn main() -> Result<(), RequirementsError> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut options = UpdateOptions { upgrade: true, ..UpdateOptions::default() };
    let mut version = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--nightly" => options.nightly = true,
            "--no-upgrade" => options.upgrade = false,
            "--dry-run" => options.dry_run = true,
            "-P" | "--upgrade-package" => {
                index += 1;
                options.upgrade_package.push(args.get(index).cloned().ok_or_else(|| RequirementsError::UnsupportedPython("missing package".into()))?);
            }
            value if value.starts_with("--upgrade-package=") => options.upgrade_package.push(value.strip_prefix("--upgrade-package=").unwrap_or_default().to_owned()),
            value if value == "--python_version" || value == "--python-version" => {
                index += 1;
                version = Some(args.get(index).cloned().ok_or_else(|| RequirementsError::UnsupportedPython("missing version".into()))?);
            }
            value if value.starts_with("--python_version=") => version = Some(value.strip_prefix("--python_version=").unwrap_or_default().to_owned()),
            value if value.starts_with("--python-version=") => version = Some(value.strip_prefix("--python-version=").unwrap_or_default().to_owned()),
            value if value.starts_with("--") => return Err(RequirementsError::UnsupportedPython(value.to_owned())),
            _ => {}
        }
        index += 1;
    }
    let root = std::env::current_dir()?;
    if !root.join("build/requirements.in").is_file() {
        return Err(RequirementsError::MissingInput(root.join("build/requirements.in")));
    }
    let versions = version.into_iter().collect::<Vec<_>>();
    let versions = if versions.is_empty() {
        PYTHON_VERSIONS.iter().map(|(version, _)| (*version).to_owned()).collect()
    } else { versions };
    let executor = SubprocessExecutor::default();
    for version in versions {
        update_requirements(&root, &version, &options, &executor)?;
    }
    Ok(())
}

#[cfg(not(test))]
fn main_entry() -> Result<(), RequirementsError> { main() }
