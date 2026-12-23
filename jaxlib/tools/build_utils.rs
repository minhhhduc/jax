//! Shared source-map, platform-tag, and wheel-build contracts.

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
};

pub const MAIN_RUNFILES_DIR: &str = "__main__/";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildToolsError {
    MissingArgument(&'static str),
    MissingCudaWheelVersions,
    UnexpectedExternalSource(String),
    MissingSource(String),
    Io(String),
    Runtime(String),
    UnsupportedPlatform {
        platform: String,
        cpu: String,
        accelerator: String,
    },
}

impl fmt::Display for BuildToolsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingArgument(name) => write!(f, "argument {name} is required"),
            Self::MissingCudaWheelVersions => {
                f.write_str("argument --nvidia_wheel_versions_data is required for CUDA builds")
            }
            Self::UnexpectedExternalSource(source) => {
                write!(f, "Unexpected external source format: {source}")
            }
            Self::MissingSource(source) => write!(f, "Unable to find wheel source file {source}"),
            Self::Io(error) | Self::Runtime(error) => f.write_str(error),
            Self::UnsupportedPlatform {
                platform,
                cpu,
                accelerator,
            } => write!(
                f,
                "unsupported platform tag ({platform}, {cpu}, {accelerator})"
            ),
        }
    }
}

impl std::error::Error for BuildToolsError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WheelMode {
    Wheel,
    Editable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WheelBuildPlan {
    pub sources_path: String,
    pub output_path: String,
    pub package_name: String,
    pub git_hash: String,
    pub mode: WheelMode,
}

pub fn is_windows() -> bool {
    cfg!(windows)
}

pub fn create_wheel_sources_map(
    wheel_sources: &[&str],
    root_packages: &[&str],
) -> Result<BTreeMap<String, String>, BuildToolsError> {
    let mut map = BTreeMap::new();
    for source in wheel_sources {
        for package in root_packages {
            if source.starts_with(&format!("{package}/")) {
                map.insert((*source).to_owned(), (*source).to_owned());
                continue;
            }
            if source.starts_with("external/") {
                let parts: Vec<_> = source.splitn(3, '/').collect();
                if parts.len() == 3 {
                    map.insert(parts[2].to_owned(), (*source).to_owned());
                    continue;
                }
                return Err(BuildToolsError::UnexpectedExternalSource((*source).to_owned()));
            }
            let marker = format!("/{package}/");
            if let Some(index) = source.find(&marker) {
                map.insert(source[index + 1..].to_owned(), (*source).to_owned());
            }
        }
    }
    Ok(map)
}

pub fn get_source_file_prefix(wheel_sources: &[&str]) -> &'static str {
    if wheel_sources.is_empty() {
        MAIN_RUNFILES_DIR
    } else {
        ""
    }
}

pub fn copy_file<S: AsRef<str>>(
    src_files: &[S],
    dst_dir: &Path,
    dst_filename: Option<&str>,
    wheel_sources_map: Option<&BTreeMap<String, String>>,
) -> Result<Vec<PathBuf>, BuildToolsError> {
    std::fs::create_dir_all(dst_dir).map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let mut copied = Vec::with_capacity(src_files.len());
    for source in src_files {
        let requested = source.as_ref();
        let key = requested.strip_prefix(MAIN_RUNFILES_DIR).unwrap_or(requested);
        let source_path = match wheel_sources_map {
            Some(map) => map
                .get(key)
                .map(PathBuf::from)
                .ok_or_else(|| BuildToolsError::MissingSource(key.to_owned()))?,
            None => PathBuf::from(key),
        };
        let filename = dst_filename.map_or_else(
            || {
                source_path
                    .file_name()
                    .map(|name| name.to_owned())
                    .ok_or_else(|| BuildToolsError::MissingSource(key.to_owned()))
            },
            |name| Ok(name.into()),
        )?;
        let destination = dst_dir.join(filename);
        std::fs::copy(&source_path, &destination)
            .map_err(|error| BuildToolsError::Io(error.to_string()))?;
        copied.push(destination);
    }
    Ok(copied)
}

pub fn platform_tag(cpu: &str, accelerator: &str) -> Result<String, BuildToolsError> {
    let platform = match std::env::consts::OS {
        "windows" => "Windows",
        "macos" => "Darwin",
        "linux" => "Linux",
        value => value,
    };
    let cpu = if platform == "Windows" && std::env::consts::ARCH == "x86_64" {
        "AMD64"
    } else {
        cpu
    };
    platform_tag_for(platform, cpu, accelerator)
}

pub fn platform_tag_for(
    platform: &str,
    cpu: &str,
    accelerator: &str,
) -> Result<String, BuildToolsError> {
    let tag = match (platform, cpu, accelerator) {
        ("Linux", "x86_64", "none" | "cuda" | "rocm") => "manylinux_2_27_x86_64",
        ("Linux", "x86_64", "oneapi") => "manylinux_2_31_x86_64",
        ("Linux", "aarch64", "none" | "cuda") => "manylinux_2_27_aarch64",
        ("Linux", "ppc64le", "none") => "manylinux2014_ppc64le",
        ("Darwin", "x86_64" | "arm64", "none") => {
            if cpu == "arm64" {
                "macosx_11_0_arm64"
            } else {
                "macosx_11_0_x86_64"
            }
        }
        ("Windows", "AMD64", "none") => "win_amd64",
        _ => {
            return Err(BuildToolsError::UnsupportedPlatform {
                platform: platform.to_owned(),
                cpu: cpu.to_owned(),
                accelerator: accelerator.to_owned(),
            })
        }
    };
    Ok(tag.to_owned())
}

pub fn setup_cfg(tag: &str, python_tag: bool) -> String {
    let suffix = if python_tag { "python_tag=py3\n" } else { "" };
    format!(
        "[metadata]\nlicense_files = LICENSE.txt\n\n[bdist_wheel]\nplat_name={tag}\n{suffix}"
    )
}

pub fn build_wheel(
    sources_path: &str,
    output_path: &str,
    package_name: &str,
    git_hash: &str,
) -> Result<WheelBuildPlan, BuildToolsError> {
    validate_required(sources_path, "sources_path")?;
    validate_required(output_path, "output_path")?;
    validate_required(package_name, "package_name")?;
    Ok(WheelBuildPlan {
        sources_path: sources_path.to_owned(),
        output_path: output_path.to_owned(),
        package_name: package_name.to_owned(),
        git_hash: git_hash.to_owned(),
        mode: WheelMode::Wheel,
    })
}

pub fn build_editable(
    sources_path: &str,
    output_path: &str,
    package_name: &str,
) -> Result<WheelBuildPlan, BuildToolsError> {
    validate_required(sources_path, "sources_path")?;
    validate_required(output_path, "output_path")?;
    validate_required(package_name, "package_name")?;
    Ok(WheelBuildPlan {
        sources_path: sources_path.to_owned(),
        output_path: output_path.to_owned(),
        package_name: package_name.to_owned(),
        git_hash: String::new(),
        mode: WheelMode::Editable,
    })
}

pub fn update_setup_with_cuda_and_nvidia_wheel_versions(
    file_dir: &Path,
    cuda_version: &str,
    nvidia_wheel_versions_data: &str,
) -> Result<(), BuildToolsError> {
    validate_required(cuda_version, "cuda_version")?;
    validate_required(
        nvidia_wheel_versions_data,
        "nvidia_wheel_versions_data",
    )?;
    let path = file_dir.join("setup.py");
    let content = std::fs::read_to_string(&path)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let updated = content.replace(
        "cuda_version = 0  # placeholder",
        &format!("cuda_version = {cuda_version}"),
    );
    std::fs::write(path, updated).map_err(|error| BuildToolsError::Io(error.to_string()))
}

pub fn update_setup_with_rocm_version(
    file_dir: &Path,
    rocm_version: &str,
) -> Result<(), BuildToolsError> {
    validate_required(rocm_version, "rocm_version")?;
    let path = file_dir.join("setup.py");
    let content = std::fs::read_to_string(&path)
        .map_err(|error| BuildToolsError::Io(error.to_string()))?;
    let updated = content.replace(
        "rocm_version = 0  # placeholder",
        &format!("rocm_version = {rocm_version}"),
    );
    std::fs::write(path, updated).map_err(|error| BuildToolsError::Io(error.to_string()))
}

pub fn validate_required(value: &str, name: &'static str) -> Result<(), BuildToolsError> {
    if value.is_empty() {
        Err(BuildToolsError::MissingArgument(name))
    } else {
        Ok(())
    }
}

pub fn validate_cuda_versions(
    enabled: bool,
    versions: Option<&str>,
) -> Result<(), BuildToolsError> {
    if enabled && (versions.is_none() || versions.is_some_and(str::is_empty)) {
        Err(BuildToolsError::MissingCudaWheelVersions)
    } else {
        Ok(())
    }
}

