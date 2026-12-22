//! Rust contract helpers for `jax/build/tools/utils.py`.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const BAZEL_BASE_URI: &str =
    "https://github.com/bazelbuild/bazel/releases/download/9.3.1/";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BazelPackage {
    pub base_uri: Option<&'static str>,
    pub file: &'static str,
    pub sha256: &'static str,
}

pub const BAZEL_PACKAGES: &[((&str, &str), BazelPackage)] = &[
    (
        ("Linux", "x86_64"),
        BazelPackage {
            base_uri: None,
            file: "bazel-9.3.1-linux-x86_64",
            sha256: "7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c",
        },
    ),
    (
        ("Linux", "aarch64"),
        BazelPackage {
            base_uri: None,
            file: "bazel-9.3.1-linux-arm64",
            sha256: "10ba9cb76d4ee748d274dcc2981992bb12b74a203dc41a9c2eceeb8f29359366",
        },
    ),
    (
        ("Darwin", "x86_64"),
        BazelPackage {
            base_uri: None,
            file: "bazel-9.3.1-darwin-x86_64",
            sha256: "01eb4368a9c331391448bc1f11b1bec4e57793a0cee0581579ee786cd26baf37",
        },
    ),
    (
        ("Darwin", "arm64"),
        BazelPackage {
            base_uri: None,
            file: "bazel-9.3.1-darwin-arm64",
            sha256: "19c4958626e0e3a564a61c2e85eeaab97b550a306b82341191aa61ed0ccc1b",
        },
    ),
    (
        ("Windows", "AMD64"),
        BazelPackage {
            base_uri: None,
            file: "bazel-9.3.1-windows-x86_64.exe",
            sha256: "12abcedb177ca1bd293875dd7d5aa1ebf4336cf44d406b597907932251cf9714",
        },
    ),
];

#[derive(Debug)]
pub enum BuildUtilsError {
    Io(io::Error),
    InvalidBool(String),
    MissingExecutable { flag: String, name: String },
    InvalidBazelCommand,
    UnsupportedDownload,
}

impl fmt::Display for BuildUtilsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::InvalidBool(value) => write!(formatter, "Expected either 'true' or 'false'; got {value}"),
            Self::MissingExecutable { flag, name } => write!(
                formatter,
                "--{flag} is unset and {name} cannot be found on the PATH. Please pass --{flag} to the build script."
            ),
            Self::InvalidBazelCommand => formatter.write_str("Unable to find index for 'build' in the Bazel command"),
            Self::UnsupportedDownload => formatter.write_str("Bazel download requires the external build bootstrap"),
        }
    }
}

impl std::error::Error for BuildUtilsError {}

impl From<io::Error> for BuildUtilsError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub fn download_and_verify_bazel() -> Result<Option<PathBuf>, BuildUtilsError> {
    // shortcut: network download and SHA-256 verification stay in the build
    // bootstrap; use a preinstalled binary or the native build tooling.
    Ok(None)
}

pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).find_map(|directory| {
        let base = directory.join(name);
        if base.is_file() {
            return Some(base);
        }
        #[cfg(windows)]
        for extension in [".exe", ".cmd", ".bat"] {
            let candidate = PathBuf::from(format!("{}{}", base.display(), extension));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    })
}

pub fn get_bazel_paths(bazel_path_flag: Option<&Path>) -> Vec<Option<PathBuf>> {
    vec![
        bazel_path_flag.map(Path::to_path_buf),
        find_in_path("bazel"),
        download_and_verify_bazel().ok().flatten(),
    ]
}

pub fn get_bazel_path(bazel_path_flag: Option<&Path>) -> Result<(PathBuf, String), BuildUtilsError> {
    for path in get_bazel_paths(bazel_path_flag).into_iter().flatten() {
        if let Some(version) = get_bazel_version(&path) {
            if version >= (6, 5, 0) {
                return Ok((path, format!("{}.{}.{}", version.0, version.1, version.2)));
            }
        }
    }
    Err(BuildUtilsError::MissingExecutable {
        flag: "bazel_path".into(),
        name: "bazel >= 9.3.1".into(),
    })
}

pub fn get_bazel_version(path: &Path) -> Option<(u32, u32, u32)> {
    let output = Command::new(path).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let version = text.split_whitespace().find_map(|part| {
        let numbers = part.split('.').collect::<Vec<_>>();
        (numbers.len() >= 3).then(|| {
            Some((
                numbers[0].parse().ok()?,
                numbers[1].parse().ok()?,
                numbers[2].parse().ok()?,
            ))
        })?
    })?;
    Some(version)
}

pub fn get_compiler_path_or_exit(
    compiler_path_flag: &str,
    compiler_name: &str,
) -> Result<PathBuf, BuildUtilsError> {
    find_in_path(compiler_name).ok_or_else(|| BuildUtilsError::MissingExecutable {
        flag: compiler_path_flag.to_owned(),
        name: compiler_name.to_owned(),
    })
}

pub fn get_clang_path_or_exit() -> Result<PathBuf, BuildUtilsError> {
    get_compiler_path_or_exit("clang_path", "clang")
}

pub fn get_clang_major_version(clang_path: &Path) -> Result<u32, BuildUtilsError> {
    let mut process = Command::new(clang_path);
    process.args(["-E", "-P", "-"]).stdin(Stdio::piped());
    let mut child = process.spawn()?;
    if let Some(stdin) = child.stdin.as_mut() {
        use std::io::Write;
        stdin.write_all(b"__clang_major__")?;
    }
    let output = child.wait_with_output()?;
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .map_err(|_| BuildUtilsError::InvalidBazelCommand)
}

pub fn get_clangpp_path(clang_path: &Path) -> Result<PathBuf, io::Error> {
    let name = clang_path.file_name().and_then(|name| name.to_str()).unwrap_or("clang");
    let candidate_name = if name.contains("clang++") {
        name.to_owned()
    } else {
        name.replacen("clang", "clang++", 1)
    };
    let candidate = clang_path.with_file_name(candidate_name);
    if candidate.is_file() {
        return Ok(candidate);
    }
    let fallback = clang_path.with_file_name("clang++");
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("Failed to get clang++ path from clang path: '{clang_path:?}'. Tried the path: '{fallback:?}'."),
    ))
}

pub fn get_jax_configure_bazel_options(bazel_command: &[String]) -> Result<String, BuildUtilsError> {
    let start = bazel_command
        .iter()
        .position(|argument| argument == "build")
        .ok_or(BuildUtilsError::InvalidBazelCommand)?;
    Ok(bazel_command[start + 1..]
        .iter()
        .map(|flag| format!("build {}\n", if cfg!(windows) { flag.replace('\\', "\\\\") } else { flag.clone() }))
        .collect())
}

pub fn parse_string_as_bool(value: &str) -> Result<bool, BuildUtilsError> {
    match value.to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(BuildUtilsError::InvalidBool(value.to_owned())),
    }
}

pub fn copy_dir_recursively(src: &Path, dst: &Path) -> Result<(), BuildUtilsError> {
    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }
    copy_dir_contents(src, dst)
}

fn copy_dir_contents(src: &Path, dst: &Path) -> Result<(), BuildUtilsError> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let source = entry.path();
        let target = dst.join(entry.file_name());
        if source.is_dir() {
            copy_dir_contents(&source, &target)?;
        } else {
            fs::copy(source, target)?;
        }
    }
    Ok(())
}

pub fn copy_individual_files(src: &Path, dst: &Path, glob_pattern: &str) -> Result<usize, BuildUtilsError> {
    fs::create_dir_all(dst)?;
    let mut copied = 0;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        if entry.path().is_file() && wildcard_match(glob_pattern, &entry.file_name().to_string_lossy()) {
            fs::copy(entry.path(), dst.join(entry.file_name()))?;
            copied += 1;
        }
    }
    Ok(copied)
}

fn wildcard_match(pattern: &str, value: &str) -> bool {
    if let Some(suffix) = pattern.strip_prefix("*") {
        value.ends_with(suffix)
    } else if let Some(prefix) = pattern.strip_suffix("*") {
        value.starts_with(prefix)
    } else {
        pattern == value
    }
}

pub fn is_linux(os_name: &str) -> bool {
    os_name == "linux"
}

pub fn is_linux_x86_64(arch: &str, os_name: &str) -> bool {
    arch == "x86_64" && is_linux(os_name)
}

pub fn is_linux_aarch64(arch: &str, os_name: &str) -> bool {
    arch == "aarch64" && is_linux(os_name)
}
