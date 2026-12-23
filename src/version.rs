// Copyright 2018 The JAX Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! JAX release and source-tree version selection.
//!
//! This module is the Rust equivalent of `jax/jax/version.py`. Build adapters
//! call [`run_build_py`] and [`run_sdist`] around their ordinary copy/release
//! operations; those functions preserve the source adapter's ordering while
//! rewriting Rust metadata markers instead of Python declarations.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub use num_bigint::BigInt;

/// Baseline JAX version from the pinned 0.12.1 source tree.
pub const VERSION: &str = "0.12.1";
/// Minimum compatible jaxlib version from the pinned source tree.
pub const MINIMUM_JAXLIB_VERSION: &str = "0.12.1";
/// Public source spelling of `jax.__version__`.
#[allow(non_upper_case_globals)]
pub const __version__: &str = VERSION;

// Build/release tooling replaces these two markers in copied source files.
// Each marker intentionally occurs twice in this file: once as metadata and
// once in the replacement validator below. Do not edit one occurrence alone.
pub const RELEASE_VERSION: Option<&str> = None;
pub const GIT_HASH: Option<&str> = None;

pub const VERSION_PUBLIC_EXPORTS: &[&str] = &[
    "__version__",
    "__version_info__",
    "_get_version_string",
    "_get_version_for_build",
    "_is_prerelease",
    "_version_as_tuple",
    "_version_from_git_tree",
    "_version_from_todays_date",
    "_write_version",
    "_get_cmdclass",
];

pub fn has_version_export(name: &str) -> bool {
    VERSION_PUBLIC_EXPORTS.contains(&name)
}

const RELEASE_MARKER: &str = "pub const RELEASE_VERSION: Option<&str> = None;";
const GIT_HASH_MARKER: &str = "pub const GIT_HASH: Option<&str> = None;";

/// Errors raised by version discovery and build metadata rewriting.
#[derive(Debug)]
pub enum VersionError {
    /// A filesystem operation failed.
    Io(io::Error),
    /// A git command could not provide a valid HEAD record.
    GitUnavailable,
    /// The source version component is not an integer accepted by Python's
    /// `int` after its `str.isdigit()` filter.
    InvalidVersionComponent(String),
    /// A metadata marker did not occur exactly twice in a source file.
    InvalidMarkerCount { marker: &'static str, found: usize },
}

/// Build callbacks use the same error representation as version operations.
pub type BuildError = VersionError;

impl fmt::Display for VersionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::GitUnavailable => formatter.write_str("git HEAD metadata unavailable"),
            Self::InvalidVersionComponent(component) => {
                write!(formatter, "invalid version component {component:?}")
            }
            Self::InvalidMarkerCount { marker, found } => {
                write!(
                    formatter,
                    "version marker {marker:?} occurred {found} times; expected 2"
                )
            }
        }
    }
}

impl std::error::Error for VersionError {}

impl From<io::Error> for VersionError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Environment access used by version selection.
pub trait Environment {
    fn get(&self, key: &str) -> Option<String>;
}

/// Git command access used by source-tree version selection.
pub trait GitProvider {
    fn show_head(&self, working_directory: &Path) -> Result<String, VersionError>;
}

/// Local-date access used by both today's-date and git-commit-date fallbacks.
pub trait LocalDateProvider {
    fn today_yyyymmdd(&self) -> String;
    fn date_for_unix_timestamp(&self, timestamp: i64) -> Option<String>;
}

/// Injectable source providers for deterministic version tests and adapters.
pub struct VersionContext<'a> {
    pub base_version: &'a str,
    pub release_version: Option<&'a str>,
    pub source_directory: &'a Path,
    pub environment: &'a dyn Environment,
    pub git: &'a dyn GitProvider,
    pub date: &'a dyn LocalDateProvider,
}

struct ProcessEnvironment;

impl Environment for ProcessEnvironment {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }
}

struct ProcessGitProvider;

impl GitProvider for ProcessGitProvider {
    fn show_head(&self, working_directory: &Path) -> Result<String, VersionError> {
        let output = Command::new("git")
            .args(["show", "-s", "--format=%at-%h", "HEAD"])
            .current_dir(working_directory)
            .output()
            .map_err(|_| VersionError::GitUnavailable)?;
        if !output.status.success() {
            return Err(VersionError::GitUnavailable);
        }
        String::from_utf8(output.stdout).map_err(|_| VersionError::GitUnavailable)
    }
}

struct SystemLocalDateProvider;

impl LocalDateProvider for SystemLocalDateProvider {
    fn today_yyyymmdd(&self) -> String {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before Unix epoch")
            .as_secs();
        let timestamp = i64::try_from(timestamp).expect("system clock exceeds i64 timestamp");
        local_date_from_unix_timestamp(timestamp).expect("local date provider unavailable")
    }

    fn date_for_unix_timestamp(&self, timestamp: i64) -> Option<String> {
        local_date_from_unix_timestamp(timestamp)
    }
}

fn default_context() -> VersionContext<'static> {
    static ENVIRONMENT: ProcessEnvironment = ProcessEnvironment;
    static GIT: ProcessGitProvider = ProcessGitProvider;
    static DATE: SystemLocalDateProvider = SystemLocalDateProvider;
    static SOURCE_DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
    let source_directory = SOURCE_DIRECTORY
        .get_or_init(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src"))
        .as_path();
    VersionContext {
        base_version: VERSION,
        release_version: RELEASE_VERSION,
        source_directory,
        environment: &ENVIRONMENT,
        git: &GIT,
        date: &DATE,
    }
}

/// Returns the runtime version string using the source-tree providers.
pub fn _get_version_string() -> String {
    _get_version_string_with(&default_context())
}

/// Testable equivalent of [`_get_version_string`].
pub fn _get_version_string_with(context: &VersionContext<'_>) -> String {
    if let Some(release_version) = context.release_version {
        return release_version.to_owned();
    }
    if let Some(suffix) = nonempty_env(context.environment, "WHEEL_VERSION_SUFFIX") {
        return format!("{}{}", context.base_version, suffix);
    }
    _version_from_git_tree_with(context).unwrap_or_else(|| _version_from_todays_date_with(context))
}

/// Returns a source-date development version.
pub fn _version_from_todays_date_with(context: &VersionContext<'_>) -> String {
    let date = context.date.today_yyyymmdd();
    format!("{}.dev{date}", context.base_version)
}

/// Reads git's timestamp/hash record and formats a source-tree version.
pub fn _version_from_git_tree_with(context: &VersionContext<'_>) -> Option<String> {
    let output = context.git.show_head(context.source_directory).ok()?;
    let (timestamp, commit_hash) = output.trim().split_once('-')?;
    let timestamp = timestamp.parse::<i64>().ok()?;
    if commit_hash.is_empty() || !commit_hash.chars().all(char::is_alphanumeric) {
        return None;
    }
    let date = context.date.date_for_unix_timestamp(timestamp)?;
    let mut version = format!("{}.dev{date}+{commit_hash}", context.base_version);
    if let Some(suffix) = nonempty_env(context.environment, "JAX_CUSTOM_VERSION_SUFFIX") {
        version.push('.');
        version.push_str(&suffix);
    }
    Some(version)
}

/// Returns the build-time version according to source environment priority.
pub fn _get_version_for_build() -> String {
    _get_version_for_build_with(&default_context())
}

/// Testable equivalent of [`_get_version_for_build`].
pub fn _get_version_for_build_with(context: &VersionContext<'_>) -> String {
    if let Some(release_version) = context.release_version {
        return release_version.to_owned();
    }
    if let Some(suffix) = nonempty_env(context.environment, "WHEEL_VERSION_SUFFIX") {
        return format!("{}{}", context.base_version, suffix);
    }
    if has_env(context.environment, "JAX_RELEASE") || has_env(context.environment, "JAXLIB_RELEASE")
    {
        return context.base_version.to_owned();
    }
    if has_env(context.environment, "JAX_NIGHTLY") || has_env(context.environment, "JAXLIB_NIGHTLY")
    {
        return _version_from_todays_date_with(context);
    }
    _version_from_git_tree_with(context).unwrap_or_else(|| _version_from_todays_date_with(context))
}

/// Returns whether a wheel suffix denotes a release candidate.
pub fn _is_prerelease() -> bool {
    _is_prerelease_with(&ProcessEnvironment)
}

/// Testable equivalent of [`_is_prerelease`].
pub fn _is_prerelease_with(environment: &dyn Environment) -> bool {
    environment
        .get("WHEEL_VERSION_SUFFIX")
        .is_some_and(|suffix| suffix.starts_with("rc"))
}

fn has_env(environment: &dyn Environment, key: &str) -> bool {
    environment.get(key).is_some_and(|value| !value.is_empty())
}

fn nonempty_env(environment: &dyn Environment, key: &str) -> Option<String> {
    environment.get(key).filter(|value| !value.is_empty())
}

/// Parses dotted numeric components without narrowing Python integers.
pub fn _version_as_tuple(version: &str) -> Result<Vec<BigInt>, VersionError> {
    let mut result = Vec::new();
    for component in version.split('.') {
        if component.is_empty() {
            continue;
        }
        if component
            .chars()
            .all(|character| decimal_digit(character).is_some())
        {
            let mut digits = String::with_capacity(component.len());
            for character in component.chars() {
                digits.push(char::from(
                    b'0' + decimal_digit(character).expect("checked digit") as u8,
                ));
            }
            result.push(
                BigInt::parse_bytes(digits.as_bytes(), 10)
                    .ok_or_else(|| VersionError::InvalidVersionComponent(component.to_owned()))?,
            );
        } else if component.chars().all(is_python_digit) {
            return Err(VersionError::InvalidVersionComponent(component.to_owned()));
        }
    }
    Ok(result)
}

fn is_python_digit(character: char) -> bool {
    decimal_digit(character).is_some() || matches!(character, '¹' | '²' | '³' | '⁰'..='⁹')
}

fn decimal_digit(character: char) -> Option<u32> {
    let value = character as u32;
    if character.is_ascii_digit() {
        return Some(value - u32::from(b'0'));
    }
    const BLOCKS: &[(u32, u32)] = &[
        (0x0660, 0x0669),
        (0x06f0, 0x06f9),
        (0x07c0, 0x07c9),
        (0x0966, 0x096f),
        (0x09e6, 0x09ef),
        (0x0a66, 0x0a6f),
        (0x0ae6, 0x0aef),
        (0x0b66, 0x0b6f),
        (0x0be6, 0x0bef),
        (0x0c66, 0x0c6f),
        (0x0ce6, 0x0cef),
        (0x0d66, 0x0d6f),
        (0x0de6, 0x0def),
        (0x0e50, 0x0e59),
        (0x0ed0, 0x0ed9),
        (0x0f20, 0x0f29),
        (0x1040, 0x1049),
        (0x1090, 0x1099),
        (0x1946, 0x194f),
        (0x19d0, 0x19d9),
        (0x17e0, 0x17e9),
        (0x1810, 0x1819),
        (0x1a80, 0x1a89),
        (0x1b50, 0x1b59),
        (0x1bb0, 0x1bb9),
        (0x1c40, 0x1c49),
        (0x1c50, 0x1c59),
        (0xa620, 0xa629),
        (0xa8d0, 0xa8d9),
        (0xa900, 0xa909),
        (0xa9d0, 0xa9d9),
        (0xa9f0, 0xa9f9),
        (0xaa50, 0xaa59),
        (0xabf0, 0xabf9),
        (0x104a0, 0x104a9),
        (0x10d30, 0x10d39),
        (0x11066, 0x1106f),
        (0x110f0, 0x110f9),
        (0x11136, 0x1113f),
        (0x111d0, 0x111d9),
        (0x112f0, 0x112f9),
        (0x11450, 0x11459),
        (0x114d0, 0x114d9),
        (0x11650, 0x11659),
        (0x116c0, 0x116c9),
        (0x11730, 0x11739),
        (0x118e0, 0x118e9),
        (0x11950, 0x11959),
        (0x11c50, 0x11c59),
        (0x11d50, 0x11d59),
        (0x11da0, 0x11da9),
        (0x11fc0, 0x11fc9),
        (0x16a60, 0x16a69),
        (0x16ac0, 0x16ac9),
        (0x16b50, 0x16b59),
        (0x1e140, 0x1e149),
        (0x1e2f0, 0x1e2f9),
        (0x1e4f0, 0x1e4f9),
        (0x1d7ce, 0x1d7d7),
        (0x1d7d8, 0x1d7e1),
        (0x1d7e2, 0x1d7eb),
        (0x1d7ec, 0x1d7f5),
        (0x1d7f6, 0x1d7ff),
        (0xff10, 0xff19),
    ];
    BLOCKS
        .iter()
        .find_map(|(start, end)| (*start..=*end).contains(&value).then(|| value - *start))
}

/// Rewrites the two Rust metadata declarations in a copied version source.
pub fn write_version_file(
    path: &Path,
    release_version: &str,
    git_hash: Option<&str>,
) -> Result<(), VersionError> {
    let original = fs::read_to_string(path)?;
    let release_replacement = format!(
        "pub const RELEASE_VERSION: Option<&str> = Some({});",
        rust_string_literal(release_version)
    );
    let mut updated = replace_marker(&original, RELEASE_MARKER, &release_replacement)?;
    if let Some(git_hash) = git_hash {
        let git_replacement = format!(
            "pub const GIT_HASH: Option<&str> = Some({});",
            rust_string_literal(git_hash)
        );
        updated = replace_marker(&updated, GIT_HASH_MARKER, &git_replacement)?;
    }
    fs::write(path, updated)?;
    Ok(())
}

fn replace_marker(
    contents: &str,
    marker: &'static str,
    replacement: &str,
) -> Result<String, VersionError> {
    let found = contents.matches(marker).count();
    if found != 2 {
        return Err(VersionError::InvalidMarkerCount { marker, found });
    }
    Ok(contents.replace(marker, replacement))
}

fn rust_string_literal(value: &str) -> String {
    format!("\"{}\"", value.escape_default())
}

/// Runs the Rust equivalent of the source `_build_py.run` adapter.
pub fn run_build_py<F>(
    build_lib: &Path,
    package_source_path: &Path,
    source_filename: &str,
    release_version: Option<&str>,
    build_version: &str,
    git_hash: Option<&str>,
    base_build: F,
) -> Result<(), BuildError>
where
    F: FnOnce() -> Result<(), BuildError>,
{
    if release_version.is_some() {
        return base_build();
    }
    let target = build_lib.join(package_source_path).join(source_filename);
    if target.is_file() {
        fs::remove_file(&target)?;
    }
    base_build()?;
    write_version_file(&target, build_version, git_hash)
}

/// Runs the Rust equivalent of the source `_sdist.make_release_tree` adapter.
pub fn run_sdist<F>(
    base_directory: &Path,
    package_source_path: &Path,
    source_filename: &str,
    release_version: Option<&str>,
    build_version: &str,
    git_hash: Option<&str>,
    base_release_tree: F,
) -> Result<(), BuildError>
where
    F: FnOnce() -> Result<(), BuildError>,
{
    base_release_tree()?;
    if release_version.is_none() {
        let target = base_directory
            .join(package_source_path)
            .join(source_filename);
        write_version_file(&target, build_version, git_hash)?;
    }
    Ok(())
}

fn local_date_from_unix_timestamp(timestamp: i64) -> Option<String> {
    local_date_from_unix_timestamp_platform(timestamp)
}

#[cfg(unix)]
fn local_date_from_unix_timestamp_platform(timestamp: i64) -> Option<String> {
    use std::mem::MaybeUninit;
    let timestamp: libc::time_t = timestamp.try_into().ok()?;
    let mut local = MaybeUninit::<libc::tm>::uninit();
    let result = unsafe { libc::localtime_r(&timestamp, local.as_mut_ptr()) };
    if result.is_null() {
        return None;
    }
    let local = unsafe { local.assume_init() };
    format_tm(local.tm_year, local.tm_mon, local.tm_mday)
}

#[cfg(windows)]
fn local_date_from_unix_timestamp_platform(timestamp: i64) -> Option<String> {
    windows_local_date_from_unix_timestamp(timestamp)
}

#[cfg(not(any(unix, windows)))]
fn local_date_from_unix_timestamp_platform(timestamp: i64) -> Option<String> {
    Some(utc_date_from_unix_timestamp(timestamp))
}

#[cfg(unix)]
fn format_tm(year_since_1900: i32, month_zero_based: i32, day: i32) -> Option<String> {
    let year = year_since_1900.checked_add(1900)?;
    let month = month_zero_based.checked_add(1)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(format!("{year:04}{month:02}{day:02}"))
}

#[cfg(windows)]
#[repr(C)]
struct WindowsSystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[cfg(windows)]
#[repr(C)]
struct WindowsFileTime {
    low: u32,
    high: u32,
}

#[cfg(windows)]
unsafe extern "system" {
    fn FileTimeToLocalFileTime(
        utc_file_time: *const WindowsFileTime,
        local_file_time: *mut WindowsFileTime,
    ) -> i32;
    fn FileTimeToSystemTime(
        file_time: *const WindowsFileTime,
        system_time: *mut WindowsSystemTime,
    ) -> i32;
}

#[cfg(windows)]
fn windows_local_date_from_unix_timestamp(timestamp: i64) -> Option<String> {
    const WINDOWS_EPOCH_OFFSET: i64 = 11_644_473_600;
    let ticks = timestamp
        .checked_add(WINDOWS_EPOCH_OFFSET)?
        .checked_mul(10_000_000)?;
    if ticks < 0 {
        return None;
    }
    let utc = WindowsFileTime {
        low: ticks as u32,
        high: (ticks as u64 >> 32) as u32,
    };
    let mut local = WindowsFileTime { low: 0, high: 0 };
    let mut system = WindowsSystemTime {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        milliseconds: 0,
    };
    let converted = unsafe { FileTimeToLocalFileTime(&utc, &mut local) } != 0;
    let converted = converted && unsafe { FileTimeToSystemTime(&local, &mut system) } != 0;
    converted.then(|| format!("{:04}{:02}{:02}", system.year, system.month, system.day))
}

#[cfg(not(any(unix, windows)))]
fn utc_date_from_unix_timestamp(timestamp: i64) -> String {
    let days = timestamp.div_euclid(86_400);
    let (year, month, day) = civil_date_from_days(days);
    format!("{year:04}{month:02}{day:02}")
}

#[cfg(not(any(unix, windows)))]
fn civil_date_from_days(days_since_1970: i64) -> (i64, u32, u32) {
    let adjusted = days_since_1970 + 719_468;
    let era = if adjusted >= 0 {
        adjusted / 146_097
    } else {
        (adjusted - 146_096) / 146_097
    };
    let day_of_era = adjusted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_part = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_part + 2) / 5 + 1;
    let month = month_part + if month_part < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month as u32, day as u32)
}
