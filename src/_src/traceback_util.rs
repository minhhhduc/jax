//! Traceback exclusion and filtering boundary from `jax._src.traceback_util`.

use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::{LazyLock, RwLock};

use super::core::{SourceError, SourceErrorClass};

static EXCLUDE_PATHS: LazyLock<RwLock<Vec<String>>> = LazyLock::new(|| RwLock::new(Vec::new()));

pub const JAX_MESSAGE_APPEND: &str = "The stack trace below excludes JAX-internal frames.\nThe preceding is the original exception that occurred, unmodified.\n\n--------------------";

pub const SIMPLIFIED_TB_MSG: &str = "For simplicity, JAX has removed its internal frames from the traceback of the following exception. Set JAX_TRACEBACK_FILTERING=off to include these.";

/// Register a path prefix whose frames are excluded from filtered tracebacks.
pub fn register_exclusion(path: impl Into<String>) {
    let path = path.into();
    EXCLUDE_PATHS
        .write()
        .expect("traceback exclusion lock poisoned")
        .push(path);
}

/// Snapshot currently registered exclusion path prefixes.
pub fn exclude_paths() -> Vec<String> {
    EXCLUDE_PATHS
        .read()
        .expect("traceback exclusion lock poisoned")
        .clone()
}

fn normalize_path(raw: &str) -> PathBuf {
    let path = Path::new(raw);
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for component in abs.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(
                    normalized.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    normalized.pop();
                }
            }
            other => normalized.push(other),
        }
    }
    normalized
}

/// Return `true` when `path` is equal to or nested beneath `path_prefix`.
/// Cross-drive paths on Windows return `false`.
pub fn path_starts_with(path: &str, path_prefix: &str) -> bool {
    let norm_path = normalize_path(path);
    let norm_prefix = normalize_path(path_prefix);
    let mut p_comps = norm_path.components();
    let mut pre_comps = norm_prefix.components();

    loop {
        match (pre_comps.next(), p_comps.next()) {
            (None, _) => return true,
            (Some(_), None) => return false,
            (Some(Component::Prefix(a)), Some(Component::Prefix(b))) => {
                if !a
                    .as_os_str()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
                {
                    return false;
                }
            }
            (Some(a), Some(b)) => {
                #[cfg(windows)]
                let eq = a
                    .as_os_str()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy());
                #[cfg(not(windows))]
                let eq = a == b;
                if !eq {
                    return false;
                }
            }
        }
    }
}

/// Return `true` if `filename` is outside all registered JAX exclusion prefixes.
pub fn include_filename(filename: &str) -> bool {
    let prefixes = exclude_paths();
    !prefixes
        .iter()
        .any(|prefix| path_starts_with(filename, prefix))
}

/// Heuristic filter matching upstream `_ignore_known_hidden_frame`.
pub fn is_ignored_hidden_frame(filename: &str) -> bool {
    filename.contains("importlib._bootstrap")
}

/// Source-ordered stack frame entry used by [`filter_traceback`] and [`api_boundary`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TracebackFrame {
    pub filename: String,
    pub name: String,
    pub lineno: usize,
}

/// Retain only user frames not excluded by [`register_exclusion`].
pub fn filter_traceback(frames: &[TracebackFrame]) -> Vec<TracebackFrame> {
    frames
        .iter()
        .filter(|frame| include_filename(&frame.filename))
        .cloned()
        .collect()
}

/// Marker error message carrying unfiltered stack trace summary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnfilteredStackTrace(pub String);

impl fmt::Display for UnfilteredStackTrace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UnfilteredStackTrace {}

/// Simplified traceback note attached in `quiet_remove_frames` / `auto` mode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SimplifiedTraceback;

impl fmt::Display for SimplifiedTraceback {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(SIMPLIFIED_TB_MSG)
    }
}

impl std::error::Error for SimplifiedTraceback {}

/// Filtering modes corresponding to `JAX_TRACEBACK_FILTERING`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TracebackFilteringMode {
    Auto,
    Off,
    QuietRemoveFrames,
    RemoveFrames,
    TracebackHide,
}

impl TracebackFilteringMode {
    pub fn parse(mode: &str) -> Result<Self, SourceError> {
        match mode {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            "quiet_remove_frames" => Ok(Self::QuietRemoveFrames),
            "remove_frames" => Ok(Self::RemoveFrames),
            "tracebackhide" => Ok(Self::TracebackHide),
            _ => Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("JAX_TRACEBACK_FILTERING={mode} is not a valid value."),
            )),
        }
    }
}

/// Wrap `f` in a JAX traceback-filtering boundary.
pub fn api_boundary<T, F>(
    mode: TracebackFilteringMode,
    frames: &[TracebackFrame],
    f: F,
) -> Result<T, SourceError>
where
    F: FnOnce() -> Result<T, SourceError>,
{
    match f() {
        Ok(value) => Ok(value),
        Err(error) => {
            let class = error.class();
            let base_message = error.message().to_owned();
            match mode {
                TracebackFilteringMode::Off | TracebackFilteringMode::TracebackHide => Err(error),
                TracebackFilteringMode::Auto | TracebackFilteringMode::QuietRemoveFrames => {
                    Err(SourceError::with_cause(
                        class,
                        format!("{base_message}\n--------------------\n{SIMPLIFIED_TB_MSG}"),
                        error,
                    ))
                }
                TracebackFilteringMode::RemoveFrames => {
                    let filtered = filter_traceback(frames);
                    let mut summary = String::new();
                    for frame in &filtered {
                        summary.push_str(&format!(
                            "\n  File \"{}\", line {}, in {}",
                            frame.filename, frame.lineno, frame.name
                        ));
                    }
                    let msg = format!("{base_message}\n\n{JAX_MESSAGE_APPEND}{summary}");
                    let cause = UnfilteredStackTrace(msg.clone());
                    Err(SourceError::with_cause(class, msg, cause))
                }
            }
        }
    }
}
