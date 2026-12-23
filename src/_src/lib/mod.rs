//! Python-free version checks from `jax._src.lib`.
//!
//! The native bootstrap that surrounds this helper remains a separate
//! integration frontier. This module owns only the pure version gate and
//! deliberately does not discover or invent a native version.

pub mod _profiler;
pub mod mlir;
pub mod mosaic_gpu;
pub mod triton;

pub const LIB_PUBLIC_EXPORTS: &[&str] = &["check_jaxlib_version", "cuda_path_from_environment"];

pub fn has_lib_export(name: &str) -> bool {
    LIB_PUBLIC_EXPORTS.contains(&name)
}

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use num_bigint::BigInt;

/// Errors raised by [`check_jaxlib_version`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JaxlibVersionError {
    /// A version did not begin with an ASCII dotted numeric prefix.
    ///
    /// The source diagnostic intentionally calls every failed input a
    /// `jaxlib` version, including when the offending input was the JAX or
    /// minimum version. The original input is retained for inspection.
    Parse { input: String },
    /// The native version is older than the minimum required version.
    BelowMinimum {
        jaxlib_version: String,
        minimum_jaxlib_version: String,
    },
    /// The native version is newer than the JAX version.
    NewerThanJax {
        jaxlib_version: String,
        jax_version: String,
    },
}

impl JaxlibVersionError {
    /// Return the original input for a parse failure, if this is one.
    pub fn parse_input(&self) -> Option<&str> {
        match self {
            Self::Parse { input } => Some(input),
            Self::BelowMinimum { .. } | Self::NewerThanJax { .. } => None,
        }
    }
}

impl fmt::Display for JaxlibVersionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse { input } => {
                write!(formatter, "Unable to parse jaxlib version '{input}'")
            }
            Self::BelowMinimum {
                jaxlib_version,
                minimum_jaxlib_version,
            } => write!(
                formatter,
                "jaxlib is version {jaxlib_version}, but this version of jax requires version >= {minimum_jaxlib_version}."
            ),
            Self::NewerThanJax {
                jaxlib_version,
                jax_version,
            } => write!(
                formatter,
                "jaxlib version {jaxlib_version} is newer than and incompatible with jax version {jax_version}. Please update your jax and/or jaxlib packages."
            ),
        }
    }
}

impl Error for JaxlibVersionError {}

/// Check a native jaxlib version against the JAX and minimum-version bounds.
///
/// This is the pure portion of `jax/jax/_src/lib/__init__.py`. Each input is
/// parsed as the longest prefix matching `[0-9]+(?:\.[0-9]+)*`; any suffix is
/// accepted, while leading text and non-ASCII digits are rejected. Components
/// remain [`BigInt`] values so version strings are never narrowed to a machine
/// integer.
pub fn check_jaxlib_version(
    jax_version: &str,
    jaxlib_version: &str,
    minimum_jaxlib_version: &str,
) -> Result<Vec<BigInt>, JaxlibVersionError> {
    // Keep this order aligned with the source. The source's parse diagnostic
    // says "jaxlib" for all three inputs, so only the original value differs.
    let jax = parse_version(jax_version)?;
    let minimum = parse_version(minimum_jaxlib_version)?;
    let jaxlib = parse_version(jaxlib_version)?;

    if jaxlib < minimum {
        return Err(JaxlibVersionError::BelowMinimum {
            jaxlib_version: jaxlib_version.to_owned(),
            minimum_jaxlib_version: minimum_jaxlib_version.to_owned(),
        });
    }

    if jaxlib > jax {
        return Err(JaxlibVersionError::NewerThanJax {
            jaxlib_version: jaxlib_version.to_owned(),
            jax_version: jax_version.to_owned(),
        });
    }

    Ok(jaxlib)
}

/// Source `_cuda_path`'s environment/runfiles portion.
///
/// CUDA package discovery remains native/provider-owned; this preserves the
/// source precedence for explicit `CUDA_ROOT` and Bazel runfiles.
pub fn cuda_path_from_environment(
    cuda_root: Option<&str>,
    python_runfiles: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(path) = cuda_root {
        return Some(PathBuf::from(path));
    }
    let runfiles = python_runfiles?;
    std::fs::read_dir(runfiles)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains("cuda_nvcc"))
                && (path.join("bin").join("ptxas").exists()
                    || path.join("bin").join("nvdisasm").exists())
        })
}

/// Parse the longest ASCII dotted-numeric prefix accepted by the source
/// regular expression. In particular, `1.2rc1` becomes `(1, 2)` and
/// `1.2.abc` becomes `(1, 2)`; a failed optional dotted component does not
/// invalidate the already matched prefix.
fn parse_version(value: &str) -> Result<Vec<BigInt>, JaxlibVersionError> {
    let bytes = value.as_bytes();
    let mut end = 0;
    let mut components = Vec::new();

    let Some(component_end) = consume_ascii_digits(bytes, end) else {
        return Err(JaxlibVersionError::Parse {
            input: value.to_owned(),
        });
    };
    end = component_end;
    components.push(parse_component(&value[..end]));

    while bytes.get(end) == Some(&b'.') {
        let Some(next_end) = consume_ascii_digits(bytes, end + 1) else {
            break;
        };
        let component = &value[end + 1..next_end];
        components.push(parse_component(component));
        end = next_end;
    }

    components
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| JaxlibVersionError::Parse {
            input: value.to_owned(),
        })
}

fn consume_ascii_digits(bytes: &[u8], start: usize) -> Option<usize> {
    let mut end = start;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    (end > start).then_some(end)
}

fn parse_component(component: &str) -> Result<BigInt, ()> {
    BigInt::parse_bytes(component.as_bytes(), 10).ok_or(())
}
