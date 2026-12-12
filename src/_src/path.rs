//! Local filesystem paths used by JAX's dump-directory helpers.
//!
//! The upstream module prefers `etils.epath` when it is installed, which
//! gives JAX paths for local and cloud filesystems. Rust's standard library
//! provides the local equivalent used here. Cloud-backed paths are not
//! implemented yet and remain an active part of the translation scope;
//! [`Path`] must not be treated as the full upstream `PathProtocol`.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::PathBuf;

/// The local path representation available to this Rust port.
///
/// This is deliberately a `PathBuf` rather than a cloud-capable path
/// protocol. In particular, URI-like paths are passed to the operating
/// system filesystem and do not acquire `etils.epath` semantics.
pub type Path = PathBuf;

/// Whether an `etils.epath`-style cloud path backend is available.
///
/// This is always false in the current local-filesystem slice. The upstream
/// optional backend remains untranslated rather than being represented by a
/// local `PathBuf`.
pub const EPATH_INSTALLED: bool = false;

const SPONGE_OUTPUT_DIR_ENV: &str = "TEST_UNDECLARED_OUTPUTS_DIR";
const SPONGE_OUTPUT_DIR_ERROR: &str = "Got output directory (e.g., via JAX_DUMP_IR_TO) 'sponge' but TEST_UNDECLARED_OUTPUTS_DIR is not defined.";

/// Make a dump directory, or return `None` when no directory was requested.
///
/// The special value `"sponge"` resolves through
/// `TEST_UNDECLARED_OUTPUTS_DIR`. A missing or empty value produces an
/// `InvalidInput` I/O error whose message matches upstream JAX's `ValueError`
/// text. Other filesystem failures from recursive directory creation are
/// returned unchanged.
pub fn make_jax_dump_dir(out_dir_path: &str) -> io::Result<Option<Path>> {
    make_jax_dump_dir_with_env(out_dir_path, |name| std::env::var_os(name))
}

/// Core implementation with an injected environment lookup.
///
/// The public helper above reads the process environment. This variant keeps
/// the same behavior available to tests and callers that already own an
/// environment resolver without mutating global process state.
#[doc(hidden)]
pub fn make_jax_dump_dir_with_env<F>(out_dir_path: &str, get_env: F) -> io::Result<Option<Path>>
where
    F: FnOnce(&str) -> Option<OsString>,
{
    if out_dir_path.is_empty() {
        return Ok(None);
    }

    let out_dir_path = if out_dir_path == "sponge" {
        let Some(path) = get_env(SPONGE_OUTPUT_DIR_ENV) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                SPONGE_OUTPUT_DIR_ERROR,
            ));
        };
        if path.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                SPONGE_OUTPUT_DIR_ERROR,
            ));
        }
        PathBuf::from(path)
    } else {
        PathBuf::from(out_dir_path)
    };

    fs::create_dir_all(&out_dir_path)?;
    Ok(Some(out_dir_path))
}

/// Call [`make_jax_dump_dir`] while evaluating the path expression once.
#[macro_export]
macro_rules! make_jax_dump_dir {
    ($out_dir_path:expr $(,)?) => {{ $crate::_src::path::make_jax_dump_dir($out_dir_path) }};
}
