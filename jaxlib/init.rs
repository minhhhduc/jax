//! Rust equivalent of the version export in `jaxlib/init.py`.

/// Pinned JAX/jaxlib baseline version.
#[allow(non_upper_case_globals)]
pub const __version__: &str = "0.12.1";
#[allow(non_upper_case_globals)]
pub const _minimum_jaxlib_version: &str = "0.12.1";
#[allow(non_upper_case_globals)]
pub const __version_info__: (u32, u32, u32) = (0, 12, 1);

pub fn version() -> &'static str {
    __version__
}
