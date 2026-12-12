//! Function-like macro forward for the pure `jax._src.lib` version gate.

/// Check the native version through the canonical function implementation.
///
/// Each input expression occurs once and the function remains the sole owner
/// of parsing, comparison, and error behavior.
#[macro_export]
macro_rules! check_jaxlib_version {
    ($jax_version:expr, $jaxlib_version:expr, $minimum_jaxlib_version:expr $(,)?) => {{
        $crate::_src::lib::check_jaxlib_version(
            $jax_version,
            $jaxlib_version,
            $minimum_jaxlib_version,
        )
    }};
}

pub use crate::check_jaxlib_version;
