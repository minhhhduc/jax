//! Public facade for `jax.api_util`.

use crate::_src::core::CoreIrError;

pub use crate::_src::api_util::*;
pub use crate::_src::core::shaped_abstractify;

pub const API_UTIL_PUBLIC_EXPORTS: &[&str] = &[
    "argnums_partial",
    "debug_info",
    "donation_vector",
    "flatten_axes",
    "flatten_fun",
    "flatten_fun_nokwargs",
    "rebase_donate_argnums",
    "safe_map",
    "shaped_abstractify",
];

pub fn has_api_util_export(name: &str) -> bool {
    API_UTIL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
