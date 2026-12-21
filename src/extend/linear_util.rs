//! Public linear-util exports following `jax.extend.linear_util`.

use indexmap::IndexMap;

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::tree_util::RustTreeAuxValue;

pub use crate::_src::linear_util::WrappedCallable;
pub use crate::_src::linear_util::{
    _missing_debug_info, StoreException, WrappedFun, WrappedFunCache, merge_linear_aux,
    transformation, transformation_with_aux, transformation_with_aux2, transformation2,
};

// The upstream public helper exposes the internal constructor under this
// private name; Rust's existing constructor is the same implementation.
pub use crate::_src::linear_util::wrap_init as _wrap_init;

/// Rust form of the source helper: optional debug metadata uses the source
/// deprecation path and the internal constructor remains shared.
pub fn wrap_init(
    f: WrappedCallable,
    params: Option<IndexMap<String, (CoreIrValue, RustTreeAuxValue)>>,
    debug_info: Option<crate::_src::linear_util::DebugInfo>,
) -> WrappedFun {
    let debug_info = debug_info.unwrap_or_else(|| {
        crate::_src::linear_util::_missing_debug_info("jax.extend.linear_util.wrap_init")
            .unwrap_or_else(|_| {
                crate::_src::linear_util::DebugInfo::new(
                    "missing_debug_info",
                    "<missing_debug_info>",
                    None,
                    crate::_src::linear_util::ResultPaths::Unknown,
                )
            })
    });
    let name = debug_info.func_name().to_owned();
    crate::_src::linear_util::wrap_init(name, f, params, debug_info)
}

/// Construct the Rust cache object used by the source `cache` decorator.
pub fn cache() -> WrappedFunCache {
    WrappedFunCache::new()
}

pub const LINEAR_UTIL_PUBLIC_EXPORTS: &[&str] = &[
    "StoreException",
    "WrappedFun",
    "cache",
    "merge_linear_aux",
    "transformation",
    "transformation_with_aux",
    "transformation2",
    "transformation_with_aux2",
    "wrap_init",
    "_missing_debug_info",
    "_wrap_init",
];
