//! Public `jax.dtypes` namespace re-exporting `jax._src.dtypes`.

use crate::_src::core::CoreIrError;

pub use crate::_src::dtypes::*;

pub const DTYPES_PUBLIC_EXPORTS: &[&str] = &[
    "TypePromotionError",
    "bfloat16",
    "canonicalize_dtype",
    "extended",
    "finfo",
    "float0",
    "iinfo",
    "itemsize_bits",
    "issubdtype",
    "prng_key",
    "result_type",
    "scalar_type_of",
];

pub fn has_dtypes_export(name: &str) -> bool {
    DTYPES_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
