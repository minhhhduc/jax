//! Deprecation lookup fixture from `deprecation_module.py`.

use std::sync::Arc;

use crate::_src::deprecations::{
    AttributeLookupError, DeprecatedAttribute, DeprecationLookup, deprecation_getattr,
};

pub const MODULE_NAME: &str = "jax._src.internal_test_util.deprecation_module";

#[allow(non_upper_case_globals)]
pub const x: i32 = 42;

#[allow(non_upper_case_globals)]
pub const deprecated_y: i32 = 101;

pub fn deprecation_lookup() -> DeprecationLookup<i32> {
    deprecation_getattr(
        MODULE_NAME,
        [
            (
                "y".to_owned(),
                DeprecatedAttribute::warning("Please use x", deprecated_y),
            ),
            (
                "z".to_owned(),
                DeprecatedAttribute::accelerated("Please do not use z"),
            ),
        ],
    )
}

pub fn __getattr__(name: &str) -> Result<Arc<i32>, AttributeLookupError> {
    deprecation_lookup().get(name)
}
