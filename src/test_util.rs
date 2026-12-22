//! Public facade for `jax.test_util`.

pub use crate::_src::test_util::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.test_util` facade.
pub const TEST_UTIL_PUBLIC_EXPORTS: &[&str] = &["check_grads", "check_jvp", "check_vjp"];

pub fn has_test_util_export(name: &str) -> bool {
    TEST_UTIL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
