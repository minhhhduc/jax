//! Function-like macro forms for `jax::_src::custom_api_util`.

/// Forward registration to the shared function implementation.
///
/// The expression is evaluated once and the class token is returned unchanged.
#[macro_export]
macro_rules! register_custom_decorator_type {
    ($class:expr $(,)?) => {{ $crate::_src::custom_api_util::register_custom_decorator_type($class) }};
}

pub use crate::register_custom_decorator_type;
