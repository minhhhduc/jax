//! Macro facades for `jax::_src::custom_derivatives`.

#[macro_export]
macro_rules! custom_derivatives_custom_jvp {
    ($name:expr, $fun:expr, $nondiff_argnums:expr $(,)?) => {{ $crate::_src::custom_derivatives::CustomJvp::new($name, $fun, $nondiff_argnums) }};
}

#[macro_export]
macro_rules! custom_derivatives_custom_vjp {
    ($name:expr, $fun:expr, $nondiff_argnums:expr $(,)?) => {{ $crate::_src::custom_derivatives::CustomVjp::new($name, $fun, $nondiff_argnums) }};
}

#[macro_export]
macro_rules! custom_derivatives_custom_gradient {
    ($name:expr, $fun:expr $(,)?) => {{ $crate::_src::custom_derivatives::custom_gradient($name, $fun) }};
}

#[macro_export]
macro_rules! custom_derivatives_closure_convert {
    ($fun:expr, $example_avals:expr, $provider:expr, $runtime:expr $(,)?) => {{ $crate::_src::custom_derivatives::closure_convert($fun, $example_avals, $provider, $runtime) }};
}

pub use crate::{
    custom_derivatives_closure_convert as closure_convert,
    custom_derivatives_custom_gradient as custom_gradient,
    custom_derivatives_custom_jvp as custom_jvp, custom_derivatives_custom_vjp as custom_vjp,
};
