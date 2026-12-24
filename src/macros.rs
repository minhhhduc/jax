//! Rust-only macro facades.
//!
//! Procedural macros are implemented in the separate `jax-macros` crate. This
//! module mirrors the translated API namespace while keeping bang macros in a
//! distinct Rust-only path from attribute macros.
//!
//! Top-level transformation bang macros (`jax::macros::jit!`,
//! `jax::macros::grad!`, etc.) use hidden crate-root `#[macro_export]` names so
//! they do not collide with the canonical `#[jax::jit]` / `#[jax::grad]`
//! attribute macros re-exported at the crate root. Each macro expands directly
//! to the corresponding `$crate::*` function call, evaluating arguments once
//! in exact left-to-right order.

pub mod _src;
pub mod extend;
pub mod numpy;
pub mod scipy;

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_jit {
    ($fun:expr $(,)?) => {{ $crate::jit($fun) }};
    ($fun:expr, $options:expr $(,)?) => {{ $crate::jit_with_options($fun, $options) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_grad {
    ($fun:expr $(,)?) => {{ $crate::grad($fun) }};
    ($fun:expr, $options:expr $(,)?) => {{ $crate::grad_with_options($fun, $options) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_value_and_grad {
    ($fun:expr $(,)?) => {{ $crate::value_and_grad($fun) }};
    ($fun:expr, $options:expr $(,)?) => {{ $crate::value_and_grad_with_options($fun, $options) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_vmap {
    ($fun:expr $(,)?) => {{ $crate::vmap($fun) }};
    ($fun:expr, $options:expr $(,)?) => {{ $crate::vmap_with_options($fun, $options) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_remat {
    ($fun:expr $(,)?) => {{ $crate::remat($fun) }};
    ($fun:expr, $options:expr $(,)?) => {{ $crate::remat_with_options($fun, $options) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_checkpoint {
    ($fun:expr $(,)?) => {{ $crate::checkpoint($fun) }};
    ($fun:expr, $options:expr $(,)?) => {{ $crate::checkpoint_with_options($fun, $options) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_custom_jvp {
    ($fun:expr $(,)?) => {{ $crate::custom_jvp($fun) }};
    ($fun:expr, $jvp:expr $(,)?) => {{ $crate::custom_jvp($fun).defjvp($jvp) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __jax_macro_custom_vjp {
    ($fun:expr $(,)?) => {{ $crate::custom_vjp($fun) }};
    ($fun:expr, $fwd:expr, $bwd:expr $(,)?) => {{ $crate::custom_vjp($fun).defvjp($fwd, $bwd) }};
}

pub use crate::{
    __jax_macro_checkpoint as checkpoint, __jax_macro_custom_jvp as custom_jvp,
    __jax_macro_custom_vjp as custom_vjp, __jax_macro_grad as grad, __jax_macro_jit as jit,
    __jax_macro_remat as remat, __jax_macro_value_and_grad as value_and_grad,
    __jax_macro_vmap as vmap,
};
