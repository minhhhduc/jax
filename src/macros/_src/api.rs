//! Macro facades for `jax::_src::api`.

#[macro_export]
macro_rules! api_disable_jit {
    ($disable:expr $(,)?) => {{ $crate::_src::api::disable_jit($disable) }};
}

#[macro_export]
macro_rules! api_named_scope {
    ($name:expr $(,)?) => {{ $crate::_src::api::named_scope($name) }};
}

#[macro_export]
macro_rules! api_clear_caches {
    () => {{ $crate::_src::api::clear_caches() }};
}

#[macro_export]
macro_rules! api_make_jaxpr {
    ($fun:expr, $static_argnums:expr, $args:expr, $return_shape:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::api::make_jaxpr(
            $fun,
            $static_argnums,
            $args,
            $return_shape,
            $provider,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! api_eval_shape {
    ($fun:expr, $args:expr, $provider:expr, $runtime:expr $(,)?) => {{ $crate::_src::api::eval_shape($fun, $args, $provider, $runtime) }};
}

#[macro_export]
macro_rules! api_jit {
    ($fun:expr, $options:expr, $backend:expr, $pe_provider:expr, $pe_runtime:expr $(,)?) => {{ $crate::_src::api::jit($fun, $options, $backend, $pe_provider, $pe_runtime) }};
}

#[macro_export]
macro_rules! api_jvp {
    ($fun:expr, $primals:expr, $tangents:expr, $has_aux:expr, $ad_provider:expr $(,)?) => {{ $crate::_src::api::jvp($fun, $primals, $tangents, $has_aux, $ad_provider) }};
}

#[macro_export]
macro_rules! api_vjp {
    ($fun:expr, $primals:expr, $has_aux:expr, $ad_provider:expr $(,)?) => {{ $crate::_src::api::vjp($fun, $primals, $has_aux, $ad_provider) }};
}

#[macro_export]
macro_rules! api_grad {
    ($fun:expr, $args:expr, $options:expr, $provider:expr $(,)?) => {{ $crate::_src::api::grad($fun, $args, $options, $provider) }};
}

#[macro_export]
macro_rules! api_value_and_grad {
    ($fun:expr, $args:expr, $options:expr, $provider:expr $(,)?) => {{ $crate::_src::api::value_and_grad($fun, $args, $options, $provider) }};
}

#[macro_export]
macro_rules! api_vmap {
    ($fun:expr, $args:expr, $in_axes:expr, $out_axes:expr, $axis_name:expr, $axis_size:expr, $batch_provider:expr $(,)?) => {{
        $crate::_src::api::vmap(
            $fun,
            $args,
            $in_axes,
            $out_axes,
            $axis_name,
            $axis_size,
            $batch_provider,
        )
    }};
}

pub use crate::{
    api_clear_caches as clear_caches, api_disable_jit as disable_jit, api_eval_shape as eval_shape,
    api_grad as grad, api_jit as jit, api_jvp as jvp, api_make_jaxpr as make_jaxpr,
    api_named_scope as named_scope, api_value_and_grad as value_and_grad, api_vjp as vjp,
    api_vmap as vmap,
};
