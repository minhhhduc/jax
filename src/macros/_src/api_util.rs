//! Function-like macro facades for `jax._src.api_util`.

#[macro_export]
macro_rules! api_util_ensure_inbounds {
    ($allow_invalid:expr, $num_args:expr, $argnums:expr $(,)?) => {{ $crate::_src::api_util::ensure_inbounds($allow_invalid, $num_args, $argnums) }};
}

#[macro_export]
macro_rules! api_util_flatten_fun {
    ($fun:expr, $in_tree:expr $(,)?) => {{ $crate::_src::api_util::flatten_fun($fun, $in_tree) }};
}

#[macro_export]
macro_rules! api_util_flatten_fun_nokwargs {
    ($fun:expr, $in_tree:expr $(,)?) => {{ $crate::_src::api_util::flatten_fun_nokwargs($fun, $in_tree) }};
}

#[macro_export]
macro_rules! api_util_argnums_partial {
    ($fun:expr, $dyn_argnums:expr, $args:expr $(,)?) => {{ $crate::_src::api_util::argnums_partial($fun, $dyn_argnums, $args, None, true) }};
    ($fun:expr, $dyn_argnums:expr, $args:expr, $static_aux:expr, $require_hashable:expr $(,)?) => {{
        $crate::_src::api_util::argnums_partial(
            $fun,
            $dyn_argnums,
            $args,
            $static_aux,
            $require_hashable,
        )
    }};
}

#[macro_export]
macro_rules! api_util_rebase_donate_argnums {
    ($donate:expr, $static:expr $(,)?) => {{ $crate::_src::api_util::rebase_donate_argnums($donate, $static) }};
}

#[macro_export]
macro_rules! api_util_flatten_axes {
    ($name:expr, $treedef:expr, $axis_tree:expr $(,)?) => {{ $crate::_src::api_util::flatten_axes($name, $treedef, $axis_tree, false, false) }};
    ($name:expr, $treedef:expr, $axis_tree:expr, $kws:expr, $tupled:expr $(,)?) => {{ $crate::_src::api_util::flatten_axes($name, $treedef, $axis_tree, $kws, $tupled) }};
}

#[macro_export]
macro_rules! api_util__validate_argnums {
    ($signature:expr, $argnums:expr, $argnums_name:expr $(,)?) => {{ $crate::_src::api_util::_validate_argnums($signature, $argnums, $argnums_name) }};
}

#[macro_export]
macro_rules! api_util__validate_argnames {
    ($signature:expr, $argnames:expr, $argnames_name:expr $(,)?) => {{ $crate::_src::api_util::_validate_argnames($signature, $argnames, $argnames_name) }};
}

#[macro_export]
macro_rules! api_util__assert_no_intersection {
    ($static_argnames:expr, $donate_argnames:expr $(,)?) => {{ $crate::_src::api_util::_assert_no_intersection($static_argnames, $donate_argnames) }};
}

#[macro_export]
macro_rules! api_util_resolve_argnums {
    ($fun_name:expr, $signature:expr, $donate_argnums:expr, $donate_argnames:expr, $static_argnums:expr, $static_argnames:expr $(,)?) => {{
        $crate::_src::api_util::resolve_argnums(
            $fun_name,
            $signature,
            $donate_argnums,
            $donate_argnames,
            $static_argnums,
            $static_argnames,
        )
    }};
}

#[macro_export]
macro_rules! api_util__non_static_arg_names {
    ($signature:expr, $args:expr, $kwargs:expr, $static_argnums:expr, $static_argnames:expr $(,)?) => {{
        $crate::_src::api_util::_non_static_arg_names(
            $signature,
            $args,
            $kwargs,
            $static_argnums,
            $static_argnames,
        )
    }};
}

#[macro_export]
macro_rules! api_util__ensure_str {
    ($value:expr $(,)?) => {{ $crate::_src::api_util::_ensure_str($value) }};
}

#[macro_export]
macro_rules! api_util__ensure_str_tuple {
    ($value:expr $(,)?) => {{ $crate::_src::api_util::_ensure_str_tuple($value) }};
}

#[macro_export]
macro_rules! api_util__ensure_index {
    ($value:expr $(,)?) => {{ $crate::_src::api_util::_ensure_index($value) }};
}

#[macro_export]
macro_rules! api_util__ensure_index_tuple {
    ($value:expr $(,)?) => {{ $crate::_src::api_util::_ensure_index_tuple($value) }};
}

pub use crate::{
    api_util__assert_no_intersection as _assert_no_intersection,
    api_util__ensure_index as _ensure_index, api_util__ensure_index_tuple as _ensure_index_tuple,
    api_util__ensure_str as _ensure_str, api_util__ensure_str_tuple as _ensure_str_tuple,
    api_util__non_static_arg_names as _non_static_arg_names,
    api_util__validate_argnames as _validate_argnames,
    api_util__validate_argnums as _validate_argnums, api_util_argnums_partial as argnums_partial,
    api_util_ensure_inbounds as ensure_inbounds, api_util_flatten_axes as flatten_axes,
    api_util_flatten_fun as flatten_fun, api_util_flatten_fun_nokwargs as flatten_fun_nokwargs,
    api_util_rebase_donate_argnums as rebase_donate_argnums,
    api_util_resolve_argnums as resolve_argnums,
};
