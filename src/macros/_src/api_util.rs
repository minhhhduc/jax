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

pub use crate::{
    api_util_argnums_partial as argnums_partial, api_util_ensure_inbounds as ensure_inbounds,
    api_util_flatten_axes as flatten_axes, api_util_flatten_fun as flatten_fun,
    api_util_flatten_fun_nokwargs as flatten_fun_nokwargs,
    api_util_rebase_donate_argnums as rebase_donate_argnums,
};
