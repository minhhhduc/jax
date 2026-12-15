//! Function-like macro facades for `jax._src.interpreters.batching`.

#[macro_export]
macro_rules! batching_flatten_fun_for_vmap {
    ($fun:expr, $in_tree:expr $(,)?) => {{ $crate::_src::interpreters::batching::flatten_fun_for_vmap($fun, $in_tree) }};
}

#[macro_export]
macro_rules! batching_batch_subtrace {
    ($fun:expr, $parent:expr, $tag:expr, $axis_data:expr, $in_dims:expr, $in_vals:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::batching::batch_subtrace(
            $fun, $parent, $tag, $axis_data, $in_dims, $in_vals, $prov,
        )
    }};
}

#[macro_export]
macro_rules! batching_batch_jaxpr {
    ($jaxpr:expr, $axis_data:expr, $in_batched:expr, $instantiate:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::batching::batch_jaxpr(
            $jaxpr,
            $axis_data,
            $in_batched,
            $instantiate,
            $prov,
        )
    }};
}

#[macro_export]
macro_rules! batching_batch_jaxpr_axes {
    ($jaxpr:expr, $axis_data:expr, $in_axes:expr, $out_axes_dest:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::batching::batch_jaxpr_axes(
            $jaxpr,
            $axis_data,
            $in_axes,
            $out_axes_dest,
            $prov,
        )
    }};
}

pub use crate::{
    batching_batch_jaxpr as batch_jaxpr, batching_batch_jaxpr_axes as batch_jaxpr_axes,
    batching_batch_subtrace as batch_subtrace,
    batching_flatten_fun_for_vmap as flatten_fun_for_vmap,
};
