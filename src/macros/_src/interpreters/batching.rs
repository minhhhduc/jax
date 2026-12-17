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

#[macro_export]
macro_rules! batching_make_iota {
    ($axis_size:expr, $prov:expr $(,)?) => {{ $crate::_src::interpreters::batching::make_iota($axis_size, $prov) }};
}

#[macro_export]
macro_rules! batching_defvectorized {
    ($prim:expr $(,)?) => {{ $crate::_src::interpreters::batching::defvectorized($prim) }};
}

#[macro_export]
macro_rules! batching_vectorized_batcher {
    ($prim:expr, $parent:expr, $batched_args:expr, $batch_dims:expr, $params:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::batching::vectorized_batcher(
            $prim,
            $parent,
            $batched_args,
            $batch_dims,
            $params,
            $prov,
        )
    }};
}

#[macro_export]
macro_rules! batching_batch_subtrace_2 {
    ($fun:expr, $parent:expr, $tag:expr, $axis_data:expr, $in_dims:expr, $in_vals:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::batching::batch_subtrace_2(
            $fun, $parent, $tag, $axis_data, $in_dims, $in_vals, $prov,
        )
    }};
}

pub use crate::{
    batching_batch_jaxpr as batch_jaxpr, batching_batch_jaxpr_axes as batch_jaxpr_axes,
    batching_batch_subtrace as batch_subtrace, batching_batch_subtrace_2 as batch_subtrace_2,
    batching_defvectorized as defvectorized, batching_flatten_fun_for_vmap as flatten_fun_for_vmap,
    batching_make_iota as make_iota, batching_vectorized_batcher as vectorized_batcher,
};
