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
macro_rules! batching_register_vmappable {
    ($data_type:expr, $spec_type:expr, $axis_size_type:expr, $to_elt:expr, $from_elt:expr, $make_iota:expr $(,)?) => {{
        $crate::_src::interpreters::batching::register_vmappable(
            $data_type,
            $spec_type,
            $axis_size_type,
            $to_elt,
            $from_elt,
            $make_iota,
        )
    }};
}

#[macro_export]
macro_rules! batching_unregister_vmappable {
    ($data_type:expr $(,)?) => {{ $crate::_src::interpreters::batching::unregister_vmappable($data_type) }};
}

#[macro_export]
macro_rules! batching_is_vmappable {
    ($value:expr $(,)?) => {{ $crate::_src::interpreters::batching::is_vmappable($value) }};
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
macro_rules! batching_expand_dims_batcher {
    ($prim:expr, $parent:expr, $args:expr, $dims:expr, $params:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::batching::expand_dims_batcher(
            $prim, $parent, $args, $dims, $params, $prov,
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

#[macro_export]
macro_rules! batching__merge_bdims {
    ($left:expr, $right:expr, $prov:expr $(,)?) => {{ $crate::_src::interpreters::batching::_merge_bdims($left, $right, $prov) }};
}

pub use crate::{
    batching__merge_bdims as _merge_bdims, batching__merge_bdims as merge_bdims,
    batching_batch_jaxpr as batch_jaxpr, batching_batch_jaxpr_axes as batch_jaxpr_axes,
    batching_batch_subtrace as batch_subtrace, batching_batch_subtrace_2 as batch_subtrace_2,
    batching_defvectorized as defvectorized, batching_expand_dims_batcher as expand_dims_batcher,
    batching_flatten_fun_for_vmap as flatten_fun_for_vmap, batching_is_vmappable as is_vmappable,
    batching_make_iota as make_iota, batching_register_vmappable as register_vmappable,
    batching_unregister_vmappable as unregister_vmappable,
    batching_vectorized_batcher as vectorized_batcher,
};
