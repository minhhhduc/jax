//! Function-like macro facades for the bounded core shape/memory helpers.
//!
//! Each form forwards directly to the canonical function. The expression is
//! written once in the expansion, so providers with observable accessors keep
//! the source evaluation count and order.

#[macro_export]
macro_rules! gensym {
    () => {{ $crate::_src::core::gensym() }};
}

#[macro_export]
macro_rules! is_symbolic_dim {
    ($value:expr $(,)?) => {{ $crate::_src::core::is_symbolic_dim($value) }};
}

#[macro_export]
macro_rules! is_constant_dim {
    ($value:expr $(,)?) => {{ $crate::_src::core::is_constant_dim($value) }};
}

#[macro_export]
macro_rules! to_concrete_value {
    ($value:expr, $provider:expr $(,)?) => {{ $crate::_src::core::to_concrete_value($value, $provider) }};
}

#[macro_export]
macro_rules! is_concrete {
    ($value:expr, $provider:expr $(,)?) => {{ $crate::_src::core::is_concrete($value, $provider) }};
}

#[macro_export]
macro_rules! concrete_or_error {
    ($force:expr, $value:expr, $provider:expr $(,)?) => {{ $crate::_src::core::concrete_or_error($force, $value, "", $provider) }};
    ($force:expr, $value:expr, $context:expr, $provider:expr $(,)?) => {{ $crate::_src::core::concrete_or_error($force, $value, $context, $provider) }};
}

#[macro_export]
macro_rules! is_dim {
    ($value:expr $(,)?) => {{ $crate::_src::core::is_dim($value) }};
}

#[macro_export]
macro_rules! canonicalize_shape {
    ($shape:expr, $context:expr $(,)?) => {{ $crate::_src::core::canonicalize_shape($shape, $context) }};
}

#[macro_export]
macro_rules! canonicalize_dim {
    ($dimension:expr, $context:expr $(,)?) => {{ $crate::_src::core::canonicalize_dim($dimension, $context) }};
}

#[macro_export]
macro_rules! mem_kind_to_space {
    ($kind:expr $(,)?) => {{ $crate::_src::core::mem_kind_to_space($kind) }};
}

#[macro_export]
macro_rules! mem_space_to_kind {
    ($space:expr $(,)?) => {{ $crate::_src::core::mem_space_to_kind($space) }};
}

#[macro_export]
macro_rules! last_used {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::core::last_used($jaxpr) }};
}

#[macro_export]
macro_rules! clean_up_dead_vars {
    ($eqn:expr, $env:expr, $last_used:expr $(,)?) => {{ $crate::_src::core::clean_up_dead_vars($eqn, $env, $last_used) }};
}

#[macro_export]
macro_rules! primitive {
    ($name:expr $(,)?) => {{ $crate::_src::core::primitive($name) }};
}

#[macro_export]
macro_rules! primitive_ref {
    ($primitive:expr $(,)?) => {{ $crate::_src::core::primitive_ref($primitive) }};
}

#[macro_export]
macro_rules! primitive_get_bind_params {
    ($primitive:expr, $params:expr $(,)?) => {{ $crate::_src::core::primitive_get_bind_params($primitive, $params) }};
}

#[macro_export]
macro_rules! primitive_bind {
    ($primitive:expr, $context:expr, $value_provider:expr, $args:expr, $params:expr; $provider:ty, $owner:ty, $value_type:ty $(,)?) => {{
        $crate::_src::core::primitive_bind::<$provider, $owner, $value_type>(
            $primitive,
            $context,
            $value_provider,
            $args,
            $params,
        )
    }};
}

#[macro_export]
macro_rules! primitive_is_high {
    ($primitive:expr, $avals:expr, $params:expr $(,)?) => {{ $crate::_src::core::primitive_is_high($primitive, $avals, $params) }};
}

#[macro_export]
macro_rules! primitive_to_lojax {
    ($primitive:expr, $args:expr, $params:expr $(,)?) => {{ $crate::_src::core::primitive_to_lojax($primitive, $args, $params) }};
}

#[macro_export]
macro_rules! primitive_def_impl {
    ($primitive:expr, $callback:expr $(,)?) => {{ $crate::_src::core::primitive_def_impl($primitive, $callback) }};
}

#[macro_export]
macro_rules! primitive_def_abstract_eval {
    ($primitive:expr, $callback:expr $(,)?) => {{ $crate::_src::core::primitive_def_abstract_eval($primitive, $callback) }};
}

#[macro_export]
macro_rules! primitive_def_effectful_abstract_eval {
    ($primitive:expr, $callback:expr $(,)?) => {{ $crate::_src::core::primitive_def_effectful_abstract_eval($primitive, $callback) }};
}

#[macro_export]
macro_rules! primitive_def_effectful_abstract_eval2 {
    ($primitive:expr, $callback:expr $(,)?) => {{ $crate::_src::core::primitive_def_effectful_abstract_eval2($primitive, $callback) }};
}

#[macro_export]
macro_rules! primitive_get_impl {
    ($primitive:expr $(,)?) => {{ $crate::_src::core::primitive_get_impl($primitive) }};
}

#[macro_export]
macro_rules! primitive_get_abstract_eval {
    ($primitive:expr $(,)?) => {{ $crate::_src::core::primitive_get_abstract_eval($primitive) }};
}

#[macro_export]
macro_rules! primitive_call_impl {
    ($primitive:expr, $args:expr, $params:expr $(,)?) => {{ $crate::_src::core::primitive_call_impl($primitive, $args, $params) }};
}

#[macro_export]
macro_rules! primitive_abstract_eval {
    ($primitive:expr, $args:expr, $params:expr $(,)?) => {{ $crate::_src::core::primitive_abstract_eval($primitive, $args, $params) }};
}

#[macro_export]
macro_rules! trace_new {
    ($build:expr $(,)?) => {{ $crate::_src::core::trace_new($build) }};
}

#[macro_export]
macro_rules! trace_weak {
    ($trace:expr $(,)?) => {{ $crate::_src::core::trace_weak($trace) }};
}

#[macro_export]
macro_rules! trace_tag {
    () => {{ $crate::_src::core::trace_tag() }};
}

#[macro_export]
macro_rules! tracing_context {
    ($config:expr, $eval_trace:expr, $top_axis_env:expr $(,)?) => {{ $crate::_src::core::tracing_context($config, $eval_trace, $top_axis_env) }};
}

#[macro_export]
macro_rules! take_current_trace {
    ($context:expr $(,)?) => {{ $crate::_src::core::take_current_trace($context) }};
}

#[macro_export]
macro_rules! set_current_trace {
    ($context:expr, $trace:expr $(,)?) => {{ $crate::_src::core::set_current_trace($context, $trace, false) }};
    ($context:expr, $trace:expr, $check_leaks:expr $(,)?) => {{ $crate::_src::core::set_current_trace($context, $trace, $check_leaks) }};
}

#[macro_export]
macro_rules! extend_axis_env_nd {
    ($context:expr, $name_size_pairs:expr $(,)?) => {{ $crate::_src::core::extend_axis_env_nd($context, $name_size_pairs) }};
}

#[macro_export]
macro_rules! add_spmd_axis_names {
    ($context:expr, $axis_names:expr $(,)?) => {{ $crate::_src::core::add_spmd_axis_names($context, $axis_names) }};
}

#[macro_export]
macro_rules! add_explicit_mesh_axis_names {
    ($context:expr, $axis_names:expr $(,)?) => {{ $crate::_src::core::add_explicit_mesh_axis_names($context, $axis_names) }};
}

#[macro_export]
macro_rules! remove_explicit_mesh_axis_names {
    ($context:expr, $axis_names:expr $(,)?) => {{ $crate::_src::core::remove_explicit_mesh_axis_names($context, $axis_names) }};
}

#[macro_export]
macro_rules! get_axis_env {
    ($context:expr $(,)?) => {{ $crate::_src::core::get_axis_env($context) }};
}

#[macro_export]
macro_rules! nonempty_axis_env {
    ($context:expr $(,)?) => {{ $crate::_src::core::nonempty_axis_env($context) }};
}

#[macro_export]
macro_rules! unsafe_get_axis_names {
    ($context:expr $(,)?) => {{ $crate::_src::core::unsafe_get_axis_names($context) }};
}

#[macro_export]
macro_rules! axis_frame {
    ($context:expr, $axis_name:expr $(,)?) => {{ $crate::_src::core::axis_frame($context, $axis_name) }};
}

#[macro_export]
macro_rules! trace_state_clean {
    ($context:expr $(,)?) => {{ $crate::_src::core::trace_state_clean($context) }};
}

#[macro_export]
macro_rules! reset_trace_state {
    ($context:expr $(,)?) => {{ $crate::_src::core::reset_trace_state($context) }};
}

#[macro_export]
macro_rules! get_opaque_trace_state {
    ($context:expr $(,)?) => {{ $crate::_src::core::get_opaque_trace_state($context, None) }};
    ($context:expr, $convention:expr $(,)?) => {{ $crate::_src::core::get_opaque_trace_state($context, $convention) }};
}

#[macro_export]
macro_rules! opaque_trace_state {
    ($provider:expr, $trace_ref:expr $(,)?) => {{ $crate::_src::core::opaque_trace_state($provider, $trace_ref) }};
}

#[macro_export]
macro_rules! unsafe_get_current_trace {
    ($context:expr $(,)?) => {{ $crate::_src::core::unsafe_get_current_trace($context) }};
}

#[macro_export]
macro_rules! unsafe_get_trace_stack {
    ($context:expr, $trace:expr $(,)?) => {{ $crate::_src::core::unsafe_get_trace_stack($context, $trace) }};
}

#[macro_export]
macro_rules! unsafe_am_i_under_a_jit {
    ($context:expr $(,)?) => {{ $crate::_src::core::unsafe_am_i_under_a_jit($context) }};
}

#[macro_export]
macro_rules! unsafe_am_i_under_a_vmap {
    ($context:expr $(,)?) => {{ $crate::_src::core::unsafe_am_i_under_a_vmap($context) }};
}

#[macro_export]
macro_rules! find_top_trace {
    ($context:expr, $ignored:expr $(,)?) => {{ $crate::_src::core::find_top_trace($context, $ignored) }};
}

#[macro_export]
macro_rules! trace_stage_value {
    ($trace:expr, $value:expr $(,)?) => {{ $crate::_src::core::trace_stage_value($trace, $value) }};
}

#[macro_export]
macro_rules! eval_trace {
    ($provider:expr $(,)?) => {{ $crate::_src::core::eval_trace($provider) }};
}

#[macro_export]
macro_rules! eval_stage_primitive {
    () => {{ $crate::_src::core::eval_stage_primitive() }};
}

#[macro_export]
macro_rules! trace_process_primitive {
    ($trace:expr, $primitive:expr, $tracers:expr, $params:expr $(,)?) => {{ $crate::_src::core::trace_process_primitive($trace, $primitive, $tracers, $params) }};
}

#[macro_export]
macro_rules! trace_process_custom_jvp_call {
    ($trace:expr, $primitive:expr, $fun:expr, $jvp:expr, $tracers:expr, $symbolic_zeros:expr $(,)?) => {{
        $crate::_src::core::trace_process_custom_jvp_call(
            $trace,
            $primitive,
            $fun,
            $jvp,
            $tracers,
            $symbolic_zeros,
        )
    }};
}

#[macro_export]
macro_rules! trace_process_custom_vjp_call {
    ($trace:expr, $primitive:expr, $fun:expr, $fwd:expr, $bwd:expr, $tracers:expr, $out_trees:expr, $symbolic_zeros:expr $(,)?) => {{
        $crate::_src::core::trace_process_custom_vjp_call(
            $trace,
            $primitive,
            $fun,
            $fwd,
            $bwd,
            $tracers,
            $out_trees,
            $symbolic_zeros,
        )
    }};
}

#[macro_export]
macro_rules! jaxprs_in_params {
    ($params:expr $(,)?) => {{ $crate::_src::core::jaxprs_in_params($params) }};
}

#[macro_export]
macro_rules! subjaxprs {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::core::subjaxprs($jaxpr) }};
}

#[macro_export]
macro_rules! _effect_free_abstract_eval {
    ($rule:expr $(,)?) => {{ $crate::_src::core::_effect_free_abstract_eval($rule) }};
}

#[macro_export]
macro_rules! _generic_effectful_abstract_eval {
    ($rule:expr, $primitive:expr $(,)?) => {{ $crate::_src::core::_generic_effectful_abstract_eval($rule, $primitive) }};
}

#[macro_export]
macro_rules! eval_jaxpr {
    ($jaxpr:expr, $consts:expr, $args:expr, $propagate_source_info:expr, $provider:expr $(,)?) => {{ $crate::_src::core::eval_jaxpr($jaxpr, $consts, $args, $propagate_source_info, $provider) }};
}

#[macro_export]
macro_rules! jaxpr_as_fun {
    ($closed_jaxpr:expr, $args:expr, $provider:expr $(,)?) => {{ $crate::_src::core::jaxpr_as_fun($closed_jaxpr, $args, $provider) }};
}

#[macro_export]
macro_rules! pp_jaxpr {
    ($jaxpr:expr, $context:expr, $settings:expr $(,)?) => {{ $crate::_src::core::pp_jaxpr($jaxpr, $context, $settings) }};
}

#[macro_export]
macro_rules! pp_eqn {
    ($eqn:expr, $context:expr, $settings:expr $(,)?) => {{ $crate::_src::core::pp_eqn($eqn, $context, $settings) }};
}

#[macro_export]
macro_rules! pp_toplevel_jaxpr {
    ($jaxpr:expr, $settings:expr $(,)?) => {{ $crate::_src::core::pp_toplevel_jaxpr($jaxpr, $settings) }};
}

#[macro_export]
macro_rules! pp_vars {
    ($vs:expr, $context:expr, $separator:expr, $print_shapes:expr, $is_binder:expr $(,)?) => {{ $crate::_src::core::pp_vars($vs, $context, $separator, $print_shapes, $is_binder) }};
}

#[macro_export]
macro_rules! pp_var {
    ($v:expr, $context:expr, $print_literal_dtype:expr, $is_binder:expr $(,)?) => {{ $crate::_src::core::pp_var($v, $context, $print_literal_dtype, $is_binder) }};
}

#[macro_export]
macro_rules! canonicalize_slice {
    ($slice:expr, $axis_size:expr $(,)?) => {{ $crate::_src::core::canonicalize_slice($slice, $axis_size) }};
}

#[macro_export]
macro_rules! min_dim {
    ($d1:expr, $d2:expr $(,)?) => {{ $crate::_src::core::min_dim($d1, $d2) }};
}

#[macro_export]
macro_rules! max_dim {
    ($d1:expr, $d2:expr $(,)?) => {{ $crate::_src::core::max_dim($d1, $d2) }};
}

#[macro_export]
macro_rules! check_jaxpr {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::core::check_jaxpr($jaxpr) }};
}

#[macro_export]
macro_rules! check_eqn {
    ($prim:expr, $in_avals:expr, $params:expr $(,)?) => {{ $crate::_src::core::check_eqn($prim, $in_avals, $params) }};
}

#[macro_export]
macro_rules! typematch {
    ($t1:expr, $t2:expr $(,)?) => {{ $crate::_src::core::typematch($t1, $t2, false) }};
    ($t1:expr, $t2:expr, $no_dtype_check:expr $(,)?) => {{ $crate::_src::core::typematch($t1, $t2, $no_dtype_check) }};
}

#[macro_export]
macro_rules! typecompat {
    ($aval_ref:expr, $aval:expr $(,)?) => {{ $crate::_src::core::typecompat($aval_ref, $aval) }};
}

pub use crate::{
    _effect_free_abstract_eval, _generic_effectful_abstract_eval, add_explicit_mesh_axis_names,
    add_spmd_axis_names, axis_frame, canonicalize_dim, canonicalize_shape, canonicalize_slice,
    check_eqn, check_jaxpr, clean_up_dead_vars, concrete_or_error, eval_jaxpr,
    eval_stage_primitive, eval_trace, extend_axis_env_nd, find_top_trace, gensym, get_axis_env,
    get_opaque_trace_state, is_concrete, is_constant_dim, is_dim, is_symbolic_dim, jaxpr_as_fun,
    jaxprs_in_params, last_used, max_dim, mem_kind_to_space, mem_space_to_kind, min_dim,
    nonempty_axis_env, opaque_trace_state, pp_eqn, pp_jaxpr, pp_toplevel_jaxpr, pp_var, pp_vars,
    primitive, primitive_abstract_eval, primitive_bind, primitive_call_impl,
    primitive_def_abstract_eval, primitive_def_effectful_abstract_eval,
    primitive_def_effectful_abstract_eval2, primitive_def_impl, primitive_get_abstract_eval,
    primitive_get_bind_params, primitive_get_impl, primitive_is_high, primitive_ref,
    primitive_to_lojax, remove_explicit_mesh_axis_names, reset_trace_state, set_current_trace,
    subjaxprs, take_current_trace, to_concrete_value, trace_new, trace_process_custom_jvp_call,
    trace_process_custom_vjp_call, trace_process_primitive, trace_stage_value, trace_state_clean,
    trace_tag, trace_weak, tracing_context, typecompat, typematch, unsafe_am_i_under_a_jit,
    unsafe_am_i_under_a_vmap, unsafe_get_axis_names, unsafe_get_current_trace,
    unsafe_get_trace_stack,
};
