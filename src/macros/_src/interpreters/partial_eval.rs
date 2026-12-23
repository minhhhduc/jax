//! Function-like macro facades for `jax._src.interpreters.partial_eval`.

#[macro_export]
macro_rules! partial_eval_partition_pvals {
    ($pvals:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::partition_pvals($pvals) }};
}

#[macro_export]
macro_rules! partial_eval_new_eqn_recipe {
    ($trace:expr, $in_tracers:expr, $out_tracers:expr, $primitive:expr, $params:expr, $effects:expr, $source_info:expr, $ctx:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::new_eqn_recipe(
            $trace,
            $in_tracers,
            $out_tracers,
            $primitive,
            $params,
            $effects,
            $source_info,
            $ctx,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_make_jaxpr_effects {
    ($constvars:expr, $invars:expr, $outvars:expr, $eqns:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::make_jaxpr_effects(
            $constvars, $invars, $outvars, $eqns,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_tracers_to_jaxpr {
    ($in_tracers:expr, $out_tracers:expr, $effect_handles:expr, $debug_info:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::tracers_to_jaxpr(
            $in_tracers,
            $out_tracers,
            $effect_handles,
            $debug_info,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval__move_to_front {
    ($items:expr, $to_move:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::_move_to_front($items, $to_move) }};
}

#[macro_export]
macro_rules! partial_eval__move_binders_to_front {
    ($runtime:expr, $jaxpr:expr, $to_move:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::_move_binders_to_front($runtime, $jaxpr, $to_move) }};
}
#[macro_export]
macro_rules! partial_eval__jaxpr_forwarding {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::_jaxpr_forwarding($jaxpr) }};
}

#[macro_export]
macro_rules! partial_eval_jaxpr_forwarding {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::_jaxpr_forwarding($jaxpr) }};
}

#[macro_export]
macro_rules! partial_eval_register_forwarding_rule {
    ($primitive:expr, $rule:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::register_forwarding_rule($primitive, $rule) }};
}
#[macro_export]
macro_rules! partial_eval_move_binders_to_front {
    ($runtime:expr, $jaxpr:expr, $to_move:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::move_binders_to_front($runtime, $jaxpr, $to_move) }};
}

#[macro_export]
macro_rules! partial_eval_move_binders_to_back {
    ($runtime:expr, $jaxpr:expr, $to_move:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::move_binders_to_back($runtime, $jaxpr, $to_move) }};
}
#[macro_export]
macro_rules! partial_eval_move_envvars {
    ($runtime:expr, $jaxpr:expr, $which:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::move_envvars($runtime, $jaxpr, $which) }};
}

#[macro_export]
macro_rules! partial_eval_separate_consts {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::separate_consts($jaxpr) }};
}

#[macro_export]
macro_rules! partial_eval_convert_constvars_jaxpr {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::convert_constvars_jaxpr($jaxpr) }};
}

#[macro_export]
macro_rules! partial_eval_trace_to_jaxpr_nounits {
    ($f:expr, $pvals:expr, $instantiate:expr, $debug_info:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::trace_to_jaxpr_nounits(
            $f,
            $pvals,
            $instantiate,
            $debug_info,
            $provider,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_has_effects {
    ($eqn:expr, $live_ins:expr, $provider:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::has_effects($eqn, $live_ins, $provider) }};
}

#[macro_export]
macro_rules! partial_eval_dce_jaxpr {
    ($jaxpr:expr, $used_outputs:expr, $instantiate:expr, $live_inputs:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::dce_jaxpr(
            $jaxpr,
            $used_outputs,
            $instantiate,
            $live_inputs,
            $provider,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_dce_jaxpr_consts {
    ($jaxpr:expr, $used_outputs:expr, $instantiate:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::dce_jaxpr_consts(
            $jaxpr,
            $used_outputs,
            $instantiate,
            $provider,
            $runtime,
        )
    }};
}

pub use crate::{
    partial_eval__jaxpr_forwarding as _jaxpr_forwarding,
    partial_eval__move_binders_to_front as _move_binders_to_front,
    partial_eval__move_to_front as _move_to_front,
    partial_eval_convert_constvars_jaxpr as convert_constvars_jaxpr,
    partial_eval_dce_jaxpr as dce_jaxpr, partial_eval_dce_jaxpr_consts as dce_jaxpr_consts,
    partial_eval_has_effects as has_effects, partial_eval_jaxpr_forwarding as jaxpr_forwarding,
    partial_eval_make_jaxpr_effects as make_jaxpr_effects,
    partial_eval_move_binders_to_back as move_binders_to_back,
    partial_eval_move_binders_to_front as move_binders_to_front,
    partial_eval_move_envvars as move_envvars, partial_eval_new_eqn_recipe as new_eqn_recipe,
    partial_eval_partition_pvals as partition_pvals,
    partial_eval_register_forwarding_rule as register_forwarding_rule,
    partial_eval_separate_consts as separate_consts,
    partial_eval_trace_to_jaxpr_nounits as trace_to_jaxpr_nounits,
    partial_eval_tracers_to_jaxpr as tracers_to_jaxpr,
};
