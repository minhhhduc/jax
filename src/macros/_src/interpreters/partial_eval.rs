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

#[macro_export]
macro_rules! partial_eval_ensure_enum {
    ($case:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::ensure_enum($case) }};
}

#[macro_export]
macro_rules! partial_eval_jaxpr_forwarding {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::jaxpr_forwarding($jaxpr) }};
}

#[macro_export]
macro_rules! partial_eval_prune_jaxpr_outputs {
    ($jaxpr:expr, $used_outputs:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::prune_jaxpr_outputs(
            $jaxpr,
            $used_outputs,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_dedup_jaxpr_outputs {
    ($jaxpr:expr, $num_kept_prefix:expr, $fwdable_prefix:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::dedup_jaxpr_outputs(
            $jaxpr,
            $num_kept_prefix,
            $fwdable_prefix,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_close_jaxpr {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::interpreters::partial_eval::close_jaxpr($jaxpr) }};
}

#[macro_export]
macro_rules! partial_eval_move_binders_to_front {
    ($closed_jaxpr:expr, $to_move:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::move_binders_to_front(
            $closed_jaxpr,
            $to_move,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_move_binders_to_back {
    ($closed_jaxpr:expr, $to_move:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::move_binders_to_back(
            $closed_jaxpr,
            $to_move,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_partial_eval_jaxpr_nounits {
    ($jaxpr:expr, $unknowns:expr, $instantiate:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::partial_eval_jaxpr_nounits(
            $jaxpr,
            $unknowns,
            $instantiate,
            $provider,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_partial_eval_jaxpr_nounits_fwd {
    ($jaxpr:expr, $unknowns:expr, $instantiate:expr, $fwd:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::partial_eval_jaxpr_nounits_fwd(
            $jaxpr,
            $unknowns,
            $instantiate,
            $fwd,
            $provider,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_inline_jaxpr_into_trace {
    ($trace:expr, $src:expr, $jaxpr:expr, $consts:expr, $arg_tracers:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::inline_jaxpr_into_trace(
            $trace,
            $src,
            $jaxpr,
            $consts,
            $arg_tracers,
            $provider,
            $runtime,
        )
    }};
}

#[macro_export]
macro_rules! partial_eval_trace_to_jaxpr_dynamic {
    ($fun:expr, $in_avals:expr, $keep_inputs:expr, $lower:expr, $auto_dce:expr, $provider:expr, $runtime:expr $(,)?) => {{
        $crate::_src::interpreters::partial_eval::trace_to_jaxpr_dynamic(
            $fun,
            $in_avals,
            $keep_inputs,
            $lower,
            $auto_dce,
            $provider,
            $runtime,
        )
    }};
}

pub use crate::{
    partial_eval_close_jaxpr as close_jaxpr,
    partial_eval_convert_constvars_jaxpr as convert_constvars_jaxpr,
    partial_eval_dce_jaxpr as dce_jaxpr, partial_eval_dce_jaxpr_consts as dce_jaxpr_consts,
    partial_eval_dedup_jaxpr_outputs as dedup_jaxpr_outputs,
    partial_eval_ensure_enum as ensure_enum, partial_eval_has_effects as has_effects,
    partial_eval_inline_jaxpr_into_trace as inline_jaxpr_into_trace,
    partial_eval_jaxpr_forwarding as jaxpr_forwarding,
    partial_eval_make_jaxpr_effects as make_jaxpr_effects,
    partial_eval_move_binders_to_back as move_binders_to_back,
    partial_eval_move_binders_to_front as move_binders_to_front,
    partial_eval_move_envvars as move_envvars, partial_eval_new_eqn_recipe as new_eqn_recipe,
    partial_eval_partial_eval_jaxpr_nounits as partial_eval_jaxpr_nounits,
    partial_eval_partial_eval_jaxpr_nounits_fwd as partial_eval_jaxpr_nounits_fwd,
    partial_eval_partition_pvals as partition_pvals,
    partial_eval_prune_jaxpr_outputs as prune_jaxpr_outputs,
    partial_eval_separate_consts as separate_consts,
    partial_eval_trace_to_jaxpr_dynamic as trace_to_jaxpr_dynamic,
    partial_eval_trace_to_jaxpr_nounits as trace_to_jaxpr_nounits,
    partial_eval_tracers_to_jaxpr as tracers_to_jaxpr,
};
