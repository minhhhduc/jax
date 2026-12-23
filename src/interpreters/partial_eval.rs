//! Public `jax.interpreters.partial_eval` facade.

pub use crate::_src::interpreters::partial_eval::*;
pub use crate::_src::interpreters::partial_eval::{
    dce_jaxpr_closed_call_rule as dce_jaxpr_call_rule,
    prune_jaxpr_outputs as prune_closed_jaxpr_outputs,
};

/// Source `Val = Any` is represented by a Rust-owned JAX value handle.
pub type Val = crate::_src::core::CoreIrValue;

/// Names explicitly exported by `jax/interpreters/partial_eval.py`.
pub const PARTIAL_EVAL_PUBLIC_EXPORTS: &[&str] = &[
    "DynamicJaxprTracer",
    "JaxprTracer",
    "PartialVal",
    "Val",
    "abstract_eval_fun",
    "close_jaxpr",
    "convert_constvars_jaxpr",
    "custom_partial_eval_rules",
    "dce_jaxpr",
    "dce_jaxpr_call_rule",
    "dce_jaxpr_closed_call_rule",
    "dce_jaxpr_consts",
    "dce_rules",
    "lower_jaxpr",
    "lower_jaxpr2",
    "move_binders_to_back",
    "new_eqn_recipe",
    "partial_eval_jaxpr_custom_rules",
    "partial_eval_jaxpr_nounits",
    "prune_closed_jaxpr_outputs",
    "trace_to_jaxpr_dynamic",
    "trace_to_jaxpr_nounits",
    "_jaxpr_forwarding",
];

pub fn has_partial_eval_export(name: &str) -> bool {
    PARTIAL_EVAL_PUBLIC_EXPORTS.contains(&name)
}
