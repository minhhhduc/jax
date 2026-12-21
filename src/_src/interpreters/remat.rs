//! Rematerialization / checkpointing interpreter facade
//! (upstream `jax/_src/interpreters/remat.py`).
//!
//! Re-exports the implemented remat primitive, rules, and saveability policies
//! from [`crate::_src::ad_checkpoint`] so the `interpreters` module hierarchy
//! matches upstream JAX 0.12.1.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, Jaxpr, SourceError, SourceErrorClass};

pub use crate::_src::ad_checkpoint::{
    PolicyCall, RematPolicy, RematPolicyValue, checkpoint_name, checkpoint_name_fwd,
    checkpoint_dots, checkpoint_dots_with_no_batch_dims, dots_saveable,
    dots_with_no_batch_dims_saveable, everything_saveable, install_name_rules,
    install_remat_rules, install_remat_vmap_rule, is_name_primitive, name_p, nothing_saveable,
    offload_dot_with_no_batch_dims, param_remat_policy, remat_bind, remat_dce, remat_p,
    remat_partial_eval_custom_params_updater, save_and_offload_only_these_names,
    save_any_names_but_these, save_anything_except_these_names, save_from_both_policies,
    save_only_these_names, try_save_from_both_policies,
};
pub use crate::_src::interpreters::partial_eval::{ensure_enum, RematCases, RematPolicyResult};

/// Rust representation of source `allow_fwds: bool | Sequence[bool]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RematForwarding {
    All(bool),
    PerOutput(Vec<bool>),
}

impl From<bool> for RematForwarding {
    fn from(value: bool) -> Self {
        Self::All(value)
    }
}

impl From<Vec<bool>> for RematForwarding {
    fn from(value: Vec<bool>) -> Self {
        Self::PerOutput(value)
    }
}

/// Normalize the source `remat_jaxpr` forwarding option before tracing.
pub fn normalize_allow_fwds(
    output_count: usize,
    allow_fwds: impl Into<RematForwarding>,
) -> Result<Vec<bool>, CoreIrError> {
    match allow_fwds.into() {
        RematForwarding::All(value) => Ok(vec![value; output_count]),
        RematForwarding::PerOutput(values) if values.len() == output_count => Ok(values),
        RematForwarding::PerOutput(values) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            format!(
                "allow_fwds length {} does not match {} outputs",
                values.len(), output_count
            ),
        ))),
    }
}

/// The source handler table is empty until a dtype-specific provider installs
/// one, so the default `reduce_precision` path is an identity operation.
pub fn reduce_precision(value: CoreIrValue) -> CoreIrValue {
    value
}

/// Validate the output-side contract used by `remat_jaxpr`.
pub fn normalize_allow_fwds_for_jaxpr(
    jaxpr: &Jaxpr,
    allow_fwds: impl Into<RematForwarding>,
) -> Result<Vec<bool>, CoreIrError> {
    let output_count = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .len();
    normalize_allow_fwds(output_count, allow_fwds)
}
