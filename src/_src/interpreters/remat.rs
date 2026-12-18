//! Rematerialization / checkpointing interpreter facade
//! (upstream `jax/_src/interpreters/remat.py`).
//!
//! Re-exports the implemented remat primitive, rules, and saveability policies
//! from [`crate::_src::ad_checkpoint`] so the `interpreters` module hierarchy
//! matches upstream JAX 0.12.1.

pub use crate::_src::ad_checkpoint::{
    PolicyCall, RematPolicy, RematPolicyValue, checkpoint_name, checkpoint_name_fwd,
    dots_saveable, dots_with_no_batch_dims_saveable, everything_saveable, install_name_rules,
    install_remat_rules, install_remat_vmap_rule, is_name_primitive, name_p, nothing_saveable,
    offload_dot_with_no_batch_dims, param_remat_policy, remat_bind, remat_dce, remat_p,
    remat_partial_eval_custom_params_updater, save_and_offload_only_these_names,
    save_any_names_but_these, save_anything_except_these_names, save_from_both_policies,
    save_only_these_names, try_save_from_both_policies,
};
