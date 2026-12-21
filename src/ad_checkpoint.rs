//! Public `jax.ad_checkpoint` namespace re-exporting `jax._src.ad_checkpoint`.

pub use crate::_src::ad_checkpoint::*;

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.ad_checkpoint` facade.
pub const AD_CHECKPOINT_PUBLIC_EXPORTS: &[&str] = &[
    "checkpoint_policies",
    "checkpoint_name",
    "checkpoint_name_fwd",
    "name_p",
    "print_saved_residuals",
    "Recompute",
    "Saveable",
    "Offloadable",
];

pub fn has_ad_checkpoint_export(name: &str) -> bool {
    AD_CHECKPOINT_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
