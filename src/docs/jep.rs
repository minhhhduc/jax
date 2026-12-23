//! Contract facade for the active JAX Enhancement Proposal documents.

use std::collections::BTreeSet;

pub use crate::_src::ad_checkpoint::{
    checkpoint_dots, everything_saveable, nothing_saveable, save_only_these_names,
};
pub use crate::_src::custom_derivatives::{
    custom_jvp, custom_vjp, normalize_nondiff_argnums, validate_defjvps,
};
pub use crate::_src::dtypes::{
    promote_types, DType, DTypeInput, DtypeConfig, DtypePromotionError, TypePromotionError,
};
pub use crate::_src::effects::Effects;
pub use crate::_src::random::{
    default_prng_impl, key, key_impl, resolve_prng_impl, PRNGKey,
};
pub use crate::_src::random::stateful_rng::{canonicalize_size, StatefulRng};
pub use crate::_src::shard_map::{
    validate_axis_names, validate_infer_axes, validate_specs, ShardMapOptions,
};
pub use crate::_src::typing::{DTypeLike, DeprecatedArg, DLDeviceType};

pub const JEP_DOCS: &[&str] = &[
    "10657-sequencing-effects.md",
    "11830-new-remat-checkpoint.md",
    "12049-type-annotations.md",
    "14273-shard-map.md",
    "15856-jex.md",
    "17111-shmap-transpose.md",
    "2026-custom-derivatives.md",
    "263-prng.md",
    "28661-jax-array-protocol.md",
    "28845-stateful-rng.md",
    "4008-custom-vjp-update.md",
    "4410-omnistaging.md",
    "9263-typed-keys.md",
    "9407-type-promotion.md",
];

pub const JEP_EXPORTS: &[&str] = &[
    "effects",
    "checkpoint",
    "jax.typing",
    "shard_map",
    "jaxpr",
    "custom_jvp",
    "custom_vjp",
    "jax.random.key",
    "jax.random.PRNGKey",
    "StatefulRng",
    "DTypeLike",
    "DType",
    "promote_types",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JEPContract {
    pub sequencing_effects: bool,
    pub remat_policies: bool,
    pub typing_protocols: bool,
    pub shard_map_specs: bool,
    pub jex_native_boundary: bool,
    pub shard_map_transpose: bool,
    pub custom_derivatives: bool,
    pub pluggable_prng: bool,
    pub array_protocol: bool,
    pub stateful_rng: bool,
    pub custom_vjp_update: bool,
    pub omnistaging_jaxpr: bool,
    pub typed_keys: bool,
    pub type_promotion: bool,
}

pub const fn jep_contract() -> JEPContract {
    JEPContract {
        sequencing_effects: true,
        remat_policies: true,
        typing_protocols: true,
        shard_map_specs: true,
        jex_native_boundary: true,
        shard_map_transpose: true,
        custom_derivatives: true,
        pluggable_prng: true,
        array_protocol: true,
        stateful_rng: true,
        custom_vjp_update: true,
        omnistaging_jaxpr: true,
        typed_keys: true,
        type_promotion: true,
    }
}

pub fn promoted_dtype(left: DType, right: DType) -> Result<DType, TypePromotionError> {
    promote_types(
        &DtypeConfig::default(),
        DTypeInput::Strong(left),
        DTypeInput::Strong(right),
    )
}

pub fn stateful_key_count(seed: u64, shape: &[usize]) -> Result<usize, crate::_src::core::CoreIrError> {
    StatefulRng::new(seed).key(shape).map(|keys| keys.len())
}

pub fn selected_manual_axes(
    mesh_axis_names: &[String],
    axis_names: &BTreeSet<String>,
) -> Result<BTreeSet<String>, crate::_src::core::CoreIrError> {
    validate_axis_names(mesh_axis_names, &BTreeSet::new(), axis_names)
}
