//! Contract facade for the active `docs/101` directory.

pub use crate::_src::dtypes::{
    ALL_DTYPE_CATALOG, DType, DTypeInput, DtypeConfig, ExplicitX64Mode, NumpyDtypePromotion,
    default_complex_dtype, default_float_dtype, default_int_dtype, default_uint_dtype,
    promote_types,
};
pub use crate::_src::random::{
    Key, PRNGKey, default_prng_impl, key, key_dtype, key_impl, resolve_prng_impl,
};
pub use crate::_src::random::stateful_rng::StatefulRng;
pub use crate::random::{fold_in, key_shape, keys_shape, split};
pub use crate::_src::state::{
    AbstractRef, AccumEffect, ReadEffect, RefEffect, StateEffect, TransformedRef, WriteEffect,
};
pub use crate::_src::tree_util::{
    RustTreeDef, RustTreeDict, RustTreeList, RustTreeNone, RustTreeTuple, RustTreeValue,
    default_registry, keystr, rusttree_none, tree_flatten, tree_leaves, tree_map, tree_structure,
    tree_unflatten,
};
pub use crate::r#ref::{Ref, addupdate, free_ref, freeze, get, new_ref, set, swap};
pub use crate::tree::{flatten, leaves, map, structure, unflatten};
pub use crate::typing::{ArrayLike, DTypeLike};
pub use crate::core::{MemorySpace, ShapeDtypeStruct};
pub use crate::Array;
pub use crate::_src::array::validate_per_device_array_contract;
pub use crate::_src::ndarray_host::NdArrayValue;

pub const DOCS_101: &[&str] = &[
    "arrays.md",
    "default_dtypes.md",
    "pytrees.md",
    "random.md",
    "state.md",
];

pub const DOCS_101_EXPORTS: &[&str] = &[
    "Array",
    "jax.numpy",
    "jax.tree",
    "jax.tree_util",
    "jax.random.key",
    "jax.random.split",
    "jax.random.fold_in",
    "jax.new_ref",
    "jax.freeze",
    "jax.ds",
    "DType",
    "jax_enable_x64",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Docs101Contract {
    pub arrays: bool,
    pub default_dtypes: bool,
    pub rusttrees: bool,
    pub random: bool,
    pub state: bool,
}

pub const fn docs_101_contract() -> Docs101Contract {
    Docs101Contract {
        arrays: true,
        default_dtypes: true,
        rusttrees: true,
        random: true,
        state: true,
    }
}

pub fn docs_101_exported(name: &str) -> bool {
    DOCS_101_EXPORTS.contains(&name)
}

pub fn random_key(seed: u64) -> Result<Key, crate::_src::core::CoreIrError> {
    key(seed, None, None)
}

pub fn default_dtype_config() -> DtypeConfig {
    DtypeConfig::default()
}
