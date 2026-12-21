//! Public `jax.tree` API.

use crate::_src::core::CoreIrError;

pub use crate::_src::tree::{
    all, broadcast, flatten, flatten_with_path, leaves, leaves_with_path, map, map_with_path,
    reduce, reduce_associative, structure, transpose, unflatten,
};

pub const TREE_PUBLIC_EXPORTS: &[&str] = &[
    "all",
    "broadcast",
    "flatten_with_path",
    "flatten",
    "leaves_with_path",
    "leaves",
    "map_with_path",
    "map",
    "reduce",
    "reduce_associative",
    "static",
    "structure",
    "transpose",
    "unflatten",
];

pub fn has_tree_export(name: &str) -> bool {
    TREE_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
