//! Public `jax._src.tree` aliases delegating to `jax._src.tree_util`.

use super::core::SourceError;
use super::tree_util::{self, IsLeafWithPathFn, KeyEntry, KeyPath, Leaf, RustTreeDef, RustTreeValue};

pub fn all<P>(
    tree: &RustTreeValue,
    truthy: P,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<bool, SourceError>
where
    P: FnMut(&RustTreeValue) -> Result<bool, SourceError>,
{
    tree_util::tree_all(tree, truthy, is_leaf)
}

pub fn flatten(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<(Vec<Leaf>, RustTreeDef), SourceError> {
    tree_util::tree_flatten(tree, is_leaf)
}

pub fn leaves(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<Leaf>, SourceError> {
    tree_util::tree_leaves(tree, is_leaf)
}

pub fn map<F>(
    f: F,
    tree: &RustTreeValue,
    rest: &[&RustTreeValue],
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeValue, SourceError>
where
    F: FnMut(&[RustTreeValue]) -> Result<RustTreeValue, SourceError>,
{
    tree_util::tree_map(f, tree, rest, is_leaf)
}

pub fn reduce<T, F>(
    function: F,
    tree: &RustTreeValue,
    initializer: Option<T>,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, RustTreeValue) -> Result<T, SourceError>,
    T: Clone,
{
    tree_util::tree_reduce(function, tree, initializer, is_leaf)
}

pub fn reduce_associative<T, F, L>(
    operation: F,
    leaf_map: L,
    tree: &RustTreeValue,
    identity: Option<T>,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, T) -> Result<T, SourceError>,
    L: FnMut(RustTreeValue) -> Result<T, SourceError>,
{
    tree_util::tree_reduce_associative(operation, leaf_map, tree, identity, is_leaf)
}

pub fn structure(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeDef, SourceError> {
    tree_util::tree_structure(tree, is_leaf)
}

pub fn transpose(
    outer_treedef: &RustTreeDef,
    inner_treedef: Option<&RustTreeDef>,
    rusttree_to_transpose: &RustTreeValue,
) -> Result<RustTreeValue, SourceError> {
    tree_util::tree_transpose(outer_treedef, inner_treedef, rusttree_to_transpose)
}

pub fn unflatten(treedef: &RustTreeDef, leaves: Vec<Leaf>) -> Result<RustTreeValue, SourceError> {
    tree_util::tree_unflatten(treedef, leaves)
}

pub fn flatten_with_path(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<(Vec<(KeyPath, Leaf)>, RustTreeDef), SourceError> {
    tree_util::tree_flatten_with_path(tree, is_leaf)
}

pub fn leaves_with_path(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<Vec<(KeyPath, Leaf)>, SourceError> {
    tree_util::tree_leaves_with_path(tree, is_leaf)
}

pub fn map_with_path<F>(
    f: F,
    tree: &RustTreeValue,
    rest: &[&RustTreeValue],
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<RustTreeValue, SourceError>
where
    F: FnMut(&[KeyEntry], &[RustTreeValue]) -> Result<RustTreeValue, SourceError>,
{
    tree_util::tree_map_with_path(f, tree, rest, is_leaf)
}

pub fn broadcast(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeValue, SourceError> {
    tree_util::tree_broadcast(prefix_tree, full_tree, is_leaf)
}
