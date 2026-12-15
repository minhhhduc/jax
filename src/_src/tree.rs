//! Public `jax._src.tree` aliases delegating to `jax._src.tree_util`.

use super::core::SourceError;
use super::tree_util::{self, IsLeafWithPathFn, KeyEntry, KeyPath, Leaf, PyTreeDef, PyTreeValue};

pub fn all<P>(
    tree: &PyTreeValue,
    truthy: P,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<bool, SourceError>
where
    P: FnMut(&PyTreeValue) -> Result<bool, SourceError>,
{
    tree_util::tree_all(tree, truthy, is_leaf)
}

pub fn flatten(
    tree: &PyTreeValue,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<(Vec<Leaf>, PyTreeDef), SourceError> {
    tree_util::tree_flatten(tree, is_leaf)
}

pub fn leaves(
    tree: &PyTreeValue,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<Vec<Leaf>, SourceError> {
    tree_util::tree_leaves(tree, is_leaf)
}

pub fn map<F>(
    f: F,
    tree: &PyTreeValue,
    rest: &[&PyTreeValue],
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<PyTreeValue, SourceError>
where
    F: FnMut(&[PyTreeValue]) -> Result<PyTreeValue, SourceError>,
{
    tree_util::tree_map(f, tree, rest, is_leaf)
}

pub fn reduce<T, F>(
    function: F,
    tree: &PyTreeValue,
    initializer: Option<T>,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, PyTreeValue) -> Result<T, SourceError>,
    T: Clone,
{
    tree_util::tree_reduce(function, tree, initializer, is_leaf)
}

pub fn reduce_associative<T, F, L>(
    operation: F,
    leaf_map: L,
    tree: &PyTreeValue,
    identity: Option<T>,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, T) -> Result<T, SourceError>,
    L: FnMut(PyTreeValue) -> Result<T, SourceError>,
{
    tree_util::tree_reduce_associative(operation, leaf_map, tree, identity, is_leaf)
}

pub fn structure(
    tree: &PyTreeValue,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<PyTreeDef, SourceError> {
    tree_util::tree_structure(tree, is_leaf)
}

pub fn transpose(
    outer_treedef: &PyTreeDef,
    inner_treedef: Option<&PyTreeDef>,
    pytree_to_transpose: &PyTreeValue,
) -> Result<PyTreeValue, SourceError> {
    tree_util::tree_transpose(outer_treedef, inner_treedef, pytree_to_transpose)
}

pub fn unflatten(treedef: &PyTreeDef, leaves: Vec<Leaf>) -> Result<PyTreeValue, SourceError> {
    tree_util::tree_unflatten(treedef, leaves)
}

pub fn flatten_with_path(
    tree: &PyTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<(Vec<(KeyPath, Leaf)>, PyTreeDef), SourceError> {
    tree_util::tree_flatten_with_path(tree, is_leaf)
}

pub fn leaves_with_path(
    tree: &PyTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<Vec<(KeyPath, Leaf)>, SourceError> {
    tree_util::tree_leaves_with_path(tree, is_leaf)
}

pub fn map_with_path<F>(
    f: F,
    tree: &PyTreeValue,
    rest: &[&PyTreeValue],
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<PyTreeValue, SourceError>
where
    F: FnMut(&[KeyEntry], &[PyTreeValue]) -> Result<PyTreeValue, SourceError>,
{
    tree_util::tree_map_with_path(f, tree, rest, is_leaf)
}

pub fn broadcast(
    prefix_tree: &PyTreeValue,
    full_tree: &PyTreeValue,
    is_leaf: Option<&dyn Fn(&PyTreeValue) -> bool>,
) -> Result<PyTreeValue, SourceError> {
    tree_util::tree_broadcast(prefix_tree, full_tree, is_leaf)
}
