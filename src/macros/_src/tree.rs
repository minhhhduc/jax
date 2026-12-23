//! Function-like macro facades for `jax._src.tree`.

#[macro_export]
macro_rules! tree_all {
    ($tree:expr, $truthy:expr $(,)?) => {{ $crate::_src::tree::all($tree, $truthy, None) }};
}

#[macro_export]
macro_rules! tree_flatten {
    ($tree:expr $(,)?) => {{ $crate::_src::tree::flatten($tree, None) }};
}

#[macro_export]
macro_rules! tree_leaves {
    ($tree:expr $(,)?) => {{ $crate::_src::tree::leaves($tree, None) }};
}

#[macro_export]
macro_rules! tree_map {
    ($f:expr, $tree:expr $(,)?) => {{ $crate::_src::tree::map($f, $tree, &[], None) }};
    ($f:expr, $tree:expr, $rest:expr $(,)?) => {{ $crate::_src::tree::map($f, $tree, $rest, None) }};
}

#[macro_export]
macro_rules! tree_structure {
    ($tree:expr $(,)?) => {{ $crate::_src::tree::structure($tree, None) }};
}

#[macro_export]
macro_rules! tree_unflatten {
    ($treedef:expr, $leaves:expr $(,)?) => {{ $crate::_src::tree::unflatten($treedef, $leaves) }};
}

#[macro_export]
macro_rules! tree_broadcast {
    ($prefix:expr, $full:expr $(,)?) => {{ $crate::_src::tree::broadcast($prefix, $full, None) }};
}

pub use crate::{
    tree_all as all, tree_broadcast as broadcast, tree_flatten as flatten, tree_leaves as leaves,
    tree_map as map, tree_structure as structure, tree_unflatten as unflatten,
};
