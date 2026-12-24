//! Function-like macro facades for `jax._src.tree_util`.

#[macro_export]
macro_rules! tree_util_tree_flatten {
    ($tree:expr $(,)?) => {{ $crate::_src::tree_util::tree_flatten($tree, None) }};
    ($tree:expr, $is_leaf:expr $(,)?) => {{ $crate::_src::tree_util::tree_flatten($tree, $is_leaf) }};
}

#[macro_export]
macro_rules! tree_util_tree_unflatten {
    ($treedef:expr, $leaves:expr $(,)?) => {{ $crate::_src::tree_util::tree_unflatten($treedef, $leaves) }};
}

#[macro_export]
macro_rules! tree_util_tree_leaves {
    ($tree:expr $(,)?) => {{ $crate::_src::tree_util::tree_leaves($tree, None) }};
    ($tree:expr, $is_leaf:expr $(,)?) => {{ $crate::_src::tree_util::tree_leaves($tree, $is_leaf) }};
}

#[macro_export]
macro_rules! tree_util_tree_structure {
    ($tree:expr $(,)?) => {{ $crate::_src::tree_util::tree_structure($tree, None) }};
    ($tree:expr, $is_leaf:expr $(,)?) => {{ $crate::_src::tree_util::tree_structure($tree, $is_leaf) }};
}

#[macro_export]
macro_rules! tree_util_treedef_tuple {
    ($treedefs:expr $(,)?) => {{ $crate::_src::tree_util::treedef_tuple($treedefs) }};
}

#[macro_export]
macro_rules! tree_util_treedef_children {
    ($treedef:expr $(,)?) => {{ $crate::_src::tree_util::treedef_children($treedef) }};
}

#[macro_export]
macro_rules! tree_util_treedef_is_leaf {
    ($treedef:expr $(,)?) => {{ $crate::_src::tree_util::treedef_is_leaf($treedef) }};
}

#[macro_export]
macro_rules! tree_util_tree_map {
    ($f:expr, $tree:expr $(,)?) => {{ $crate::_src::tree_util::tree_map($f, $tree, &[], None) }};
    ($f:expr, $tree:expr, $rest:expr $(,)?) => {{ $crate::_src::tree_util::tree_map($f, $tree, $rest, None) }};
    ($f:expr, $tree:expr, $rest:expr, $is_leaf:expr $(,)?) => {{ $crate::_src::tree_util::tree_map($f, $tree, $rest, $is_leaf) }};
}

#[macro_export]
macro_rules! tree_util_tree_transpose {
    ($outer:expr, $inner:expr, $tree:expr $(,)?) => {{ $crate::_src::tree_util::tree_transpose($outer, $inner, $tree) }};
}

#[macro_export]
macro_rules! tree_util_tree_broadcast {
    ($prefix:expr, $full:expr $(,)?) => {{ $crate::_src::tree_util::tree_broadcast($prefix, $full, None) }};
    ($prefix:expr, $full:expr, $is_leaf:expr $(,)?) => {{ $crate::_src::tree_util::tree_broadcast($prefix, $full, $is_leaf) }};
}

#[macro_export]
macro_rules! tree_util_keystr {
    ($keys:expr $(,)?) => {{ $crate::_src::tree_util::keystr($keys, false, "") }};
    ($keys:expr, $simple:expr, $sep:expr $(,)?) => {{ $crate::_src::tree_util::keystr($keys, $simple, $sep) }};
}

#[macro_export]
macro_rules! tree_util_equality_errors {
    ($tree1:expr, $tree2:expr $(,)?) => {{ $crate::_src::tree_util::equality_errors($tree1, $tree2, None) }};
    ($tree1:expr, $tree2:expr, $is_leaf:expr $(,)?) => {{ $crate::_src::tree_util::equality_errors($tree1, $tree2, $is_leaf) }};
}

#[macro_export]
macro_rules! tree_util_equality_errors_rusttreedef {
    ($tree1:expr, $tree2:expr $(,)?) => {{ $crate::_src::tree_util::equality_errors_rusttreedef($tree1, $tree2) }};
}

#[macro_export]
macro_rules! tree_util_register_dataclass {
    ($ty:ty, $class:expr $(,)?) => {{ $crate::_src::tree_util::register_dataclass::<$ty>($class) }};
    ($ty:ty, $class:expr, $data:expr, $meta:expr, $drop:expr $(,)?) => {{ $crate::_src::tree_util::register_dataclass_with_fields::<$ty>($class, $data, $meta, $drop) }};
    ($ty:ty, $class:expr, $registry:expr, $data:expr, $meta:expr, $drop:expr $(,)?) => {{
        $crate::_src::tree_util::register_dataclass_with_registry::<$ty>(
            $registry, $class, $data, $meta, $drop,
        )
    }};
}
#[macro_export]
macro_rules! tree_util_register_rusttree_node_class {
    ($ty:ty, $class:expr $(,)?) => {{ $crate::_src::tree_util::register_rusttree_node_class::<$ty>($class) }};
}

#[macro_export]
macro_rules! tree_util_register_rusttree_with_keys_class {
    ($ty:ty, $class:expr $(,)?) => {{ $crate::_src::tree_util::register_rusttree_with_keys_class::<$ty>($class) }};
}
pub use crate::{
    tree_util_equality_errors as equality_errors,
    tree_util_equality_errors_rusttreedef as equality_errors_rusttreedef,
    tree_util_keystr as keystr, tree_util_register_dataclass as register_dataclass,
    tree_util_register_rusttree_node_class as register_rusttree_node_class,
    tree_util_register_rusttree_with_keys_class as register_rusttree_with_keys_class,
    tree_util_tree_broadcast as tree_broadcast, tree_util_tree_flatten as tree_flatten,
    tree_util_tree_leaves as tree_leaves, tree_util_tree_map as tree_map,
    tree_util_tree_structure as tree_structure, tree_util_tree_transpose as tree_transpose,
    tree_util_tree_unflatten as tree_unflatten, tree_util_treedef_children as treedef_children,
    tree_util_treedef_is_leaf as treedef_is_leaf, tree_util_treedef_tuple as treedef_tuple,
};
