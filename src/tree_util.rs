//! Public `jax.tree_util` API.

use crate::_src::core::CoreIrError;

pub use crate::_src::tree_util::{
    DictKey, FlattenFn, FlattenWithKeysFn, FlattenedIndexKey, GetAttrKey, IsLeafWithPathFn,
    KeyEntry, KeyLeafPair, KeyPath, Leaf, PlainFlattenMethod, PyTree, PyTreeAux, PyTreeAuxValue,
    PyTreeDataclass, PyTreeDataclassAux, PyTreeDataclassField, PyTreeDataclassFieldValue,
    PyTreeDef, PyTreeDict, PyTreeKeyPaths, PyTreeList, PyTreeNodeClass, PyTreeNodeKind,
    PyTreeNodeSpec, PyTreeNone, PyTreeRegistry, PyTreeTuple, PyTreeValue, PyTreeWithKeysClass,
    RegistryConfig, RustTree, RustTreeAux, RustTreeAuxValue, RustTreeDataclass,
    RustTreeDataclassAux, RustTreeDataclassField, RustTreeDataclassFieldValue, RustTreeDef,
    RustTreeDict, RustTreeKeyPaths, RustTreeList, RustTreeNodeClass, RustTreeNodeKind,
    RustTreeNodeSpec, RustTreeNone, RustTreeRegistry, RustTreeTuple, RustTreeValue,
    RustTreeWithKeysClass, SequenceKey, UnflattenFn, all_leaves,
    broadcast_flattened_prefix_with_treedef, default_registry, dispatch_registry,
    flatten_one_level, flatten_one_level_with_keys, generate_key_paths, is_tree_node, keystr,
    none_leaf_registry, pytree_none, register_dataclass, register_dataclass_with_descriptors,
    register_dataclass_with_fields, register_dataclass_with_registry, register_pytree_node,
    register_pytree_node_class, register_pytree_with_keys, register_pytree_with_keys_class,
    register_static, tracing_registry, tree_all, tree_broadcast, tree_flatten,
    tree_flatten_with_path, tree_leaves, tree_leaves_checked, tree_leaves_with_path, tree_map,
    tree_map_with_path, tree_reduce, tree_reduce_associative, tree_structure, tree_transpose,
    tree_unflatten, treedef_children, treedef_is_leaf, treedef_is_strict_leaf, treedef_tuple,
    treedef_tuple_tracing_registry,
};

pub const TREE_UTIL_PUBLIC_EXPORTS: &[&str] = &[
    "DictKey",
    "FlattenedIndexKey",
    "GetAttrKey",
    "KeyEntry",
    "KeyPath",
    "Partial",
    "PyTreeDef",
    "SequenceKey",
    "all_leaves",
    "default_registry",
    "flatten_one_level",
    "flatten_one_level_with_keys",
    "is_tree_node",
    "keystr",
    "register_dataclass",
    "register_pytree_node_class",
    "register_pytree_node",
    "register_pytree_with_keys_class",
    "register_pytree_with_keys",
    "register_static",
    "tree_all",
    "tree_broadcast",
    "tree_flatten_with_path",
    "tree_flatten",
    "tree_leaves_with_path",
    "tree_leaves",
    "tree_map_with_path",
    "tree_map",
    "tree_reduce_associative",
    "tree_reduce",
    "tree_structure",
    "tree_transpose",
    "tree_unflatten",
    "treedef_children",
    "treedef_is_leaf",
    "treedef_tuple",
];

pub fn has_tree_util_export(name: &str) -> bool {
    TREE_UTIL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
