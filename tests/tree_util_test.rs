use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};

use indexmap::IndexMap;
use jax::_src::core::{JaxprTuple, SourceError, SourceErrorClass};
use jax::_src::custom_api_util::ClassToken;
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::tree_util::{EqualityError, equality_errors, equality_errors_rusttreedef};
use jax::tree;
use jax::tree_util::{
    DictKey, FlattenedIndexKey, GetAttrKey, KeyEntry, KeyLeafPair, PlainFlattenMethod,
    RustTreeAuxValue, RustTreeDataclass, RustTreeDataclassAux, RustTreeDataclassField,
    RustTreeDataclassFieldValue, RustTreeDict, RustTreeKeyPaths, RustTreeList, RustTreeNodeClass,
    RustTreeTuple, RustTreeValue, RustTreeWithKeysClass, SequenceKey, all_leaves,
    broadcast_flattened_prefix_with_treedef, default_registry, flatten_one_level,
    flatten_one_level_with_keys, is_tree_node, keystr, none_leaf_registry, rusttree_none,
    register_dataclass, register_dataclass_with_fields, register_rusttree_node,
    register_rusttree_node_class, register_rusttree_with_keys, register_rusttree_with_keys_class,
    register_static, tracing_registry, tree_all, tree_broadcast, tree_flatten,
    tree_flatten_with_path, tree_leaves, tree_leaves_checked, tree_leaves_with_path, tree_map,
    tree_map_with_path, tree_reduce, tree_reduce_associative, tree_structure, tree_transpose,
    tree_unflatten, treedef_children, treedef_is_leaf, treedef_is_strict_leaf, treedef_tuple,
};

static OPTION_DATACLASS_EVENTS: LazyLock<Mutex<Vec<&'static str>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

fn val<T: Send + Sync + 'static>(v: T) -> RustTreeValue {
    Arc::new(v)
}

fn as_i32(v: &RustTreeValue) -> i32 {
    *(&**v as &dyn std::any::Any)
        .downcast_ref::<i32>()
        .expect("i32 leaf")
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct CustomPair {
    x: i32,
    y: i32,
    tag: String,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct StaticLabel(&'static str);

#[test]
fn builtin_containers_flatten_unflatten_display_and_none_leaf_registry() {
    let mut dict_map = BTreeMap::new();
    dict_map.insert("b".to_owned(), val(2_i32));
    dict_map.insert("a".to_owned(), val(1_i32));
    let nested = val(RustTreeList(vec![
        val(RustTreeTuple(vec![val(10_i32), rusttree_none()])),
        val(RustTreeDict(dict_map)),
    ]));

    let (leaves, treedef) = tree_flatten(&nested, None).unwrap();
    let ints: Vec<i32> = leaves.iter().map(as_i32).collect();
    // Dict keys are sorted lexicographically ("a" before "b"), None has 0 leaves.
    assert_eq!(ints, vec![10, 1, 2]);
    assert_eq!(treedef.num_leaves(), 3);
    assert_eq!(treedef.num_nodes(), 7);
    assert!(!treedef_is_leaf(&treedef));
    assert_eq!(
        treedef.to_string(),
        "RustTreeDef([(*, None), {'a': *, 'b': *}])"
    );

    // Unflatten and re-verify structure.
    let rebuilt = tree_unflatten(&treedef, vec![val(100_i32), val(11_i32), val(22_i32)]).unwrap();
    let (rebuilt_leaves, rebuilt_td) = tree_flatten(&rebuilt, None).unwrap();
    assert_eq!(rebuilt_td, treedef);
    assert_eq!(
        rebuilt_leaves.iter().map(as_i32).collect::<Vec<_>>(),
        vec![100, 11, 22]
    );

    // Wrong leaf count returns ValueError.
    let err = tree_unflatten(&treedef, vec![val(1_i32)]).unwrap_err();
    assert_eq!(err.class, SourceErrorClass::ValueError);

    // IndexMap and JaxprTuple flatten identically to RustTreeDict / RustTreeTuple.
    let mut idx = IndexMap::new();
    idx.insert("z".to_owned(), val(9_i32));
    idx.insert("a".to_owned(), val(8_i32));
    let idx_tree = val(JaxprTuple::new(vec![val(idx), val(())]));
    let (idx_leaves, idx_td) = tree_flatten(&idx_tree, None).unwrap();
    assert_eq!(
        idx_leaves.iter().map(as_i32).collect::<Vec<_>>(),
        vec![8, 9]
    );
    assert_eq!(idx_td.to_string(), "RustTreeDef(({'a': *, 'z': *}, None))");

    // none_leaf_registry treats None as a leaf with 1 leaf.
    let (none_leaves, none_td) = none_leaf_registry().flatten(&rusttree_none(), None).unwrap();
    assert_eq!(none_leaves.len(), 1);
    assert!(treedef_is_strict_leaf(&none_td));
    let (_, default_none_td) = tree_flatten(&rusttree_none(), None).unwrap();
    assert!(treedef_is_leaf(&default_none_td));
    assert!(!treedef_is_strict_leaf(&default_none_td));

    // is_leaf predicate can treat tuples as leaves.
    let tuple_tree = val(RustTreeTuple(vec![val(1_i32), val(2_i32)]));
    let (stopped, stopped_td) =
        tree_flatten(&tuple_tree, Some(&|v| (**v).is::<RustTreeTuple>())).unwrap();
    assert_eq!(stopped.len(), 1);
    assert!(treedef_is_strict_leaf(&stopped_td));

    assert!(all_leaves(&[val(1_i32), val(2_i32)], None).unwrap());
    assert!(!all_leaves(&[tuple_tree], None).unwrap());

    assert!(is_tree_node(TypeId::of::<RustTreeDict>()));
    assert!(!is_tree_node(TypeId::of::<i32>()));
}

#[test]
fn treedef_children_compose_tuple_checked_and_walk_work() {
    let t1 = val(RustTreeTuple(vec![val(1_i32), val(2_i32)]));
    let t2 = val(RustTreeList(vec![val(3_i32)]));
    let td1 = tree_structure(&t1, None).unwrap();
    let td2 = tree_structure(&t2, None).unwrap();

    let combined = treedef_tuple(&[td1.clone(), td2.clone()]);
    assert_eq!(treedef_children(&combined), vec![td1.clone(), td2]);
    assert_eq!(combined.num_leaves(), 3);

    let outer = tree_structure(&val(RustTreeTuple(vec![val(0_i32), val(0_i32)])), None).unwrap();
    let composed = outer.compose(&td1);
    assert_eq!(composed.num_leaves(), 4);
    assert_eq!(composed.to_string(), "RustTreeDef(((*, *), (*, *)))");

    let walked = td1
        .walk(
            |spec, children: Vec<i32>| Ok(children.into_iter().sum::<i32>() + spec.arity as i32),
            |leaf| Ok(as_i32(&leaf)),
            vec![val(10_i32), val(20_i32)],
        )
        .unwrap();
    assert_eq!(walked, 32);

    let (tracing_leaves, tracing_td) = tracing_registry().flatten(&t1, None).unwrap();
    assert_eq!(tracing_leaves.len(), 2);
    assert_eq!(
        tree_leaves_checked(&tracing_td, &t1)
            .unwrap()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(
        tree_leaves_checked(&combined, &t1).unwrap_err().class,
        SourceErrorClass::AssertionError
    );
}

#[test]
fn tree_map_transpose_reduce_all_and_broadcast_work() {
    let a = val(RustTreeTuple(vec![
        val(1_i32),
        val(RustTreeList(vec![val(2_i32), val(3_i32)])),
    ]));
    let b = val(RustTreeTuple(vec![
        val(10_i32),
        val(RustTreeList(vec![val(20_i32), val(30_i32)])),
    ]));
    let mapped = tree_map(
        |args| Ok(val(as_i32(&args[0]) + as_i32(&args[1]))),
        &a,
        &[&b],
        None,
    )
    .unwrap();
    assert_eq!(
        tree_leaves(&mapped, None)
            .unwrap()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![11, 22, 33]
    );

    // tree_map prefix: prefix leaf broadcasts over subtree in `b`? Wait: in tree_map(prefix, full),
    // prefix is `a` and `b` has extra subtree!
    let prefix = val(RustTreeTuple(vec![val(5_i32), val(6_i32)]));
    let prefix_mapped = tree_map(
        |args| {
            let x = as_i32(&args[0]);
            // args[1] is either i32 or RustTreeList([20, 30])
            if let Some(list) = (&*args[1] as &dyn std::any::Any).downcast_ref::<RustTreeList>() {
                Ok(val(x + as_i32(&list.0[0]) + as_i32(&list.0[1])))
            } else {
                Ok(val(x + as_i32(&args[1])))
            }
        },
        &prefix,
        &[&b],
        None,
    )
    .unwrap();
    assert_eq!(
        tree_leaves(&prefix_mapped, None)
            .unwrap()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![15, 56]
    );

    // Transpose [(1, 2, 3), (4, 5, 6)] -> ([1, 4], [2, 5], [3, 6])
    let row0 = val(RustTreeTuple(vec![val(1_i32), val(2_i32), val(3_i32)]));
    let row1 = val(RustTreeTuple(vec![val(4_i32), val(5_i32), val(6_i32)]));
    let matrix = val(RustTreeList(vec![row0, row1]));
    let outer_td = tree_structure(&val(RustTreeList(vec![val(0_i32), val(0_i32)])), None).unwrap();
    let transposed = tree_transpose(&outer_td, None, &matrix).unwrap();
    let cols_td = tree_structure(&transposed, None).unwrap();
    assert_eq!(cols_td.to_string(), "RustTreeDef(([*, *], [*, *], [*, *]))");
    assert_eq!(
        tree_leaves(&transposed, None)
            .unwrap()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![1, 4, 2, 5, 3, 6]
    );

    // Reduce & associative reduce & all
    assert_eq!(
        tree_reduce(|acc, leaf| Ok(acc + as_i32(&leaf)), &a, Some(0_i32), None).unwrap(),
        6
    );
    assert_eq!(
        tree_reduce_associative(|x, y| Ok(x + y), |leaf| Ok(as_i32(&leaf)), &a, None, None)
            .unwrap(),
        6
    );
    let bool_tree = val(RustTreeList(vec![val(true), val(false)]));
    assert!(
        !tree_all(
            &bool_tree,
            |v| Ok(*(&**v as &dyn std::any::Any).downcast_ref::<bool>().unwrap()),
            None
        )
        .unwrap()
    );

    // Broadcast prefix onto full
    let full = val(RustTreeTuple(vec![
        val(0_i32),
        val(RustTreeList(vec![val(0_i32), val(0_i32)])),
    ]));
    let broadcast = tree_broadcast(&prefix, &full, None).unwrap();
    assert_eq!(
        tree_leaves(&broadcast, None)
            .unwrap()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![5, 6, 6]
    );
    let (p_leaves, p_td) = tree_flatten(&prefix, None).unwrap();
    let f_td = tree_structure(&full, None).unwrap();
    let b_leaves = broadcast_flattened_prefix_with_treedef(&p_leaves, &p_td, &f_td).unwrap();
    assert_eq!(
        b_leaves.iter().map(as_i32).collect::<Vec<_>>(),
        vec![5, 6, 6]
    );
}

#[test]
fn custom_registration_static_key_paths_debug_info_tree_module_and_macros() {
    register_rusttree_with_keys(
        TypeId::of::<CustomPair>(),
        "CustomPair",
        Arc::new(|v| {
            let pair = (&**v as &dyn std::any::Any)
                .downcast_ref::<CustomPair>()
                .ok_or_else(|| {
                    SourceError::new(SourceErrorClass::TypeError, "expected CustomPair")
                })?;
            Ok((
                vec![
                    (
                        KeyEntry::GetAttr(GetAttrKey {
                            name: "x".to_owned(),
                        }),
                        val(pair.x),
                    ),
                    (
                        KeyEntry::GetAttr(GetAttrKey {
                            name: "y".to_owned(),
                        }),
                        val(pair.y),
                    ),
                ],
                RustTreeAuxValue::new(pair.tag.clone()),
            ))
        }),
        Arc::new(|aux, children| {
            let tag = aux.downcast_ref::<String>().unwrap().clone();
            Ok(val(CustomPair {
                x: as_i32(&children[0]),
                y: as_i32(&children[1]),
                tag,
            }))
        }),
        None,
    )
    .unwrap();
    register_static::<StaticLabel>().unwrap();

    let mut dict = BTreeMap::new();
    dict.insert(
        "item".to_owned(),
        val(CustomPair {
            x: 3,
            y: 4,
            tag: "pt".to_owned(),
        }),
    );
    dict.insert("meta".to_owned(), val(StaticLabel("static")));
    let tree_val = val(RustTreeList(vec![val(RustTreeDict(dict))]));

    let (kp_leaves, kp_td) = tree_flatten_with_path(&tree_val, None).unwrap();
    assert_eq!(kp_leaves.len(), 2);
    assert_eq!(keystr(&kp_leaves[0].0, false, ""), "[0]['item'].x");
    assert_eq!(keystr(&kp_leaves[1].0, true, "/"), "0/item/y");
    assert_eq!(tree_leaves_with_path(&tree_val, None).unwrap().len(), 2);

    // RustTreeKeyPaths integrates directly with DebugInfo::set_result_paths.
    let dbg = DebugInfo::new("jit", "f", None, ResultPaths::Unknown)
        .set_result_paths(&RustTreeKeyPaths(&tree_val))
        .unwrap();
    assert_eq!(
        dbg.safe_result_paths(2),
        vec!["result[0]['item'].x", "result[0]['item'].y"]
    );

    let mapped = tree_map_with_path(
        |kp, vals| {
            let offset = if keystr(kp, true, ".").ends_with(".x") {
                10
            } else {
                20
            };
            Ok(val(as_i32(&vals[0]) + offset))
        },
        &tree_val,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(
        tree_leaves(&mapped, None)
            .unwrap()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![13, 24]
    );

    // Custom registration without flatten_with_keys falls back to FlattenedIndexKey.
    #[derive(Clone, Debug)]
    struct IndexedBox(i32);
    register_rusttree_node(
        TypeId::of::<IndexedBox>(),
        "IndexedBox",
        Arc::new(|v| {
            let b = (&**v as &dyn std::any::Any)
                .downcast_ref::<IndexedBox>()
                .unwrap();
            Ok((vec![val(b.0)], RustTreeAuxValue::none()))
        }),
        Arc::new(|_, ch| Ok(val(IndexedBox(as_i32(&ch[0]))))),
        None,
    )
    .unwrap();
    let ib = val(IndexedBox(99));
    let (ib_pairs, _) = flatten_one_level_with_keys(&ib).unwrap();
    assert_eq!(
        ib_pairs[0].0,
        KeyEntry::FlattenedIndex(FlattenedIndexKey { key: 0 })
    );
    assert_eq!(flatten_one_level(&ib).unwrap().0.len(), 1);
    assert_eq!(
        KeyEntry::Sequence(SequenceKey { idx: 2 }).to_string(),
        "[2]"
    );
    assert_eq!(
        KeyEntry::Dict(DictKey {
            key: "a".to_owned()
        })
        .to_string(),
        "['a']"
    );
    assert!(!default_registry().same_identity(none_leaf_registry()));
    assert_eq!(kp_td.children().len(), 1);

    // jax::tree aliases & macro parity
    let simple = val(RustTreeTuple(vec![val(1_i32), val(2_i32)]));
    let (t_leaves, t_td) = tree::flatten(&simple, None).unwrap();
    let (m_leaves, m_td) = jax::macros::_src::tree::flatten!(&simple).unwrap();
    assert_eq!(t_td, m_td);
    assert_eq!(t_leaves.len(), m_leaves.len());
    let (u_leaves, u_td) = jax::macros::_src::tree_util::tree_flatten!(&simple).unwrap();
    assert_eq!(u_td, t_td);
    assert_eq!(u_leaves.len(), 2);
    let _ = jax::macros::_src::tree::unflatten!(&t_td, u_leaves).unwrap();
    assert_eq!(
        jax::macros::_src::tree_util::keystr!(&[KeyEntry::Sequence(SequenceKey { idx: 0 })]),
        "[0]"
    );
    let _ = tree::leaves(&simple, None).unwrap();
    let _ = tree::structure(&simple, None).unwrap();
    let _ = jax::macros::_src::tree::structure!(&simple).unwrap();
    let _ = jax::macros::_src::tree::leaves!(&simple).unwrap();
}

#[test]
fn equality_errors_are_lazy_and_preserve_source_structural_branches() {
    let left = val(RustTreeTuple(vec![
        val(1_i32),
        val(RustTreeList(vec![val(2_i32)])),
    ]));
    let right = val(RustTreeTuple(vec![
        val(1_i32),
        val(RustTreeList(vec![val(2_i32), val(3_i32)])),
    ]));

    let direct: Vec<EqualityError> = equality_errors(&left, &right, None)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(direct.len(), 1);
    assert_eq!(
        direct[0].0,
        vec![KeyEntry::Sequence(SequenceKey { idx: 1 })]
    );
    assert_eq!(direct[0].1, "list of length 1");
    assert_eq!(direct[0].2, "list of length 2");
    assert_eq!(direct[0].3, "the lengths do not match");
    let via_macro = jax::macros::_src::tree_util::equality_errors!(&left, &right)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(via_macro, direct);

    // The source checks list length before the root flatten call and uses the
    // source-shaped length diagnostic.
    let short = val(RustTreeList(vec![val(1_i32)]));
    let long = val(RustTreeList(vec![val(1_i32), val(2_i32)]));
    let length_error = equality_errors(&short, &long, None)
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(length_error.0, Vec::<KeyEntry>::new());
    assert_eq!(length_error.1, "list of length 1");
    assert_eq!(length_error.2, "list of length 2");
    assert_eq!(length_error.3, "the lengths do not match");

    // No tree2 structure callback is evaluated while tree1 has a non-leaf
    // structure and its raw type already differs.
    let calls = std::cell::Cell::new(0);
    let callback = |value: &RustTreeValue| {
        calls.set(calls.get() + 1);
        assert!(!(&**value as &dyn std::any::Any).is::<RustTreeTuple>());
        false
    };
    let mut lazy = equality_errors(&short, &val(RustTreeTuple(vec![val(1_i32)])), Some(&callback));
    assert_eq!(calls.get(), 0);
    let type_error = lazy.next().unwrap().unwrap();
    assert_eq!(type_error.3, "their Python types differ");
    assert!(calls.get() > 0);

    let leaf_td = tree_structure(&val(7_i32), None).unwrap();
    let list_td = tree_structure(&val(RustTreeList(vec![val(7_i32)])), None).unwrap();
    let leaf_vs_list = equality_errors_rusttreedef(&leaf_td, &list_td)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(leaf_vs_list.1, "rusttree leaf");
    assert_eq!(leaf_vs_list.2, "<class 'list'>");
    #[derive(Clone, Debug)]
    struct FailNode;
    let flatten_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_for_flatten = Arc::clone(&flatten_calls);
    register_rusttree_node(
        TypeId::of::<FailNode>(),
        "FailNode",
        Arc::new(move |_| {
            let call = calls_for_flatten.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call >= 2 {
                Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "late failing flatten",
                ))
            } else {
                Ok((Vec::new(), RustTreeAuxValue::none()))
            }
        }),
        Arc::new(|_, _| Ok(val(FailNode))),
        None,
    )
    .unwrap();
    let seen_fail_node = std::cell::Cell::new(0);
    let late_callback = |value: &RustTreeValue| {
        if (&**value as &dyn std::any::Any).is::<FailNode>() {
            let seen = seen_fail_node.get();
            seen_fail_node.set(seen + 1);
            return seen == 0;
        }
        false
    };
    let left_with_late_error = val(RustTreeTuple(vec![
        val(RustTreeList(vec![val(1_i32)])),
        val(FailNode),
    ]));
    let right_with_late_error = val(RustTreeTuple(vec![
        val(RustTreeList(vec![val(1_i32), val(2_i32)])),
        val(FailNode),
    ]));
    let mut late = equality_errors(
        &left_with_late_error,
        &right_with_late_error,
        Some(&late_callback),
    );
    assert!(late.next().unwrap().is_ok());
    assert_eq!(
        late.next().unwrap().unwrap_err().message(),
        "late failing flatten"
    );
    assert!(late.next().is_none());
    let left_td = tree_structure(&left, None).unwrap();
    let right_td = tree_structure(&right, None).unwrap();
    let from_treedef = equality_errors_rusttreedef(&left_td, &right_td)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let from_treedef_macro =
        jax::macros::_src::tree_util::equality_errors_rusttreedef!(&left_td, &right_td)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
    assert_eq!(from_treedef_macro, from_treedef);
    assert_eq!(from_treedef.len(), 1);

    #[derive(Clone, Debug)]
    struct KeyedNode {
        key: String,
        value: i32,
    }
    register_rusttree_with_keys(
        TypeId::of::<KeyedNode>(),
        "KeyedNode",
        Arc::new(|value| {
            let node = (&**value as &dyn std::any::Any)
                .downcast_ref::<KeyedNode>()
                .unwrap();
            Ok((
                vec![(KeyEntry::Custom(node.key.clone()), val(node.value))],
                RustTreeAuxValue::none(),
            ))
        }),
        Arc::new(|_, children| Ok(children.into_iter().next().unwrap())),
        None,
    )
    .unwrap();
    let keyed_left = val(KeyedNode {
        key: "left".to_owned(),
        value: 1,
    });
    let keyed_right = val(KeyedNode {
        key: "right".to_owned(),
        value: 1,
    });
    let key_error = equality_errors(&keyed_left, &keyed_right, None)
        .next()
        .unwrap()
        .unwrap_err();
    assert_eq!(key_error.class, SourceErrorClass::AssertionError);
}

#[derive(Debug)]
struct RegisteredClassNode {
    left: i32,
    right: i32,
    tag: String,
}

impl RustTreeNodeClass for RegisteredClassNode {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Ok((
            vec![val(self.left), val(self.right)],
            RustTreeAuxValue::new(self.tag.clone()),
        ))
    }

    fn tree_unflatten(
        aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        if children.len() != 2 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "RegisteredClassNode expects two children",
            ));
        }
        Ok(Self {
            left: as_i32(&children[0]),
            right: as_i32(&children[1]),
            tag: aux_data.downcast_ref::<String>().cloned().ok_or_else(|| {
                SourceError::new(SourceErrorClass::TypeError, "RegisteredClassNode tag")
            })?,
        })
    }
}

struct RegisteredKeyedClass {
    left: i32,
    right: i32,
}

impl RustTreeWithKeysClass for RegisteredKeyedClass {
    fn tree_flatten_with_keys(&self) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError> {
        Ok((
            vec![
                (
                    KeyEntry::GetAttr(GetAttrKey {
                        name: "left".to_owned(),
                    }),
                    val(self.left),
                ),
                (
                    KeyEntry::GetAttr(GetAttrKey {
                        name: "right".to_owned(),
                    }),
                    val(self.right),
                ),
            ],
            RustTreeAuxValue::none(),
        ))
    }

    const PLAIN_TREE_FLATTEN: Option<PlainFlattenMethod<Self>> = Some(Self::tree_flatten);

    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Ok((
            vec![val(self.right), val(self.left)],
            RustTreeAuxValue::none(),
        ))
    }

    fn tree_unflatten(
        _aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        if children.len() != 2 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "RegisteredKeyedClass expects two children",
            ));
        }
        Ok(Self {
            left: as_i32(&children[1]),
            right: as_i32(&children[0]),
        })
    }
}

struct FailingRegisteredNode;

impl RustTreeNodeClass for FailingRegisteredNode {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Err(SourceError::new(
            SourceErrorClass::RuntimeError,
            "registered flatten callback failed",
        ))
    }

    fn tree_unflatten(
        _aux_data: &RustTreeAuxValue,
        _children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        Ok(Self)
    }
}
struct ErrorKeyedClass {
    keyed_calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl RustTreeWithKeysClass for ErrorKeyedClass {
    fn tree_flatten_with_keys(&self) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError> {
        self.keyed_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok((
            vec![(KeyEntry::Custom("fallback".to_owned()), val(99_i32))],
            RustTreeAuxValue::none(),
        ))
    }

    const PLAIN_TREE_FLATTEN: Option<PlainFlattenMethod<Self>> = Some(Self::tree_flatten);

    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Err(SourceError::new(
            SourceErrorClass::RuntimeError,
            "plain keyed flatten failed",
        ))
    }

    fn tree_unflatten(
        _aux_data: &RustTreeAuxValue,
        _children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        unreachable!()
    }
}
#[jax::_src::core::dataclass(init = preserve)]
struct GeneratedDataclassMetadata {
    value: i32,
    #[dataclass(static_field)]
    tag: bool,
    #[dataclass(init = false)]
    cache: i32,
}
struct RegisteredDataclass {
    value: RustTreeValue,
    meta: i32,
    dropped: bool,
}

impl RustTreeNodeClass for RegisteredDataclass {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Ok((
            vec![Arc::clone(&self.value)],
            RustTreeAuxValue::new((self.meta, self.dropped)),
        ))
    }

    fn tree_unflatten(
        aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        let (meta, dropped) = *aux_data.downcast_ref::<(i32, bool)>().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "dataclass metadata mismatch")
        })?;
        Ok(Self {
            value: Arc::clone(children.first().ok_or_else(|| {
                SourceError::new(SourceErrorClass::ValueError, "dataclass child missing")
            })?),
            meta,
            dropped,
        })
    }
}

impl RustTreeDataclass for RegisteredDataclass {
    const DATA_FIELDS: Option<&'static [&'static str]> = None;
    const META_FIELDS: Option<&'static [&'static str]> = None;
    const DATACLASS_FIELDS: Option<&'static [RustTreeDataclassField]> = Some(&[
        RustTreeDataclassField::new("value", true, false),
        RustTreeDataclassField::new("meta", true, true),
        RustTreeDataclassField::new("dropped", true, false),
    ]);
    const DROP_FIELDS: &'static [&'static str] = &["dropped"];

    fn dataclass_get_field(&self, name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        match name {
            "value" => Ok(RustTreeDataclassFieldValue::Data(Arc::clone(&self.value))),
            "meta" => Ok(RustTreeDataclassFieldValue::Meta(RustTreeAuxValue::new(
                self.meta,
            ))),
            "dropped" => Ok(RustTreeDataclassFieldValue::Meta(RustTreeAuxValue::new(
                self.dropped,
            ))),
            _ => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                format!("unknown dataclass field `{name}`"),
            )),
        }
    }

    fn dataclass_construct(
        fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        if fields.len() != 2 {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "dataclass constructor received unexpected fields",
            ));
        }
        let mut fields = fields.into_iter();
        let (meta_name, meta_value) = fields.next().unwrap();
        let meta = match (meta_name.as_str(), meta_value) {
            ("meta", RustTreeDataclassFieldValue::Meta(value)) => {
                *value.downcast_ref::<i32>().ok_or_else(|| {
                    SourceError::new(SourceErrorClass::TypeError, "meta type mismatch")
                })?
            }
            _ => {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    "meta field mismatch",
                ));
            }
        };
        let (data_name, data_value) = fields.next().unwrap();
        let value = match (data_name.as_str(), data_value) {
            ("value", RustTreeDataclassFieldValue::Data(value)) => value,
            _ => {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    "data field mismatch",
                ));
            }
        };
        Ok(Self {
            value,
            meta,
            dropped: false,
        })
    }
}

struct BangDataclass(RegisteredDataclass);

impl RustTreeNodeClass for BangDataclass {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        self.0.tree_flatten()
    }

    fn tree_unflatten(
        aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        Ok(Self(RegisteredDataclass::tree_unflatten(
            aux_data, children,
        )?))
    }
}

impl RustTreeDataclass for BangDataclass {
    const DATA_FIELDS: Option<&'static [&'static str]> = None;
    const META_FIELDS: Option<&'static [&'static str]> = None;
    const DATACLASS_FIELDS: Option<&'static [RustTreeDataclassField]> = Some(&[
        RustTreeDataclassField::new("value", true, false),
        RustTreeDataclassField::new("meta", true, true),
        RustTreeDataclassField::new("dropped", true, false),
    ]);
    const DROP_FIELDS: &'static [&'static str] = &["dropped"];

    fn dataclass_get_field(&self, name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        self.0.dataclass_get_field(name)
    }

    fn dataclass_construct(
        fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Ok(Self(RegisteredDataclass::dataclass_construct(fields)?))
    }
}
struct DescriptorDataclass;

impl RustTreeDataclass for DescriptorDataclass {
    const DATACLASS_FIELDS: Option<&'static [RustTreeDataclassField]> = Some(&[
        RustTreeDataclassField::new("x", true, false),
        RustTreeDataclassField::new("meta", true, true),
        RustTreeDataclassField::new("drop", true, false),
    ]);

    fn dataclass_get_field(&self, _name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "descriptor test does not flatten",
        ))
    }

    fn dataclass_construct(
        _fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "descriptor test does not construct",
        ))
    }
}

struct BangOptionDataclass;

impl RustTreeDataclass for BangOptionDataclass {
    fn dataclass_get_field(&self, _name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "not flattened",
        ))
    }

    fn dataclass_construct(
        _fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "not constructed",
        ))
    }
}
#[jax::_src::tree_util::register_dataclass(
    data_fields = ["x"],
    meta_fields = ["meta"],
)]
struct OptionAttributedDataclass {
    x: RustTreeValue,
    meta: i32,
}

impl RustTreeDataclass for OptionAttributedDataclass {
    fn dataclass_get_field(&self, name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        match name {
            "x" => {
                OPTION_DATACLASS_EVENTS.lock().unwrap().push("x");
                Ok(RustTreeDataclassFieldValue::Data(Arc::clone(&self.x)))
            }
            "meta" => {
                OPTION_DATACLASS_EVENTS.lock().unwrap().push("meta");
                Ok(RustTreeDataclassFieldValue::Meta(RustTreeAuxValue::new(
                    self.meta,
                )))
            }
            _ => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "unknown option field",
            )),
        }
    }

    fn dataclass_construct(
        fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        let (meta_name, meta_value) = fields.first().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "missing option metadata")
        })?;
        let meta = if meta_name == "meta" {
            let RustTreeDataclassFieldValue::Meta(value) = meta_value else {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    "bad option metadata",
                ));
            };
            *value.downcast_ref::<i32>().ok_or_else(|| {
                SourceError::new(SourceErrorClass::TypeError, "bad option metadata")
            })?
        } else {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "bad option field order",
            ));
        };
        let (data_name, data_value) = fields
            .get(1)
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "missing option data"))?;
        if data_name != "x" {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "bad option data order",
            ));
        }
        let x = match data_value {
            RustTreeDataclassFieldValue::Data(value) => Arc::clone(value),
            RustTreeDataclassFieldValue::Meta(_) => {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    "bad option data",
                ));
            }
        };
        Ok(Self { x, meta })
    }
}
struct UndescribedDataclass;

impl RustTreeDataclass for UndescribedDataclass {
    fn dataclass_get_field(&self, _name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "not used",
        ))
    }

    fn dataclass_construct(
        _fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Err(SourceError::new(SourceErrorClass::TypeError, "not used"))
    }
}
#[jax::_src::tree_util::register_dataclass]
struct AttributedDataclass(RegisteredDataclass);

impl RustTreeNodeClass for AttributedDataclass {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        self.0.tree_flatten()
    }

    fn tree_unflatten(
        aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        Ok(Self(RegisteredDataclass::tree_unflatten(
            aux_data, children,
        )?))
    }
}

impl RustTreeDataclass for AttributedDataclass {
    const DATA_FIELDS: Option<&'static [&'static str]> = None;
    const META_FIELDS: Option<&'static [&'static str]> = None;
    const DATACLASS_FIELDS: Option<&'static [RustTreeDataclassField]> = Some(&[
        RustTreeDataclassField::new("value", true, false),
        RustTreeDataclassField::new("meta", true, true),
        RustTreeDataclassField::new("dropped", true, false),
    ]);
    const DROP_FIELDS: &'static [&'static str] = &["dropped"];

    fn dataclass_get_field(&self, name: &str) -> Result<RustTreeDataclassFieldValue, SourceError> {
        self.0.dataclass_get_field(name)
    }

    fn dataclass_construct(
        fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Ok(Self(RegisteredDataclass::dataclass_construct(fields)?))
    }
}
#[jax::_src::tree_util::register_rusttree_with_keys_class]
struct AttributedKeyedClass(i32);

impl RustTreeWithKeysClass for AttributedKeyedClass {
    fn tree_flatten_with_keys(&self) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError> {
        Ok((
            vec![(
                KeyEntry::GetAttr(GetAttrKey {
                    name: "value".to_owned(),
                }),
                val(self.0),
            )],
            RustTreeAuxValue::none(),
        ))
    }

    fn tree_unflatten(
        _aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        Ok(Self(as_i32(children.first().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "missing keyed attributed child",
            )
        })?)))
    }
}
#[jax::_src::tree_util::register_rusttree_node_class]
struct AttributedClassNode(i32);

impl RustTreeNodeClass for AttributedClassNode {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Ok((vec![val(self.0)], RustTreeAuxValue::none()))
    }

    fn tree_unflatten(
        _aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError> {
        Ok(Self(as_i32(children.first().ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "missing attributed child")
        })?)))
    }
}

#[test]
fn class_registration_function_macro_attribute_and_duplicate_semantics() {
    assert_eq!(
        GeneratedDataclassMetadata::__RUSTTREE_DATACLASS_FIELDS,
        &[
            RustTreeDataclassField::new("value", true, false),
            RustTreeDataclassField::new("tag", true, true),
            RustTreeDataclassField::new("cache", false, false),
        ]
    );
    let one_missing = register_dataclass_with_fields::<DescriptorDataclass>(
        ClassToken::native::<DescriptorDataclass>(),
        Some(&["x"]),
        None,
        &[],
    )
    .unwrap_err();
    assert_eq!(one_missing.class, SourceErrorClass::TypeError);
    assert_eq!(
        one_missing.message,
        "register_dataclass: data_fields and meta_fields must both be specified when either is specified. Got data_fields=['x'] meta_fields=None."
    );
    let missing_init = register_dataclass_with_fields::<DescriptorDataclass>(
        ClassToken::native::<DescriptorDataclass>(),
        Some(&["x"]),
        Some(&["meta"]),
        &[],
    )
    .unwrap_err();
    assert_eq!(missing_init.class, SourceErrorClass::ValueError);
    assert_eq!(
        missing_init.message,
        "data_fields and meta_fields must include all dataclass fields with ``init=True`` and only them. Missing fields: {'drop'}. Add them to drop_fields to suppress this error."
    );
    let unexpected_init = register_dataclass_with_fields::<DescriptorDataclass>(
        ClassToken::native::<DescriptorDataclass>(),
        Some(&["x", "extra"]),
        Some(&["meta"]),
        &[],
    )
    .unwrap_err();
    assert_eq!(unexpected_init.class, SourceErrorClass::ValueError);
    assert_eq!(
        unexpected_init.message,
        "data_fields and meta_fields must include all dataclass fields with ``init=True`` and only them. Missing fields: {'drop'}. Add them to drop_fields to suppress this error. Unexpected fields: {'extra'}."
    );
    register_dataclass_with_fields::<DescriptorDataclass>(
        ClassToken::native::<DescriptorDataclass>(),
        Some(&["x"]),
        Some(&["meta"]),
        &["drop"],
    )
    .unwrap();
    let overlap = register_dataclass_with_fields::<UndescribedDataclass>(
        ClassToken::native::<UndescribedDataclass>(),
        Some(&["same"]),
        Some(&["same"]),
        &[],
    )
    .unwrap_err();
    assert_eq!(overlap.class, SourceErrorClass::ValueError);
    assert_eq!(
        overlap.message,
        "data_fields and meta_fields must not overlap. Overlapping fields: {'same'}."
    );
    register_dataclass_with_fields::<UndescribedDataclass>(
        ClassToken::native::<UndescribedDataclass>(),
        Some(&[""]),
        Some(&["meta"]),
        &[],
    )
    .unwrap();
    OPTION_DATACLASS_EVENTS.lock().unwrap().clear();
    jax::macros::_src::tree_util::register_dataclass!(
        BangOptionDataclass,
        ClassToken::native::<BangOptionDataclass>(),
        Some(&["x"]),
        Some(&["meta"]),
        &[],
    )
    .unwrap();
    let option_value = val(OptionAttributedDataclass {
        x: val(13_i32),
        meta: 17,
    });
    let (option_children, option_aux) = flatten_one_level(&option_value).unwrap();
    assert_eq!(as_i32(&option_children[0]), 13);
    assert_eq!(
        option_aux
            .downcast_ref::<RustTreeDataclassAux>()
            .unwrap()
            .meta
            .len(),
        1
    );
    assert_eq!(*OPTION_DATACLASS_EVENTS.lock().unwrap(), ["x", "meta"]);
    OPTION_DATACLASS_EVENTS.lock().unwrap().clear();
    tree_flatten(&option_value, None).unwrap();
    assert_eq!(*OPTION_DATACLASS_EVENTS.lock().unwrap(), ["meta", "x"]);
    let dataclass_token = ClassToken::native::<RegisteredDataclass>();
    assert_eq!(
        register_dataclass::<RegisteredDataclass>(dataclass_token).unwrap(),
        dataclass_token
    );
    let dataclass_value = val(RegisteredDataclass {
        value: val(7_i32),
        meta: 11,
        dropped: true,
    });
    let (dataclass_children, dataclass_aux) = flatten_one_level(&dataclass_value).unwrap();
    assert_eq!(as_i32(&dataclass_children[0]), 7);
    assert_eq!(
        dataclass_aux
            .downcast_ref::<RustTreeDataclassAux>()
            .map(|aux| {
                aux.meta.first().and_then(|(name, value)| {
                    value.downcast_ref::<i32>().map(|v| (name.as_str(), *v))
                })
            }),
        Some(Some(("meta", 11))),
    );
    let dataclass_rebuilt = tree_unflatten(
        &tree_structure(&dataclass_value, None).unwrap(),
        dataclass_children,
    )
    .unwrap();
    let rebuilt_dataclass = (&*dataclass_rebuilt as &dyn std::any::Any)
        .downcast_ref::<RegisteredDataclass>()
        .unwrap();
    assert!(!rebuilt_dataclass.dropped);
    assert_eq!(
        as_i32(&flatten_one_level(&dataclass_rebuilt).unwrap().0[0]),
        7
    );

    jax::macros::_src::tree_util::register_dataclass!(
        BangDataclass,
        ClassToken::native::<BangDataclass>(),
    )
    .unwrap();
    let attributed_dataclass = val(AttributedDataclass(RegisteredDataclass {
        value: val(8_i32),
        meta: 12,
        dropped: false,
    }));
    assert_eq!(
        as_i32(&flatten_one_level(&attributed_dataclass).unwrap().0[0]),
        8
    );
    let duplicate_dataclass =
        register_dataclass::<RegisteredDataclass>(dataclass_token).unwrap_err();
    assert_eq!(duplicate_dataclass.class, SourceErrorClass::ValueError);
    assert_eq!(
        duplicate_dataclass.message,
        format!(
            "Duplicate custom dataclass RustTreeDef type registration for {}.",
            std::any::type_name::<RegisteredDataclass>()
        )
    );
    let node_token = ClassToken::native::<RegisteredClassNode>();
    assert_eq!(
        register_rusttree_node_class::<RegisteredClassNode>(node_token).unwrap(),
        node_token
    );
    let node = val(RegisteredClassNode {
        left: 3,
        right: 4,
        tag: "class".to_owned(),
    });
    let (node_children, node_aux) = flatten_one_level(&node).unwrap();
    assert_eq!(
        node_children.iter().map(as_i32).collect::<Vec<_>>(),
        vec![3, 4]
    );
    let rebuilt = tree_unflatten(&tree_structure(&node, None).unwrap(), node_children).unwrap();
    let rebuilt = (&*rebuilt as &dyn std::any::Any)
        .downcast_ref::<RegisteredClassNode>()
        .unwrap();
    assert_eq!(
        (rebuilt.left, rebuilt.right, rebuilt.tag.as_str()),
        (3, 4, "class")
    );
    assert_eq!(node_aux.downcast_ref::<String>().unwrap(), "class");

    let duplicate = register_rusttree_node_class::<RegisteredClassNode>(node_token).unwrap_err();
    assert_eq!(duplicate.class, SourceErrorClass::ValueError);
    assert_eq!(
        duplicate.message,
        format!(
            "Duplicate custom RustTreeDef type registration for {}.",
            std::any::type_name::<RegisteredClassNode>()
        )
    );

    let keyed_token = ClassToken::native::<RegisteredKeyedClass>();
    jax::macros::_src::tree_util::register_rusttree_with_keys_class!(
        RegisteredKeyedClass,
        keyed_token,
    )
    .unwrap();
    let keyed = val(RegisteredKeyedClass { left: 5, right: 6 });
    assert_eq!(
        flatten_one_level(&keyed)
            .unwrap()
            .0
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>(),
        vec![6, 5]
    );
    let (keyed_pairs, _) = flatten_one_level_with_keys(&keyed).unwrap();
    assert_eq!(keyed_pairs[0].0.to_string(), ".left");
    assert_eq!(keyed_pairs[1].0.to_string(), ".right");

    let keyed_error_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    register_rusttree_with_keys_class::<ErrorKeyedClass>(ClassToken::native::<ErrorKeyedClass>())
        .unwrap();
    let keyed_error = flatten_one_level(&val(ErrorKeyedClass {
        keyed_calls: Arc::clone(&keyed_error_calls),
    }))
    .unwrap_err();
    assert_eq!(keyed_error.class, SourceErrorClass::RuntimeError);
    assert_eq!(keyed_error.message, "plain keyed flatten failed");
    assert_eq!(
        keyed_error_calls.load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    let failing_token = ClassToken::native::<FailingRegisteredNode>();
    register_rusttree_node_class::<FailingRegisteredNode>(failing_token).unwrap();
    let callback_error = flatten_one_level(&val(FailingRegisteredNode)).unwrap_err();
    assert_eq!(callback_error.class, SourceErrorClass::RuntimeError);
    assert_eq!(callback_error.message, "registered flatten callback failed");
    let attributed_token = ClassToken::native::<AttributedClassNode>();
    let attributed_duplicate =
        AttributedClassNode::__register_rusttree_node_class(attributed_token).unwrap_err();
    assert_eq!(attributed_duplicate.class, SourceErrorClass::ValueError);
    let keyed_attribute_token = ClassToken::native::<AttributedKeyedClass>();
    let keyed_attribute_duplicate =
        AttributedKeyedClass::__register_rusttree_with_keys_class(keyed_attribute_token).unwrap_err();
    assert_eq!(
        keyed_attribute_duplicate.class,
        SourceErrorClass::ValueError
    );
    let keyed_attribute = val(AttributedKeyedClass(10));
    assert_eq!(
        flatten_one_level_with_keys(&keyed_attribute)
            .unwrap()
            .0
            .first()
            .unwrap()
            .1
            .as_ref()
            .downcast_ref::<i32>()
            .copied(),
        Some(10)
    );
    let attributed = val(AttributedClassNode(9));
    assert_eq!(as_i32(&flatten_one_level(&attributed).unwrap().0[0]), 9);
}

#[test]
fn tree_module_contract_facade_round_trips_flattened_values() {
    let value = val(RustTreeTuple(vec![val(3_i32), val(5_i32)]));
    let (leaves, treedef) = tree::flatten(&value, None).unwrap();
    assert_eq!(leaves.iter().map(as_i32).collect::<Vec<_>>(), vec![3, 5]);
    assert_eq!(tree::leaves(&value, None).unwrap().len(), 2);
    assert_eq!(tree::structure(&value, None).unwrap(), treedef);
    let rebuilt = tree::unflatten(&treedef, vec![val(8_i32), val(13_i32)]).unwrap();
    assert_eq!(tree::leaves(&rebuilt, None).unwrap().iter().map(as_i32).collect::<Vec<_>>(), vec![8, 13]);
}
