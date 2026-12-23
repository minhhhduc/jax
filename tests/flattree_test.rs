use std::any::Any;
use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::api_util::WrapHashably;
use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::flattree::{
    FlatTree, PackInput, flatten, flatten_args, flatten_list, flatten_static_argnums_argnames,
    flatten_static_argnums_argnames_and_return_various_trees, nones, pack, pack_args, statics_mask,
    treedef_args_to_ft, treedef_to_ft, zipstar,
};
use jax::_src::tree_util::{KeyPath, RustTreeDict, RustTreeTuple, rusttree_none, tracing_registry};

fn leaf(value: i64) -> CoreIrValue {
    Arc::new(value)
}

fn downcast<T: 'static>(value: &CoreIrValue) -> &T {
    (&**value as &dyn Any)
        .downcast_ref::<T>()
        .expect("value has the expected concrete type")
}

fn tuple_value(values: Vec<CoreIrValue>) -> CoreIrValue {
    Arc::new(RustTreeTuple(values))
}

#[test]
fn flatten_round_trips_rusttrees() {
    let tree = tuple_value(vec![
        leaf(1),
        tuple_value(vec![leaf(2), leaf(3)]),
        Arc::new(RustTreeDict(
            [("k".to_owned(), leaf(4))].into_iter().collect(),
        )),
    ]);
    let flat = flatten(&tree, None, tracing_registry()).unwrap();
    assert_eq!(flat.len().unwrap(), 4);
    assert_eq!(flat.vals().unwrap().len(), 4);
    assert_eq!(
        flat.unflatten()
            .unwrap()
            .downcast_ref::<RustTreeTuple>()
            .unwrap()
            .0
            .len(),
        3
    );

    // The treedef reproduces the same leaf count and structure.
    let treedef = flat.tree().unwrap();
    assert_eq!(treedef.num_leaves(), 4);
    let again = flatten(&flat.unflatten().unwrap(), None, tracing_registry()).unwrap();
    assert_eq!(again.tree().unwrap(), treedef);
}

#[test]
fn pack_builds_tuples_and_sorted_dicts() {
    let packed = pack(PackInput::Tuple(vec![
        PackInput::Tree(FlatTree::Singleton(leaf(1))),
        PackInput::Dict(vec![
            (
                "b".to_owned(),
                PackInput::Tree(FlatTree::Singleton(leaf(2))),
            ),
            (
                "a".to_owned(),
                PackInput::Tree(FlatTree::Singleton(leaf(3))),
            ),
        ]),
    ]));
    let FlatTree::Tuple(elts) = &packed else {
        panic!("expected a tuple");
    };
    assert_eq!(elts.len(), 2);
    let FlatTree::Dict { keys, .. } = &elts[1] else {
        panic!("expected a dict");
    };
    assert_eq!(keys, &vec!["a".to_owned(), "b".to_owned()]);
    assert_eq!(packed.len().unwrap(), 3);

    let args = pack_args(
        vec![PackInput::Tree(FlatTree::Singleton(leaf(7)))],
        Vec::new(),
    );
    let FlatTree::Tuple(parts) = &args else {
        panic!("expected an args tuple");
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(args.len().unwrap(), 1);
}

#[test]
fn statics_have_no_leaves_but_keep_their_value() {
    let static_value = WrapHashably::from_core_value(leaf(11));
    let tree = FlatTree::Tuple(vec![
        FlatTree::Static(static_value),
        FlatTree::Singleton(leaf(12)),
    ]);
    assert_eq!(tree.len().unwrap(), 1);
    assert_eq!(tree.vals().unwrap().len(), 1);

    let restored = tree.unflatten().unwrap();
    let parts = restored.downcast_ref::<RustTreeTuple>().unwrap();
    assert_eq!(parts.0.len(), 2);
    assert_eq!(*downcast::<i64>(&parts.0[0]), 11);
    assert_eq!(*downcast::<i64>(&parts.0[1]), 12);

    // with_aux / unpack_aux round trip.
    let paired = FlatTree::Singleton(leaf(5)).with_aux(leaf(6));
    let (inner, aux) = paired.unpack_aux().unwrap();
    assert_eq!(*downcast::<i64>(&inner.unflatten().unwrap()), 5);
    assert_eq!(*downcast::<i64>(&aux), 6);

    let err = FlatTree::Singleton(leaf(5))
        .with_aux(leaf(6))
        .unfilter()
        .unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::TypeError);
}

#[test]
fn map_update_void_and_enumerate_follow_kept_leaves() {
    let tree = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Singleton(leaf(2)),
    ]);
    let doubled = tree
        .map(&mut |value| Ok(Arc::new(*downcast::<i64>(&value) * 2) as CoreIrValue))
        .unwrap();
    assert_eq!(
        doubled
            .vals()
            .unwrap()
            .iter()
            .map(|value| *downcast::<i64>(value))
            .collect::<Vec<_>>(),
        vec![2, 4]
    );

    let replaced = tree.update(&[leaf(8), leaf(9)]).unwrap();
    assert_eq!(
        replaced
            .vals()
            .unwrap()
            .iter()
            .map(|value| *downcast::<i64>(value))
            .collect::<Vec<_>>(),
        vec![8, 9]
    );

    assert!(tree.update(&[leaf(1)]).is_err());
    assert!(tree.update(&[leaf(1), leaf(2), leaf(3)]).is_err());

    let voided = tree.void().unwrap();
    for value in voided.vals().unwrap() {
        let _: &jax::_src::tree_util::RustTreeNone = downcast(&value);
    }

    let enumerated = tree.enumerate().unwrap();
    let pairs = enumerated.vals().unwrap();
    let pair = downcast::<RustTreeTuple>(&pairs[1]);
    assert_eq!(*downcast::<usize>(&pair.0[0]), 1);
    assert_eq!(*downcast::<i64>(&pair.0[1]), 2);
}

#[test]
fn filtered_trees_keep_only_kept_leaves_and_restore_the_rest() {
    let tuple = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Singleton(leaf(2)),
    ]);
    let filtered = tuple.filter_with_mask(&[true, false]).unwrap();
    assert_eq!(filtered.len().unwrap(), 1);
    let kept = filtered.vals().unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(*downcast::<i64>(&kept[0]), 1);

    let mapped = filtered
        .map(&mut |value| Ok(Arc::new(*downcast::<i64>(&value) * 10) as CoreIrValue))
        .unwrap();
    assert_eq!(*downcast::<i64>(&mapped.vals().unwrap()[0]), 10);

    // `unfilter` restores both values; the dropped leaf is unchanged.
    let restored = filtered.unfilter().unwrap();
    let values = restored.vals().unwrap();
    assert_eq!(*downcast::<i64>(&values[0]), 1);
    assert_eq!(*downcast::<i64>(&values[1]), 2);

    assert_eq!(
        tuple.filter_with_mask(&[true]).unwrap_err().class(),
        SourceErrorClass::AssertionError
    );
    assert_eq!(
        FlatTree::Singleton(leaf(1)).unfilter().unwrap_err().class(),
        SourceErrorClass::TypeError
    );
}

#[test]
fn unpack_splits_tuple_and_rusttree_trees() {
    let rusttree_input = tuple_value(vec![leaf(1), leaf(2), leaf(3)]);
    let flat = flatten(&rusttree_input, None, tracing_registry()).unwrap();
    assert!(flat.unpackable());
    assert_eq!(flat.tree().unwrap().num_leaves(), 3);
    let parts = flat.unpack().unwrap();
    assert_eq!(parts.len(), 3);
    assert!(parts.iter().all(|part| part.len().unwrap() == 1));

    // `tree` needs rusttree leaves: singletons have no source `tree` property.
    let leaf_tree = flatten(&leaf(1), None, tracing_registry()).unwrap();
    let nested_tree = FlatTree::Tuple(vec![leaf_tree.clone(), leaf_tree.clone()]);
    assert_eq!(nested_tree.tree().unwrap().num_leaves(), 2);

    // `unpack2` applies `unpack` to every component, so each must be
    // tuple-shaped, exactly like the source helper.
    let nested = FlatTree::Tuple(vec![
        FlatTree::Tuple(vec![FlatTree::Singleton(leaf(1))]),
        FlatTree::Tuple(vec![FlatTree::Singleton(leaf(2))]),
    ]);
    let parts = nested.unpack().unwrap();
    assert_eq!(parts.len(), 2);
    let unpack2 = nested.unpack2().unwrap();
    assert_eq!(unpack2.len(), 2);
    assert_eq!(unpack2[0].len(), 1);

    assert!(!FlatTree::Singleton(leaf(1)).unpackable());
    assert_eq!(
        FlatTree::Singleton(leaf(1)).unpack().unwrap_err().class(),
        SourceErrorClass::TypeError
    );
    assert_eq!(
        FlatTree::Singleton(leaf(1)).tree().unwrap_err().class(),
        SourceErrorClass::AttributeError
    );
}

#[test]
fn statics_mask_handles_negative_indices_and_names() {
    let args = vec![leaf(1), leaf(2)];
    let mut kwargs = IndexMap::new();
    kwargs.insert("x".to_owned(), leaf(3));
    kwargs.insert("y".to_owned(), leaf(4));
    assert_eq!(
        statics_mask(&args, &kwargs, &[-1], &[]),
        vec![false, true, false, false]
    );
    assert_eq!(
        statics_mask(&args, &kwargs, &[], &["y".to_owned()]),
        vec![false, false, false, true]
    );
    assert!(statics_mask(&[], &IndexMap::new(), &[-1], &[]).is_empty());
}

#[test]
fn static_argument_flattening_separates_dynamic_leaves() {
    let args = vec![leaf(1), tuple_value(vec![leaf(2), leaf(3)])];
    let mut kwargs = IndexMap::new();
    kwargs.insert("kw".to_owned(), leaf(4));
    let ft = flatten_static_argnums_argnames(
        &args,
        &kwargs,
        &[0],
        &["kw".to_owned()],
        tracing_registry(),
    )
    .unwrap();
    assert_eq!(ft.len().unwrap(), 2);

    let FlatTree::Tuple(parts) = &ft else {
        panic!("expected the (args, kwargs) pair");
    };
    let FlatTree::Tuple(arg_fts) = &parts[0] else {
        panic!("expected the positional tuple");
    };
    assert!(matches!(arg_fts[0], FlatTree::Static(_)));
    assert!(matches!(arg_fts[1], FlatTree::RustTree { .. }));
    let FlatTree::Dict { keys, vals } = &parts[1] else {
        panic!("expected the keyword dict");
    };
    assert_eq!(keys, &vec!["kw".to_owned()]);
    assert!(matches!(vals[0], FlatTree::Static(_)));
}

#[test]
fn various_tree_helper_returns_none_and_filtered_structures() {
    let args = vec![leaf(1), leaf(2)];
    let mut kwargs = IndexMap::new();
    kwargs.insert("k".to_owned(), leaf(3));
    let (ans, tree_nones, tree_filtered) =
        flatten_static_argnums_argnames_and_return_various_trees(&args, &kwargs, &[0], &[])
            .unwrap();
    assert_eq!(ans.len().unwrap(), 2);
    assert_ne!(tree_nones, tree_filtered);
    assert_eq!(
        tree_filtered.num_leaves(),
        flatten(&rusttree_none(), None, tracing_registry())
            .unwrap()
            .tree()
            .unwrap()
            .num_leaves()
            + 2
    );
}

#[test]
fn zipstar_transposes_pairs_of_trees() {
    let pair = |left: i64, right: i64| {
        FlatTree::Tuple(vec![
            FlatTree::Singleton(leaf(left)),
            FlatTree::Singleton(leaf(right)),
        ])
    };
    let ft = FlatTree::Tuple(vec![pair(1, 2), pair(3, 4)]);
    let zipped = zipstar(&ft).unwrap();
    let FlatTree::Tuple(rows) = &zipped else {
        panic!("expected zipped rows");
    };
    assert_eq!(rows.len(), 2);
    let FlatTree::Tuple(first) = &rows[0] else {
        panic!("expected a row tuple");
    };
    assert_eq!(*downcast::<i64>(&first[0].vals().unwrap()[0]), 1);
    assert_eq!(*downcast::<i64>(&first[1].vals().unwrap()[0]), 3);

    assert_eq!(nones(2).len().unwrap(), 2);
    assert_eq!(flatten_list(vec![leaf(1), leaf(2)]).len().unwrap(), 2);

    // Source `safe_zip` refuses mismatched component lengths.
    let mismatched = FlatTree::Tuple(vec![
        pair(1, 2),
        FlatTree::Tuple(vec![FlatTree::Singleton(leaf(3))]),
    ]);
    let err = zipstar(&mismatched).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert_eq!(
        err.message(),
        "safe_zip() argument 1 has length 1 but argument 0 has length 2. All lengths: (2, 1)"
    );

    // ... and refuses zero components instead of returning an empty tree.
    let empty = FlatTree::Tuple(Vec::new());
    let err = zipstar(&empty).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::TypeError);
    assert_eq!(err.message(), "safe_zip requires at least 1 argument");
}

#[test]
fn treedef_helpers_build_structured_trees() {
    let rusttree = flatten(
        &tuple_value(vec![leaf(1), leaf(2)]),
        None,
        tracing_registry(),
    )
    .unwrap();
    let treedef = rusttree.tree().unwrap();
    let ft = treedef_to_ft(&treedef);
    assert_eq!(ft.len().unwrap(), 2);
    let rebuilt = treedef_args_to_ft(&treedef, &[leaf(7), leaf(8)]).unwrap();
    assert_eq!(
        rebuilt
            .vals()
            .unwrap()
            .iter()
            .map(|value| *downcast::<i64>(value))
            .collect::<Vec<_>>(),
        vec![7, 8]
    );
}

#[test]
fn paths_use_key_paths_for_rusttree_leaves() {
    let rusttree = flatten(
        &tuple_value(vec![leaf(1), leaf(2)]),
        None,
        tracing_registry(),
    )
    .unwrap();
    let with_paths = rusttree.paths().unwrap();
    let paths = with_paths.vals().unwrap();
    let first = downcast::<KeyPath>(&paths[0]);
    assert_eq!(first.len(), 1);
    let second = downcast::<KeyPath>(&paths[1]);
    assert_eq!(second.len(), 1);
    assert_ne!(first, second);
}

#[test]
fn flatten_args_wraps_arguments_and_empty_kwargs() {
    let ft = flatten_args(&[tuple_value(vec![leaf(1)]), leaf(2)], tracing_registry()).unwrap();
    assert_eq!(ft.len().unwrap(), 2);
    let FlatTree::Tuple(parts) = &ft else {
        panic!("expected the (args, kwargs) pair");
    };
    assert_eq!(parts.len(), 2);
    assert!(matches!(&parts[1], FlatTree::Dict { keys, .. } if keys.is_empty()));
}

#[test]
fn flat_trees_render_python_reprs() {
    let pair = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Singleton(leaf(2)),
    ]);
    assert_eq!(pair.to_string(), "(1, 2)");
    let single = FlatTree::Tuple(vec![FlatTree::Singleton(leaf(1))]);
    assert_eq!(single.to_string(), "(1,)");

    let dict = FlatTree::Dict {
        keys: vec!["a".to_owned()],
        vals: vec![FlatTree::Singleton(leaf(3))],
    };
    assert_eq!(dict.to_string(), "{'a': 3}");

    let rusttree = flatten(
        &tuple_value(vec![leaf(1), leaf(2)]),
        None,
        tracing_registry(),
    )
    .unwrap();
    let rendered = rusttree.to_string();
    assert!(
        rendered.starts_with("RustTree(vals=[1, 2], tree=RustTreeDef("),
        "{rendered}"
    );

    let static_value = FlatTree::Static(WrapHashably::from_core_value(leaf(5)));
    assert_eq!(static_value.to_string(), "Static(5)");

    let filtered = FlatTree::Singleton(leaf(1))
        .filter_with_mask(&[true])
        .unwrap();
    assert_eq!(filtered.to_string(), "RightsOnly(Right(1))");
}

#[test]
fn flat_trees_compare_structurally_and_hash_consistently() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn digest(value: &FlatTree) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    let left = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Static(WrapHashably::from_core_value(leaf(2))),
    ]);
    let right = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Static(WrapHashably::from_core_value(leaf(2))),
    ]);
    assert_eq!(left, right);
    assert_eq!(digest(&left), digest(&right));

    let different = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Static(WrapHashably::from_core_value(leaf(3))),
    ]);
    assert_ne!(left, different);

    // Opaque host values compare by handle identity.
    let opaque: CoreIrValue = Arc::new(vec![1_u8]);
    let same_handle = FlatTree::Singleton(Arc::clone(&opaque));
    assert_eq!(FlatTree::Singleton(Arc::clone(&opaque)), same_handle);
    assert_ne!(FlatTree::Singleton(Arc::new(vec![1_u8])), same_handle);

    // Filtered trees compare the kept/filtered split as well as the values.
    let tuple = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(1)),
        FlatTree::Singleton(leaf(2)),
    ]);
    assert_eq!(
        tuple.filter_with_mask(&[true, false]).unwrap(),
        tuple.filter_with_mask(&[true, false]).unwrap()
    );
    assert_ne!(
        tuple.filter_with_mask(&[true, false]).unwrap(),
        tuple.filter_with_mask(&[false, true]).unwrap()
    );
}

#[test]
fn get_returns_kept_leaves_by_index() {
    let tree = FlatTree::Tuple(vec![
        FlatTree::Singleton(leaf(7)),
        FlatTree::Singleton(leaf(8)),
    ]);
    assert_eq!(*downcast::<i64>(&tree.get(0).unwrap()), 7);
    assert_eq!(*downcast::<i64>(&tree.get(1).unwrap()), 8);
    let error = tree.get(2).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::IndexError);
    assert_eq!(error.message(), "tuple index out of range");
}

#[test]
fn flat_tree_contract_batch_preserves_leaf_order_and_filter_restore() {
    let tree = flatten(
        &tuple_value(vec![leaf(1), leaf(2), leaf(3)]),
        None,
        tracing_registry(),
    )
    .unwrap();
    assert_eq!(
        tree.vals()
            .unwrap()
            .iter()
            .map(|value| *downcast::<i64>(value))
            .collect::<Vec<_>>(),
        vec![1, 2, 3]
    );

    let filtered = tree.filter_with_mask(&[true, false, true]).unwrap();
    assert_eq!(filtered.len().unwrap(), 2);
    assert_eq!(filtered.unfilter().unwrap(), tree);
    let updated = tree.update(&[leaf(4), leaf(5), leaf(6)]).unwrap();
    assert_eq!(
        updated
            .vals()
            .unwrap()
            .iter()
            .map(|value| *downcast::<i64>(value))
            .collect::<Vec<_>>(),
        vec![4, 5, 6]
    );
}
