use std::any::Any;
use std::cmp::Ordering;
use std::sync::Arc;

use jaxlib::pytree::{
    PyTreeDef, PyTreeError, PyTreeErrorClass, PyTreeKey, PyTreeKeyProtocol, PyTreeRegistry,
    PyTreeValue,
};

#[test]
fn nested_builtin_flatten_is_postorder_and_keeps_leaf_identity() {
    let first: Arc<dyn Any> = Arc::new("first");
    let second: Arc<dyn Any> = Arc::new(2_u32);
    let tree = PyTreeValue::tuple(vec![
        PyTreeValue::leaf_arc(Arc::clone(&first)),
        PyTreeValue::list(vec![
            PyTreeValue::none(),
            PyTreeValue::leaf_arc(Arc::clone(&second)),
        ]),
    ]);

    let (leaves, treedef) = PyTreeRegistry::new().flatten(&tree).unwrap();
    assert_eq!(leaves.len(), 2);
    assert!(Arc::ptr_eq(leaves[0].as_leaf().unwrap(), &first));
    assert!(Arc::ptr_eq(leaves[1].as_leaf().unwrap(), &second));
    assert_eq!(treedef.num_leaves(), 2);
    assert_eq!(treedef.num_nodes(), 5);
    assert_eq!(
        treedef.node_kinds().collect::<Vec<_>>(),
        vec![
            jaxlib::pytree::PyTreeKind::Leaf,
            jaxlib::pytree::PyTreeKind::None,
            jaxlib::pytree::PyTreeKind::Leaf,
            jaxlib::pytree::PyTreeKind::List,
            jaxlib::pytree::PyTreeKind::Tuple,
        ]
    );
    let children = treedef.children();
    assert_eq!(children.len(), 2);
    assert!(children[0].is_leaf());
    assert_eq!(children[1].num_nodes(), 3);
    assert_eq!(children[1].num_leaves(), 1);
}

#[test]
fn dictionaries_sort_keys_and_roundtrip_in_sorted_order() {
    let a: Arc<dyn Any> = Arc::new("a");
    let b: Arc<dyn Any> = Arc::new("b");
    let tree = PyTreeValue::dict(vec![
        (
            PyTreeKey::string("b"),
            PyTreeValue::leaf_arc(Arc::clone(&b)),
        ),
        (
            PyTreeKey::string("a"),
            PyTreeValue::leaf_arc(Arc::clone(&a)),
        ),
    ]);
    let (leaves, treedef) = PyTreeRegistry::new().flatten(&tree).unwrap();
    assert!(Arc::ptr_eq(leaves[0].as_leaf().unwrap(), &a));
    assert!(Arc::ptr_eq(leaves[1].as_leaf().unwrap(), &b));
    let rebuilt = treedef.unflatten(&leaves).unwrap();
    let PyTreeValue::Dict(entries) = rebuilt else {
        panic!("expected dict")
    };
    let entries = entries.borrow();
    assert_eq!(entries[0].0.repr(), "\"a\"");
    assert_eq!(entries[1].0.repr(), "\"b\"");
}

#[test]
fn unflatten_reports_source_leaf_count_errors() {
    let (_, treedef) = PyTreeRegistry::new()
        .flatten(&PyTreeValue::tuple(vec![
            PyTreeValue::leaf(1_u8),
            PyTreeValue::leaf(2_u8),
        ]))
        .unwrap();
    let error = treedef.unflatten(&[]).unwrap_err();
    assert_eq!(error.class(), PyTreeErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "Too few leaves for PyTreeDef; expected 2, got 0"
    );
    let error = treedef
        .unflatten(&[
            PyTreeValue::leaf(1_u8),
            PyTreeValue::leaf(2_u8),
            PyTreeValue::leaf(3_u8),
        ])
        .unwrap_err();
    assert_eq!(
        error.message(),
        "Too many leaves for PyTreeDef; expected 2."
    );
}

struct FailingKey;

impl PyTreeKeyProtocol for FailingKey {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, _other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        Err(PyTreeError::new(
            PyTreeErrorClass::TypeError,
            "key comparison failed",
        ))
    }
    fn equals(&self, _other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(false)
    }
    fn repr(&self) -> String {
        "<failing-key>".to_owned()
    }
}

#[test]
fn dictionary_comparator_failure_keeps_source_error_class_and_cause() {
    let tree = PyTreeValue::dict(vec![
        (PyTreeKey::string("a"), PyTreeValue::leaf(1_u8)),
        (PyTreeKey::new(FailingKey), PyTreeValue::leaf(2_u8)),
    ]);
    let error = PyTreeRegistry::new().flatten(&tree).unwrap_err();
    assert_eq!(error.class(), PyTreeErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "Comparator raised exception while sorting pytree dictionary keys."
    );
    assert_eq!(error.cause().unwrap().class(), PyTreeErrorClass::TypeError);
}

#[test]
fn disabled_builtin_is_a_leaf() {
    let registry = PyTreeRegistry::with_builtins(false, false, false, false);
    let value = PyTreeValue::list(vec![PyTreeValue::leaf(1_u8)]);
    let (leaves, treedef) = registry.flatten(&value).unwrap();
    assert_eq!(leaves.len(), 1);
    assert!(matches!(leaves[0], PyTreeValue::List(_)));
    assert_eq!(treedef.num_leaves(), 1);
    assert!(treedef.is_leaf());
}

#[test]
fn disabled_and_predicate_container_leaves_preserve_handle_identity() {
    let list = PyTreeValue::list(vec![PyTreeValue::leaf(1_u8)]);
    let list_handle = list.list_handle().unwrap();
    list_handle.borrow_mut().push(PyTreeValue::leaf(2_u8));
    let disabled = PyTreeRegistry::with_builtins(true, true, false, true);
    let (leaves, treedef) = disabled.flatten(&list).unwrap();
    assert!(treedef.is_leaf());
    let PyTreeValue::List(disabled_handle) = &leaves[0] else {
        panic!("expected list leaf")
    };
    assert!(std::rc::Rc::ptr_eq(&list_handle, disabled_handle));
    assert_eq!(disabled_handle.borrow().len(), 2);

    let (_, treedef) = PyTreeRegistry::new()
        .flatten_if(&list, |value| Ok(matches!(value, PyTreeValue::List(_))))
        .unwrap();
    assert!(treedef.is_leaf());
    let predicate: &dyn Fn(&PyTreeValue) -> Result<bool, PyTreeError> =
        &|value| Ok(matches!(value, PyTreeValue::List(_)));
    let (leaves, _) = PyTreeRegistry::new()
        .flatten_with_predicate(&list, Some(predicate))
        .unwrap();
    let PyTreeValue::List(predicate_handle) = &leaves[0] else {
        panic!("expected list leaf")
    };
    assert!(std::rc::Rc::ptr_eq(&list_handle, predicate_handle));

    let dict = PyTreeValue::dict(vec![(PyTreeKey::string("a"), PyTreeValue::leaf(1_u8))]);
    let dict_handle = dict.dict_handle().unwrap();
    dict_handle
        .borrow_mut()
        .push((PyTreeKey::string("b"), PyTreeValue::leaf(2_u8)));
    let (leaves, treedef) = PyTreeRegistry::new().flatten(&dict).unwrap();
    assert_eq!(leaves.len(), 2);
    assert_eq!(treedef.num_leaves(), 2);
}

#[test]
fn predicate_error_precedes_container_dispatch() {
    let list = PyTreeValue::list(vec![PyTreeValue::leaf(1_u8)]);
    let error = PyTreeRegistry::new()
        .flatten_if(&list, |_value| {
            Err(PyTreeError::new(
                PyTreeErrorClass::TypeError,
                "predicate failed",
            ))
        })
        .unwrap_err();
    assert_eq!(error.class(), PyTreeErrorClass::TypeError);
    assert_eq!(error.message(), "predicate failed");
}

#[test]
fn empty_containers_and_none_have_source_counts() {
    for value in [
        PyTreeValue::none(),
        PyTreeValue::tuple(Vec::new()),
        PyTreeValue::list(Vec::new()),
        PyTreeValue::dict(Vec::new()),
    ] {
        let (leaves, treedef) = PyTreeDef::flatten(&value).unwrap();
        assert!(leaves.is_empty());
        assert_eq!(treedef.num_leaves(), 0);
        assert_eq!(treedef.num_nodes(), 1);
        assert!(treedef.unflatten(&[]).is_ok());
    }
}
