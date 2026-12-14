use std::any::Any;
use std::cell::Cell;
use std::cmp::Ordering;
use std::rc::Rc;
use std::sync::Arc;

use jaxlib::pytree::{
    PyTreeDef, PyTreeError, PyTreeErrorClass, PyTreeKey, PyTreeKeyProtocol, PyTreeRegistry,
    PyTreeTraversalGuard, PyTreeValue,
};

struct AllowTraversal;
impl PyTreeTraversalGuard for AllowTraversal {
    fn enter(&mut self, _value: &PyTreeValue) -> Result<(), PyTreeError> {
        Ok(())
    }
    fn leave(&mut self, _value: &PyTreeValue) {}
}

fn flatten(
    registry: &PyTreeRegistry,
    tree: &PyTreeValue,
) -> Result<(Vec<PyTreeValue>, PyTreeDef), PyTreeError> {
    registry.flatten(tree, &mut AllowTraversal)
}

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

    let (leaves, treedef) = flatten(&PyTreeRegistry::new(), &tree).unwrap();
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
    let (leaves, treedef) = flatten(&PyTreeRegistry::new(), &tree).unwrap();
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
    let (_, treedef) = flatten(
        &PyTreeRegistry::new(),
        &PyTreeValue::tuple(vec![PyTreeValue::leaf(1_u8), PyTreeValue::leaf(2_u8)]),
    )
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
    fn not_equals(&self, _other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(true)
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
    let error = flatten(&PyTreeRegistry::new(), &tree).unwrap_err();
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
    let (leaves, treedef) = flatten(&registry, &value).unwrap();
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
    let (leaves, treedef) = flatten(&disabled, &list).unwrap();
    assert!(treedef.is_leaf());
    let PyTreeValue::List(disabled_handle) = &leaves[0] else {
        panic!("expected list leaf")
    };
    assert!(std::rc::Rc::ptr_eq(&list_handle, disabled_handle));
    assert_eq!(disabled_handle.borrow().len(), 2);

    let (_, treedef) = PyTreeRegistry::new()
        .flatten_if(&list, &mut AllowTraversal, |value| {
            Ok(matches!(value, PyTreeValue::List(_)))
        })
        .unwrap();
    assert!(treedef.is_leaf());
    let predicate: &dyn Fn(&PyTreeValue) -> Result<Option<bool>, PyTreeError> =
        &|value| Ok(Some(matches!(value, PyTreeValue::List(_))));
    let mut guard = AllowTraversal;
    let (leaves, _) = PyTreeRegistry::new()
        .flatten_with_predicate(&list, &mut guard, Some(predicate))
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
    let (leaves, treedef) = flatten(&PyTreeRegistry::new(), &dict).unwrap();
    assert_eq!(leaves.len(), 2);
    assert_eq!(treedef.num_leaves(), 2);
}

#[test]
fn predicate_error_precedes_container_dispatch() {
    let list = PyTreeValue::list(vec![PyTreeValue::leaf(1_u8)]);
    let error = PyTreeRegistry::new()
        .flatten_if(&list, &mut AllowTraversal, |_value| {
            Err(PyTreeError::new(
                PyTreeErrorClass::TypeError,
                "predicate failed",
            ))
        })
        .unwrap_err();
    assert_eq!(error.class(), PyTreeErrorClass::TypeError);
    assert_eq!(error.message(), "predicate failed");

    let predicate = |_value: &PyTreeValue| Ok(None);
    let mut guard = AllowTraversal;
    let (_, tree) = PyTreeRegistry::new()
        .flatten_with_predicate(&list, &mut guard, Some(&predicate))
        .unwrap();
    assert!(!tree.is_leaf());
}

#[test]
fn empty_containers_and_none_have_source_counts() {
    for value in [
        PyTreeValue::none(),
        PyTreeValue::tuple(Vec::new()),
        PyTreeValue::list(Vec::new()),
        PyTreeValue::dict(Vec::new()),
    ] {
        let (leaves, treedef) = PyTreeDef::flatten(&value, &mut AllowTraversal).unwrap();
        assert!(leaves.is_empty());
        assert_eq!(treedef.num_leaves(), 0);
        assert_eq!(treedef.num_nodes(), 1);
        assert!(treedef.unflatten(&[]).is_ok());
    }
}

struct CycleGuard {
    active: Vec<Option<usize>>,
}

struct TupleIdentityGuard {
    active: Vec<Option<usize>>,
    mismatch: bool,
}

impl PyTreeTraversalGuard for TupleIdentityGuard {
    fn enter(&mut self, value: &PyTreeValue) -> Result<(), PyTreeError> {
        self.active.push(
            value
                .tuple_handle()
                .map(|handle| Rc::as_ptr(&handle) as *const () as usize),
        );
        Ok(())
    }

    fn leave(&mut self, value: &PyTreeValue) {
        let expected = self.active.pop().flatten();
        let actual = value
            .tuple_handle()
            .map(|handle| Rc::as_ptr(&handle) as *const () as usize);
        if expected != actual {
            self.mismatch = true;
        }
    }
}

#[test]
fn tuple_guard_leave_keeps_entered_container_identity() {
    let tree = PyTreeValue::tuple(vec![PyTreeValue::tuple(vec![PyTreeValue::leaf(1_u8)])]);
    let mut guard = TupleIdentityGuard {
        active: Vec::new(),
        mismatch: false,
    };
    flatten_inner_for_test(&tree, &mut guard);
    assert!(!guard.mismatch);
}

fn flatten_inner_for_test(tree: &PyTreeValue, guard: &mut dyn PyTreeTraversalGuard) {
    PyTreeRegistry::new().flatten(tree, guard).unwrap();
}

impl PyTreeTraversalGuard for CycleGuard {
    fn enter(&mut self, value: &PyTreeValue) -> Result<(), PyTreeError> {
        let identity = value
            .list_handle()
            .map(|handle| Rc::as_ptr(&handle) as usize);
        if let Some(identity) = identity
            && self
                .active
                .iter()
                .flatten()
                .any(|active| *active == identity)
        {
            return Err(PyTreeError::new(
                PyTreeErrorClass::RuntimeError,
                "pytree traversal cycle",
            ));
        }
        self.active.push(identity);
        Ok(())
    }

    fn leave(&mut self, _value: &PyTreeValue) {
        self.active.pop();
    }
}

#[test]
fn live_child_reads_observe_predicate_mutation() {
    let first: Arc<dyn Any> = Arc::new(1_u8);
    let replacement: Arc<dyn Any> = Arc::new(9_u8);
    let list = PyTreeValue::list(vec![
        PyTreeValue::leaf_arc(Arc::clone(&first)),
        PyTreeValue::leaf(2_u8),
    ]);
    let handle = list.list_handle().unwrap();
    let changed = Rc::new(Cell::new(false));
    let changed_for_predicate = Rc::clone(&changed);
    let replacement_for_predicate = Arc::clone(&replacement);
    let predicate = move |value: &PyTreeValue| {
        if matches!(value, PyTreeValue::Leaf(_)) && !changed_for_predicate.replace(true) {
            handle.borrow_mut()[1] = PyTreeValue::leaf_arc(replacement_for_predicate.clone());
        }
        Ok(Some(false))
    };
    let mut guard = AllowTraversal;
    let (leaves, tree) = PyTreeRegistry::new()
        .flatten_with_predicate(&list, &mut guard, Some(&predicate))
        .unwrap();
    assert_eq!(tree.num_leaves(), 2);
    assert!(Arc::ptr_eq(leaves[0].as_leaf().unwrap(), &first));
    assert!(Arc::ptr_eq(leaves[1].as_leaf().unwrap(), &replacement));
}

#[test]
fn live_dict_value_reads_observe_predicate_mutation() {
    let first: Arc<dyn Any> = Arc::new(1_u8);
    let replacement: Arc<dyn Any> = Arc::new(9_u8);
    let dict = PyTreeValue::dict(vec![
        (
            PyTreeKey::string("a"),
            PyTreeValue::leaf_arc(Arc::clone(&first)),
        ),
        (PyTreeKey::string("b"), PyTreeValue::leaf(2_u8)),
    ]);
    let handle = dict.dict_handle().unwrap();
    let changed = Rc::new(Cell::new(false));
    let changed_for_predicate = Rc::clone(&changed);
    let replacement_for_predicate = Arc::clone(&replacement);
    let predicate = move |value: &PyTreeValue| {
        if matches!(value, PyTreeValue::Leaf(_)) && !changed_for_predicate.replace(true) {
            handle.borrow_mut()[1].1 = PyTreeValue::leaf_arc(replacement_for_predicate.clone());
        }
        Ok(Some(false))
    };
    let mut guard = AllowTraversal;
    let (leaves, _) = PyTreeRegistry::new()
        .flatten_with_predicate(&dict, &mut guard, Some(&predicate))
        .unwrap();
    assert!(Arc::ptr_eq(leaves[1].as_leaf().unwrap(), &replacement));
}

struct TieKey(u8);
impl PyTreeKeyProtocol for TieKey {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, _other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        Ok(Ordering::Equal)
    }
    fn equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.0 == other.0))
    }
    fn not_equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(other
            .as_any()
            .downcast_ref::<Self>()
            .is_none_or(|other| self.0 != other.0))
    }
    fn repr(&self) -> String {
        self.0.to_string()
    }
}

#[test]
fn compare_equal_distinct_keys_keep_stable_insertion_order() {
    let first: Arc<dyn Any> = Arc::new(1_u8);
    let second: Arc<dyn Any> = Arc::new(2_u8);
    let tree = PyTreeValue::dict(vec![
        (
            PyTreeKey::new(TieKey(1)),
            PyTreeValue::leaf_arc(Arc::clone(&first)),
        ),
        (
            PyTreeKey::new(TieKey(2)),
            PyTreeValue::leaf_arc(Arc::clone(&second)),
        ),
    ]);
    let (leaves, _) = flatten(&PyTreeRegistry::new(), &tree).unwrap();
    assert!(Arc::ptr_eq(leaves[0].as_leaf().unwrap(), &first));
    assert!(Arc::ptr_eq(leaves[1].as_leaf().unwrap(), &second));
}

struct EqualityFailure;
impl PyTreeKeyProtocol for EqualityFailure {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, _other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        Ok(Ordering::Equal)
    }
    fn equals(&self, _other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Err(PyTreeError::new(
            PyTreeErrorClass::TypeError,
            "equality failed",
        ))
    }
    fn not_equals(&self, _other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Err(PyTreeError::new(
            PyTreeErrorClass::TypeError,
            "not-equality failed",
        ))
    }
    fn repr(&self) -> String {
        "<equality-failure>".to_owned()
    }
}

#[test]
fn treedef_equality_does_not_suppress_key_errors() {
    let tree = PyTreeValue::dict(vec![(
        PyTreeKey::new(EqualityFailure),
        PyTreeValue::leaf(1_u8),
    )]);
    let (_, left) = flatten(&PyTreeRegistry::new(), &tree).unwrap();
    let (_, right) = flatten(&PyTreeRegistry::new(), &tree).unwrap();
    let error = left.try_eq(&right).unwrap_err();
    assert_eq!(error.class(), PyTreeErrorClass::TypeError);
    assert_eq!(error.message(), "not-equality failed");
}

struct DifferentNotEqual(u8);
impl PyTreeKeyProtocol for DifferentNotEqual {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        Ok(self.0.cmp(
            &other
                .as_any()
                .downcast_ref::<Self>()
                .map_or(self, |other| other)
                .0,
        ))
    }
    fn equals(&self, _other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(true)
    }
    fn not_equals(&self, _other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(true)
    }
    fn repr(&self) -> String {
        self.0.to_string()
    }
}

#[test]
fn treedef_equality_uses_distinct_not_equal_protocol() {
    let left = PyTreeValue::dict(vec![(
        PyTreeKey::new(DifferentNotEqual(1)),
        PyTreeValue::leaf(1_u8),
    )]);
    let right = PyTreeValue::dict(vec![(
        PyTreeKey::new(DifferentNotEqual(1)),
        PyTreeValue::leaf(1_u8),
    )]);
    let (_, left) = flatten(&PyTreeRegistry::new(), &left).unwrap();
    let (_, right) = flatten(&PyTreeRegistry::new(), &right).unwrap();
    assert!(!left.try_eq(&right).unwrap());
}

struct ReorderState {
    handle: Option<jaxlib::pytree::PyTreeDictHandle>,
    fired: bool,
}

struct ReorderKey {
    id: u8,
    state: Rc<std::cell::RefCell<ReorderState>>,
}

impl PyTreeKeyProtocol for ReorderKey {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        Ok(self.id.cmp(
            &other
                .as_any()
                .downcast_ref::<Self>()
                .map_or(self, |other| other)
                .id,
        ))
    }
    fn equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        let Some(other) = other.as_any().downcast_ref::<Self>() else {
            return Ok(false);
        };
        let handle = {
            let mut state = self.state.borrow_mut();
            if state.fired {
                None
            } else {
                state.fired = true;
                state.handle.clone()
            }
        };
        if let Some(handle) = handle {
            handle.borrow_mut().reverse();
        }
        Ok(self.id == other.id)
    }
    fn not_equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(other
            .as_any()
            .downcast_ref::<Self>()
            .is_none_or(|other| self.id != other.id))
    }
    fn repr(&self) -> String {
        self.id.to_string()
    }
}

#[test]
fn live_dict_lookup_restarts_after_equality_reorders_entries() {
    let state = Rc::new(std::cell::RefCell::new(ReorderState {
        handle: None,
        fired: false,
    }));
    let key_a = PyTreeKey::new(ReorderKey {
        id: 1,
        state: Rc::clone(&state),
    });
    let key_b = PyTreeKey::new(ReorderKey {
        id: 2,
        state: Rc::clone(&state),
    });
    let first: Arc<dyn Any> = Arc::new(1_u8);
    let second: Arc<dyn Any> = Arc::new(2_u8);
    let tree = PyTreeValue::dict(vec![
        (key_a, PyTreeValue::leaf_arc(first)),
        (key_b, PyTreeValue::leaf_arc(Arc::clone(&second))),
    ]);
    state.borrow_mut().handle = tree.dict_handle();
    let handle = tree.dict_handle().unwrap();
    let replaced = Rc::new(Cell::new(false));
    let replaced_for_predicate = Rc::clone(&replaced);
    let predicate = move |value: &PyTreeValue| {
        if matches!(value, PyTreeValue::Leaf(_)) && !replaced_for_predicate.replace(true) {
            handle.borrow_mut()[1].0 = PyTreeKey::new(ReorderKey {
                id: 2,
                state: Rc::clone(&state),
            });
        }
        Ok(Some(false))
    };
    let mut guard = AllowTraversal;
    let (leaves, _) = PyTreeRegistry::new()
        .flatten_with_predicate(&tree, &mut guard, Some(&predicate))
        .unwrap();
    assert_eq!(leaves[1].as_leaf().unwrap().downcast_ref::<u8>(), Some(&2));
}

#[test]
fn caller_guard_terminates_cycle_and_predicate_can_select_cycle_as_leaf() {
    let cycle = PyTreeValue::list(Vec::new());
    cycle
        .list_handle()
        .unwrap()
        .borrow_mut()
        .push(cycle.clone());
    let mut guard = CycleGuard { active: Vec::new() };
    let error = PyTreeRegistry::new()
        .flatten(&cycle, &mut guard)
        .unwrap_err();
    assert_eq!(error.class(), PyTreeErrorClass::RuntimeError);

    let predicate = |value: &PyTreeValue| Ok(Some(matches!(value, PyTreeValue::List(_))));
    let mut guard = CycleGuard { active: Vec::new() };
    let (leaves, tree) = PyTreeRegistry::new()
        .flatten_with_predicate(&cycle, &mut guard, Some(&predicate))
        .unwrap();
    assert!(tree.is_leaf());
    let PyTreeValue::List(leaf_handle) = &leaves[0] else {
        panic!("expected cycle leaf")
    };
    assert!(Rc::ptr_eq(leaf_handle, &cycle.list_handle().unwrap()));
}
