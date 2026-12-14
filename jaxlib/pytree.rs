//! Python-free foundation for JAX pytree traversal.
//!
//! This module intentionally contains only the built-in node kinds.  Custom
//! node registration, key paths, and serialization are separate translation
//! slices; keeping those concerns out of this core makes the postorder
//! invariant explicit and keeps foreign values opaque.

use std::any::Any;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

/// Error classes used by the source pytree implementation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PyTreeErrorClass {
    TypeError,
    ValueError,
    RuntimeError,
}

/// An error carrying the source exception class, message, and optional cause.
#[derive(Debug)]
pub struct PyTreeError {
    class: PyTreeErrorClass,
    message: String,
    cause: Option<Box<PyTreeError>>,
}

impl PyTreeError {
    pub fn new(class: PyTreeErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
            cause: None,
        }
    }

    pub fn with_cause(
        class: PyTreeErrorClass,
        message: impl Into<String>,
        cause: PyTreeError,
    ) -> Self {
        Self {
            class,
            message: message.into(),
            cause: Some(Box::new(cause)),
        }
    }

    pub fn class(&self) -> PyTreeErrorClass {
        self.class
    }
    pub fn message(&self) -> &str {
        &self.message
    }
    pub fn cause(&self) -> Option<&PyTreeError> {
        self.cause.as_deref()
    }

    fn value(message: impl Into<String>) -> Self {
        Self::new(PyTreeErrorClass::ValueError, message)
    }
}

impl fmt::Display for PyTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for PyTreeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.cause
            .as_deref()
            .map(|cause| cause as &(dyn Error + 'static))
    }
}

/// Built-in node kinds in a [`PyTreeDef`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PyTreeKind {
    Leaf,
    None,
    Tuple,
    List,
    Dict,
}

/// Protocol for dictionary keys used by [`PyTreeValue::Dict`].
///
/// The protocol is deliberately fallible: Python sorting and equality can
/// raise.  Implementations need not be `Send`, `Sync`, or `Clone`; the Arc
/// handle is the only shared representation required by the tree.
pub trait PyTreeKeyProtocol: Any {
    fn as_any(&self) -> &dyn Any;
    fn compare(&self, other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError>;
    fn equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError>;
    fn repr(&self) -> String;
}

/// An identity-preserving, opaque dictionary key handle.
#[derive(Clone)]
pub struct PyTreeKey(Arc<dyn PyTreeKeyProtocol>);

impl PyTreeKey {
    pub fn new<K: PyTreeKeyProtocol>(key: K) -> Self {
        Self(Arc::new(key))
    }

    pub fn string(key: impl Into<String>) -> Self {
        Self::new(StringKey(key.into()))
    }
    pub fn i64(key: i64) -> Self {
        Self::new(I64Key(key))
    }

    pub fn compare(&self, other: &Self) -> Result<Ordering, PyTreeError> {
        self.0.compare(other.0.as_ref())
    }

    pub fn equals(&self, other: &Self) -> Result<bool, PyTreeError> {
        self.0.equals(other.0.as_ref())
    }

    pub fn repr(&self) -> String {
        self.0.repr()
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

struct StringKey(String);

impl PyTreeKeyProtocol for StringKey {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        other
            .as_any()
            .downcast_ref::<Self>()
            .map(|other| self.0.cmp(&other.0))
            .ok_or_else(|| {
                PyTreeError::new(
                    PyTreeErrorClass::TypeError,
                    "unorderable pytree dictionary keys",
                )
            })
    }

    fn equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.0 == other.0))
    }

    fn repr(&self) -> String {
        format!("{:?}", self.0)
    }
}

struct I64Key(i64);

impl PyTreeKeyProtocol for I64Key {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn compare(&self, other: &dyn PyTreeKeyProtocol) -> Result<Ordering, PyTreeError> {
        other
            .as_any()
            .downcast_ref::<Self>()
            .map(|other| self.0.cmp(&other.0))
            .ok_or_else(|| {
                PyTreeError::new(
                    PyTreeErrorClass::TypeError,
                    "unorderable pytree dictionary keys",
                )
            })
    }

    fn equals(&self, other: &dyn PyTreeKeyProtocol) -> Result<bool, PyTreeError> {
        Ok(other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.0 == other.0))
    }

    fn repr(&self) -> String {
        self.0.to_string()
    }
}

/// A pytree value. Container variants retain identity through shared handles;
/// cloning a value never clones its container payload.
pub enum PyTreeValue {
    Leaf(Arc<dyn Any>),
    None,
    Tuple(Rc<[PyTreeValue]>),
    List(Rc<RefCell<Vec<PyTreeValue>>>),
    Dict(Rc<RefCell<Vec<(PyTreeKey, PyTreeValue)>>>),
}

pub type PyTreeListHandle = Rc<RefCell<Vec<PyTreeValue>>>;
pub type PyTreeDictHandle = Rc<RefCell<Vec<(PyTreeKey, PyTreeValue)>>>;

impl Clone for PyTreeValue {
    fn clone(&self) -> Self {
        match self {
            Self::Leaf(value) => Self::Leaf(Arc::clone(value)),
            Self::None => Self::None,
            Self::Tuple(values) => Self::Tuple(Rc::clone(values)),
            Self::List(values) => Self::List(Rc::clone(values)),
            Self::Dict(entries) => Self::Dict(Rc::clone(entries)),
        }
    }
}

impl fmt::Debug for PyTreeValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Leaf(_) => f.write_str("Leaf(..)"),
            Self::None => f.write_str("None"),
            Self::Tuple(values) => f.debug_tuple("Tuple").field(values).finish(),
            Self::List(values) => match values.try_borrow() {
                Ok(values) => f.debug_list().entries(values.iter()).finish(),
                Err(_) => f.write_str("List(<borrowed>)"),
            },
            Self::Dict(entries) => match entries.try_borrow() {
                Ok(entries) => f
                    .debug_map()
                    .entries(entries.iter().map(|(k, v)| (k.repr(), v)))
                    .finish(),
                Err(_) => f.write_str("Dict(<borrowed>)"),
            },
        }
    }
}

impl PyTreeValue {
    pub fn leaf<T: Any>(value: T) -> Self {
        Self::Leaf(Arc::new(value))
    }
    pub fn leaf_arc(value: Arc<dyn Any>) -> Self {
        Self::Leaf(value)
    }
    pub fn none() -> Self {
        Self::None
    }
    pub fn tuple(values: impl Into<Vec<Self>>) -> Self {
        Self::Tuple(Rc::from(values.into().into_boxed_slice()))
    }
    pub fn list(values: impl Into<Vec<Self>>) -> Self {
        Self::List(Rc::new(RefCell::new(values.into())))
    }
    pub fn dict(entries: impl Into<Vec<(PyTreeKey, Self)>>) -> Self {
        Self::Dict(Rc::new(RefCell::new(entries.into())))
    }

    pub fn tuple_handle(&self) -> Option<Rc<[Self]>> {
        match self {
            Self::Tuple(values) => Some(Rc::clone(values)),
            _ => None,
        }
    }
    pub fn list_handle(&self) -> Option<PyTreeListHandle> {
        match self {
            Self::List(values) => Some(Rc::clone(values)),
            _ => None,
        }
    }
    pub fn dict_handle(&self) -> Option<PyTreeDictHandle> {
        match self {
            Self::Dict(entries) => Some(Rc::clone(entries)),
            _ => None,
        }
    }

    pub fn as_leaf(&self) -> Option<&Arc<dyn Any>> {
        match self {
            Self::Leaf(value) => Some(value),
            _ => None,
        }
    }
}

/// Registry of the built-in pytree node kinds.
#[derive(Clone, Copy, Debug)]
pub struct PyTreeRegistry {
    enable_none: bool,
    enable_tuple: bool,
    enable_list: bool,
    enable_dict: bool,
}

pub type PyTreeLeafPredicate<'a> = dyn Fn(&PyTreeValue) -> Result<bool, PyTreeError> + 'a;

impl Default for PyTreeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PyTreeRegistry {
    pub const fn new() -> Self {
        Self {
            enable_none: true,
            enable_tuple: true,
            enable_list: true,
            enable_dict: true,
        }
    }

    pub const fn with_builtins(
        enable_none: bool,
        enable_tuple: bool,
        enable_list: bool,
        enable_dict: bool,
    ) -> Self {
        Self {
            enable_none,
            enable_tuple,
            enable_list,
            enable_dict,
        }
    }

    pub fn flatten(
        &self,
        tree: &PyTreeValue,
    ) -> Result<(Vec<PyTreeValue>, PyTreeDef), PyTreeError> {
        self.flatten_with_predicate(tree, None)
    }

    pub fn flatten_with_predicate(
        &self,
        tree: &PyTreeValue,
        predicate: Option<&PyTreeLeafPredicate<'_>>,
    ) -> Result<(Vec<PyTreeValue>, PyTreeDef), PyTreeError> {
        let mut leaves = Vec::new();
        let mut traversal = Vec::new();
        flatten_inner(self, tree, predicate, &mut leaves, &mut traversal)?;
        Ok((leaves, PyTreeDef { traversal }))
    }

    pub fn flatten_if<F>(
        &self,
        tree: &PyTreeValue,
        predicate: F,
    ) -> Result<(Vec<PyTreeValue>, PyTreeDef), PyTreeError>
    where
        F: Fn(&PyTreeValue) -> Result<bool, PyTreeError>,
    {
        self.flatten_with_predicate(tree, Some(&predicate))
    }
}

pub fn default_registry() -> PyTreeRegistry {
    PyTreeRegistry::new()
}

#[derive(Clone)]
struct Node {
    kind: PyTreeKind,
    arity: usize,
    num_leaves: usize,
    num_nodes: usize,
    dict_keys: Vec<PyTreeKey>,
}

/// Postorder tree definition used to rebuild a pytree from leaves.
#[derive(Clone, Default)]
pub struct PyTreeDef {
    traversal: Vec<Node>,
}

impl fmt::Debug for PyTreeDef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyTreeDef")
            .field("num_leaves", &self.num_leaves())
            .field("num_nodes", &self.num_nodes())
            .field(
                "traversal",
                &self
                    .traversal
                    .iter()
                    .map(|node| (node.kind, node.arity))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl PyTreeDef {
    pub fn flatten(tree: &PyTreeValue) -> Result<(Vec<PyTreeValue>, Self), PyTreeError> {
        PyTreeRegistry::new().flatten(tree)
    }

    pub fn num_leaves(&self) -> usize {
        self.traversal.last().map_or(0, |node| node.num_leaves)
    }
    pub fn num_nodes(&self) -> usize {
        self.traversal.len()
    }
    pub fn is_leaf(&self) -> bool {
        self.traversal.len() == 1 && self.traversal[0].kind == PyTreeKind::Leaf
    }

    pub fn node_kinds(&self) -> impl ExactSizeIterator<Item = PyTreeKind> + '_ {
        self.traversal.iter().map(|node| node.kind)
    }

    pub fn node_arities(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.traversal.iter().map(|node| node.arity)
    }

    pub fn children(&self) -> Vec<Self> {
        let Some(root) = self.traversal.last() else {
            return Vec::new();
        };
        if root.arity == 0 {
            return Vec::new();
        }
        let mut ranges = Vec::with_capacity(root.arity);
        // The root itself is last; walk backwards from its final child.
        let mut cursor = self.traversal.len() - 2;
        for _ in 0..root.arity {
            let node = &self.traversal[cursor];
            let start = cursor + 1 - node.num_nodes;
            ranges.push((start, cursor + 1));
            cursor = start.saturating_sub(1);
        }
        ranges.reverse();
        ranges
            .into_iter()
            .map(|(start, end)| Self {
                traversal: self.traversal[start..end].to_vec(),
            })
            .collect()
    }

    pub fn unflatten(&self, leaves: &[PyTreeValue]) -> Result<PyTreeValue, PyTreeError> {
        let mut agenda = Vec::new();
        let mut leaf_index = 0;
        for node in &self.traversal {
            if agenda.len() < node.arity {
                return Err(PyTreeError::new(
                    PyTreeErrorClass::RuntimeError,
                    "PyTreeDef traversal did not yield a valid postorder tree.",
                ));
            }
            match node.kind {
                PyTreeKind::Leaf => {
                    let Some(value) = leaves.get(leaf_index) else {
                        return Err(PyTreeError::value(format!(
                            "Too few leaves for PyTreeDef; expected {}, got {}",
                            self.num_leaves(),
                            leaf_index
                        )));
                    };
                    agenda.push(value.clone());
                    leaf_index += 1;
                }
                PyTreeKind::None => agenda.push(PyTreeValue::None),
                PyTreeKind::Tuple | PyTreeKind::List | PyTreeKind::Dict => {
                    let start = agenda.len() - node.arity;
                    let values = agenda.split_off(start);
                    let value = match node.kind {
                        PyTreeKind::Tuple => PyTreeValue::tuple(values),
                        PyTreeKind::List => PyTreeValue::list(values),
                        PyTreeKind::Dict => PyTreeValue::dict(
                            node.dict_keys
                                .iter()
                                .cloned()
                                .zip(values)
                                .collect::<Vec<_>>(),
                        ),
                        _ => unreachable!(),
                    };
                    agenda.push(value);
                }
            }
        }
        if leaf_index != leaves.len() {
            return Err(PyTreeError::value(format!(
                "Too many leaves for PyTreeDef; expected {}.",
                self.num_leaves()
            )));
        }
        if agenda.len() != 1 {
            return Err(PyTreeError::new(
                PyTreeErrorClass::RuntimeError,
                "PyTreeDef traversal did not yield a singleton.",
            ));
        }
        Ok(agenda.pop().expect("checked singleton"))
    }

    pub fn try_eq(&self, other: &Self) -> Result<bool, PyTreeError> {
        if self.traversal.len() != other.traversal.len() {
            return Ok(false);
        }
        for (left, right) in self.traversal.iter().zip(&other.traversal) {
            if left.kind != right.kind
                || left.arity != right.arity
                || left.dict_keys.len() != right.dict_keys.len()
            {
                return Ok(false);
            }
            for (a, b) in left.dict_keys.iter().zip(&right.dict_keys) {
                if !a.equals(b)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

impl PartialEq for PyTreeDef {
    fn eq(&self, other: &Self) -> bool {
        self.try_eq(other).unwrap_or(false)
    }
}

impl Eq for PyTreeDef {}

fn flatten_inner(
    registry: &PyTreeRegistry,
    value: &PyTreeValue,
    predicate: Option<&PyTreeLeafPredicate<'_>>,
    leaves: &mut Vec<PyTreeValue>,
    traversal: &mut Vec<Node>,
) -> Result<(), PyTreeError> {
    let start_leaves = leaves.len();
    let start_nodes = traversal.len();
    let mut node = Node {
        kind: PyTreeKind::Leaf,
        arity: 0,
        num_leaves: 0,
        num_nodes: 0,
        dict_keys: Vec::new(),
    };
    if predicate
        .map(|predicate| predicate(value))
        .transpose()?
        .unwrap_or(false)
    {
        leaves.push(value.clone());
        node.num_leaves = 1;
        node.num_nodes = 1;
        traversal.push(node);
        return Ok(());
    }
    match value {
        PyTreeValue::Leaf(value) => leaves.push(PyTreeValue::Leaf(Arc::clone(value))),
        PyTreeValue::None if registry.enable_none => node.kind = PyTreeKind::None,
        PyTreeValue::None => leaves.push(value.clone()),
        PyTreeValue::Tuple(values) if registry.enable_tuple => {
            node.kind = PyTreeKind::Tuple;
            node.arity = values.len();
            for value in values.iter() {
                flatten_inner(registry, value, predicate, leaves, traversal)?;
            }
        }
        PyTreeValue::Tuple(_) => leaves.push(value.clone()),
        PyTreeValue::List(values) if registry.enable_list => {
            node.kind = PyTreeKind::List;
            let values = values
                .try_borrow()
                .map_err(|_| {
                    PyTreeError::new(
                        PyTreeErrorClass::RuntimeError,
                        "pytree list is already borrowed",
                    )
                })?
                .clone();
            node.arity = values.len();
            for value in &values {
                flatten_inner(registry, value, predicate, leaves, traversal)?;
            }
        }
        PyTreeValue::List(_) => leaves.push(value.clone()),
        PyTreeValue::Dict(entries) if registry.enable_dict => {
            node.kind = PyTreeKind::Dict;
            let entries = entries
                .try_borrow()
                .map_err(|_| {
                    PyTreeError::new(
                        PyTreeErrorClass::RuntimeError,
                        "pytree dict is already borrowed",
                    )
                })?
                .clone();
            let sorted = sort_dict_entries(&entries)?;
            node.arity = sorted.len();
            node.dict_keys = sorted.iter().map(|(key, _)| key.clone()).collect();
            for (_, value) in sorted {
                flatten_inner(registry, &value, predicate, leaves, traversal)?;
            }
        }
        PyTreeValue::Dict(_) => leaves.push(value.clone()),
    }
    node.num_leaves = leaves.len() - start_leaves;
    node.num_nodes = traversal.len() - start_nodes + 1;
    traversal.push(node);
    Ok(())
}

fn sort_dict_entries(
    entries: &[(PyTreeKey, PyTreeValue)],
) -> Result<Vec<(PyTreeKey, PyTreeValue)>, PyTreeError> {
    let mut sorted = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        let mut position = sorted.len();
        for (index, (other, _)) in sorted.iter().enumerate() {
            match key.compare(other) {
                Ok(Ordering::Less) => {
                    position = index;
                    break;
                }
                Ok(Ordering::Equal) => {
                    return Err(PyTreeError::with_cause(
                        PyTreeErrorClass::ValueError,
                        "Comparator raised exception while sorting pytree dictionary keys.",
                        PyTreeError::value(format!(
                            "duplicate pytree dictionary key {}",
                            key.repr()
                        )),
                    ));
                }
                Ok(Ordering::Greater) => {}
                Err(error) => {
                    return Err(PyTreeError::with_cause(
                        PyTreeErrorClass::ValueError,
                        "Comparator raised exception while sorting pytree dictionary keys.",
                        error,
                    ));
                }
            }
        }
        sorted.insert(position, (key.clone(), value.clone()));
    }
    Ok(sorted)
}
