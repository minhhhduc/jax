//! Rust contract for the generated `jaxlib._jax.pytree` declarations.
//!
//! The native implementation remains the upstream C++ PyTree engine. This
//! module keeps the public descriptor/key contract available to Rust callers.

use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock};

use crate::mlir::NativeBoundaryError;

pub type PyTreeResult<T> = Result<T, NativeBoundaryError>;

#[allow(non_upper_case_globals)]
pub const version: u32 = 0;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum PyTreeValue {
    None,
    Leaf(String),
    Tuple(Vec<Self>),
    List(Vec<Self>),
    Dict(BTreeMap<String, Self>),
    Custom {
        type_name: String,
        children: Vec<Self>,
        aux_data: String,
    },
}

impl PyTreeValue {
    pub fn leaf(value: impl Into<String>) -> Self {
        Self::Leaf(value.into())
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RegistryConfig {
    pub enable_none: bool,
    pub enable_tuple: bool,
    pub enable_namedtuple: bool,
    pub enable_list: bool,
    pub enable_dict: bool,
}

impl Default for RegistryConfig {
    fn default() -> Self {
        Self {
            enable_none: true,
            enable_tuple: true,
            enable_namedtuple: true,
            enable_list: true,
            enable_dict: true,
        }
    }
}

#[derive(Default)]
struct RegistryState {
    config: RegistryConfig,
    custom_types: RwLock<BTreeMap<String, usize>>,
}

#[derive(Clone)]
pub struct PyTreeRegistry(Arc<RegistryState>);

impl PartialEq for PyTreeRegistry {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for PyTreeRegistry {}

impl fmt::Debug for PyTreeRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PyTreeRegistry")
            .field("config", &self.0.config)
            .finish()
    }
}

impl PyTreeRegistry {
    pub fn new(config: RegistryConfig) -> Self {
        Self(Arc::new(RegistryState {
            config,
            custom_types: RwLock::new(BTreeMap::new()),
        }))
    }

    pub fn config(&self) -> RegistryConfig {
        self.0.config
    }

    pub fn register_node(&self, type_name: impl Into<String>, arity: usize) -> PyTreeResult<()> {
        let type_name = type_name.into();
        let mut types = self.0.custom_types.write().unwrap();
        if types.insert(type_name.clone(), arity).is_some() {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.pytree.register_node",
                format!("Duplicate custom PyTreeDef type registration for {type_name}"),
            ));
        }
        Ok(())
    }

    pub fn register_dataclass_node(
        &self,
        type_name: impl Into<String>,
        data_fields: &[String],
        meta_fields: &[String],
    ) -> PyTreeResult<()> {
        self.register_node(type_name, data_fields.len() + meta_fields.len())
    }

    pub fn is_node(&self, value: &PyTreeValue) -> bool {
        match value {
            PyTreeValue::None => self.0.config.enable_none,
            PyTreeValue::Tuple(_) => self.0.config.enable_tuple,
            PyTreeValue::List(_) => self.0.config.enable_list,
            PyTreeValue::Dict(_) => self.0.config.enable_dict,
            PyTreeValue::Custom { type_name, .. } => {
                self.0.custom_types.read().unwrap().contains_key(type_name)
            }
            PyTreeValue::Leaf(_) => false,
        }
    }

    pub fn flatten(
        &self,
        tree: &PyTreeValue,
        leaf_predicate: Option<&dyn Fn(&PyTreeValue) -> bool>,
    ) -> PyTreeResult<(Vec<PyTreeValue>, PyTreeDef)> {
        let mut leaves = Vec::new();
        let mut nodes = Vec::new();
        self.flatten_inner(tree, leaf_predicate, &mut leaves, &mut nodes)?;
        Ok((leaves, PyTreeDef::new(nodes, self.clone())))
    }

    fn flatten_inner(
        &self,
        tree: &PyTreeValue,
        leaf_predicate: Option<&dyn Fn(&PyTreeValue) -> bool>,
        leaves: &mut Vec<PyTreeValue>,
        nodes: &mut Vec<Node>,
    ) -> PyTreeResult<()> {
        if leaf_predicate.is_some_and(|predicate| predicate(tree)) || !self.is_node(tree) {
            leaves.push(tree.clone());
            nodes.push(Node::leaf());
            return Ok(());
        }
        let start_nodes = nodes.len();
        let start_leaves = leaves.len();
        let (kind, children, aux_data) = match tree {
            PyTreeValue::None => (PyTreeNodeKind::None, Vec::new(), None),
            PyTreeValue::Tuple(children) => (PyTreeNodeKind::Tuple, children.clone(), None),
            PyTreeValue::List(children) => (PyTreeNodeKind::List, children.clone(), None),
            PyTreeValue::Dict(values) => (
                PyTreeNodeKind::Dict,
                values.values().cloned().collect(),
                Some(values.keys().cloned().collect()),
            ),
            PyTreeValue::Custom {
                type_name,
                children,
                aux_data,
            } => (
                PyTreeNodeKind::Custom(type_name.clone()),
                children.clone(),
                Some(vec![aux_data.clone()]),
            ),
            PyTreeValue::Leaf(_) => unreachable!("leaf handled above"),
        };
        for child in &children {
            self.flatten_inner(child, leaf_predicate, leaves, nodes)?;
        }
        nodes.push(Node {
            kind,
            arity: children.len(),
            aux_data,
            num_leaves: leaves.len() - start_leaves,
            num_nodes: nodes.len() - start_nodes + 1,
        });
        Ok(())
    }

    pub fn flatten_one_level(
        &self,
        tree: &PyTreeValue,
    ) -> PyTreeResult<Option<(Vec<PyTreeValue>, Option<Vec<String>>)>> {
        if !self.is_node(tree) {
            return Ok(None);
        }
        let result = match tree {
            PyTreeValue::None => (Vec::new(), None),
            PyTreeValue::Tuple(children) | PyTreeValue::List(children) => (children.clone(), None),
            PyTreeValue::Dict(values) => (
                values.values().cloned().collect(),
                Some(values.keys().cloned().collect()),
            ),
            PyTreeValue::Custom {
                children, aux_data, ..
            } => (children.clone(), Some(vec![aux_data.clone()])),
            PyTreeValue::Leaf(_) => unreachable!("leaf handled above"),
        };
        Ok(Some(result))
    }

    pub fn flatten_one_level_with_keys(
        &self,
        tree: &PyTreeValue,
    ) -> PyTreeResult<Option<(Vec<(PyTreeKey, PyTreeValue)>, Option<Vec<String>>)>> {
        let Some((children, aux_data)) = self.flatten_one_level(tree)? else {
            return Ok(None);
        };
        let pairs = match tree {
            PyTreeValue::Tuple(_) | PyTreeValue::List(_) => children
                .into_iter()
                .enumerate()
                .map(|(idx, value)| (PyTreeKey::Sequence(SequenceKey::new(idx)), value))
                .collect(),
            PyTreeValue::Dict(values) => values
                .iter()
                .map(|(key, value)| (PyTreeKey::Dict(DictKey::new(key.clone())), value.clone()))
                .collect(),
            PyTreeValue::Custom { children, .. } => children
                .iter()
                .cloned()
                .enumerate()
                .map(|(idx, value)| {
                    (
                        PyTreeKey::FlattenedIndex(FlattenedIndexKey::new(idx)),
                        value,
                    )
                })
                .collect(),
            PyTreeValue::None | PyTreeValue::Leaf(_) => Vec::new(),
        };
        Ok(Some((pairs, aux_data)))
    }

    pub fn flatten_with_path(
        &self,
        tree: &PyTreeValue,
        leaf_predicate: Option<&dyn Fn(&[PyTreeKey], &PyTreeValue) -> bool>,
    ) -> PyTreeResult<(Vec<(Vec<PyTreeKey>, PyTreeValue)>, PyTreeDef)> {
        let mut leaves = Vec::new();
        let mut path = Vec::new();
        self.flatten_with_path_inner(tree, &mut path, leaf_predicate, &mut leaves)?;
        let (_, treedef) = self.flatten(tree, None)?;
        Ok((leaves, treedef))
    }

    fn flatten_with_path_inner(
        &self,
        tree: &PyTreeValue,
        path: &mut Vec<PyTreeKey>,
        leaf_predicate: Option<&dyn Fn(&[PyTreeKey], &PyTreeValue) -> bool>,
        leaves: &mut Vec<(Vec<PyTreeKey>, PyTreeValue)>,
    ) -> PyTreeResult<()> {
        if leaf_predicate.is_some_and(|predicate| predicate(path, tree)) || !self.is_node(tree) {
            leaves.push((path.clone(), tree.clone()));
            return Ok(());
        }
        match tree {
            PyTreeValue::None => {}
            PyTreeValue::Tuple(children) | PyTreeValue::List(children) => {
                for (idx, child) in children.iter().enumerate() {
                    path.push(PyTreeKey::Sequence(SequenceKey::new(idx)));
                    self.flatten_with_path_inner(child, path, leaf_predicate, leaves)?;
                    path.pop();
                }
            }
            PyTreeValue::Dict(values) => {
                for (key, child) in values {
                    path.push(PyTreeKey::Dict(DictKey::new(key.clone())));
                    self.flatten_with_path_inner(child, path, leaf_predicate, leaves)?;
                    path.pop();
                }
            }
            PyTreeValue::Custom { children, .. } => {
                for (idx, child) in children.iter().enumerate() {
                    path.push(PyTreeKey::FlattenedIndex(FlattenedIndexKey::new(idx)));
                    self.flatten_with_path_inner(child, path, leaf_predicate, leaves)?;
                    path.pop();
                }
            }
            PyTreeValue::Leaf(_) => unreachable!("leaf handled above"),
        }
        Ok(())
    }

    pub fn reduce(&self) -> &'static str {
        "jaxlib._jax.pytree.PyTreeRegistry"
    }
}

static DEFAULT_REGISTRY: OnceLock<PyTreeRegistry> = OnceLock::new();

pub fn default_registry() -> PyTreeRegistry {
    DEFAULT_REGISTRY
        .get_or_init(|| PyTreeRegistry::new(RegistryConfig::default()))
        .clone()
}

pub fn treedef_tuple(registry: &PyTreeRegistry, treedefs: &[PyTreeDef]) -> PyTreeDef {
    PyTreeDef::tuple(registry, treedefs)
}

pub fn all_leaves(registry: &PyTreeRegistry, values: &[PyTreeValue]) -> bool {
    values.iter().all(|value| !registry.is_node(value))
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum PyTreeNodeKind {
    Leaf,
    None,
    Tuple,
    List,
    Dict,
    Custom(String),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Node {
    kind: PyTreeNodeKind,
    arity: usize,
    aux_data: Option<Vec<String>>,
    num_leaves: usize,
    num_nodes: usize,
}

impl Node {
    fn leaf() -> Self {
        Self {
            kind: PyTreeNodeKind::Leaf,
            arity: 0,
            aux_data: None,
            num_leaves: 1,
            num_nodes: 1,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PyTreeNodeData {
    pub type_name: String,
    pub aux_data: Option<String>,
}

#[derive(Clone, Eq, PartialEq)]
pub struct PyTreeDef {
    nodes: Arc<[Node]>,
    registry: PyTreeRegistry,
}

impl Hash for PyTreeDef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.nodes.hash(state);
    }
}

impl fmt::Debug for PyTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self}")
    }
}

impl fmt::Display for PyTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "PyTreeDef({})", self.format_nodes(&self.nodes))
    }
}

impl PyTreeDef {
    fn new(nodes: Vec<Node>, registry: PyTreeRegistry) -> Self {
        Self {
            nodes: Arc::from(nodes),
            registry,
        }
    }

    fn format_nodes(&self, nodes: &[Node]) -> String {
        let Some(root) = nodes.last() else {
            return "*".to_owned();
        };
        if root.kind == PyTreeNodeKind::Leaf {
            return "*".to_owned();
        }
        let mut child_text = Vec::with_capacity(root.arity);
        let mut end = nodes.len() - 1;
        for _ in 0..root.arity {
            let child_len = nodes[end - 1].num_nodes;
            let start = end - child_len;
            child_text.push(self.format_nodes(&nodes[start..end]));
            end = start;
        }
        child_text.reverse();
        match &root.kind {
            PyTreeNodeKind::None => "None".to_owned(),
            PyTreeNodeKind::Tuple => format!("({})", child_text.join(", ")),
            PyTreeNodeKind::List => format!("[{}]", child_text.join(", ")),
            PyTreeNodeKind::Dict => {
                let keys = root.aux_data.as_deref().unwrap_or(&[]);
                let entries = keys
                    .iter()
                    .zip(child_text)
                    .map(|(key, child)| format!("{key:?}: {child}"))
                    .collect::<Vec<_>>();
                format!("{{{}}}", entries.join(", "))
            }
            PyTreeNodeKind::Custom(name) => {
                format!("CustomNode({name}[{}])", child_text.join(", "))
            }
            PyTreeNodeKind::Leaf => "*".to_owned(),
        }
    }

    pub fn registry(&self) -> &PyTreeRegistry {
        &self.registry
    }

    pub fn unflatten(&self, leaves: &[PyTreeValue]) -> PyTreeResult<PyTreeValue> {
        if leaves.len() != self.num_leaves() {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.pytree.PyTreeDef.unflatten",
                format!(
                    "Expected {} leaves when unflattening, got {}",
                    self.num_leaves(),
                    leaves.len()
                ),
            ));
        }
        let mut leaf_iter = leaves.iter();
        let mut stack = Vec::new();
        for node in self.nodes.iter() {
            match &node.kind {
                PyTreeNodeKind::Leaf => stack.push(leaf_iter.next().unwrap().clone()),
                PyTreeNodeKind::None => stack.push(PyTreeValue::None),
                PyTreeNodeKind::Tuple
                | PyTreeNodeKind::List
                | PyTreeNodeKind::Custom(_)
                | PyTreeNodeKind::Dict => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    let value = match &node.kind {
                        PyTreeNodeKind::Tuple => PyTreeValue::Tuple(children),
                        PyTreeNodeKind::List => PyTreeValue::List(children),
                        PyTreeNodeKind::Dict => {
                            let keys = node.aux_data.clone().unwrap_or_default();
                            if keys.len() != children.len() {
                                return Err(NativeBoundaryError::invalid(
                                    "jaxlib._jax.pytree.PyTreeDef.unflatten",
                                    "dict node key count does not match arity",
                                ));
                            }
                            PyTreeValue::Dict(keys.into_iter().zip(children).collect())
                        }
                        PyTreeNodeKind::Custom(name) => PyTreeValue::Custom {
                            type_name: name.clone(),
                            children,
                            aux_data: node
                                .aux_data
                                .as_ref()
                                .and_then(|values| values.first())
                                .cloned()
                                .unwrap_or_default(),
                        },
                        PyTreeNodeKind::Leaf | PyTreeNodeKind::None => unreachable!(),
                    };
                    stack.push(value);
                }
            }
        }
        Ok(stack.pop().unwrap_or(PyTreeValue::None))
    }

    pub fn flatten_up_to(&self, tree: &PyTreeValue) -> PyTreeResult<Vec<PyTreeValue>> {
        let (leaves, actual) = self.registry.flatten(tree, None)?;
        if actual != *self {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.pytree.PyTreeDef.flatten_up_to",
                format!("PyTree structure mismatch: expected {self}, got {actual}"),
            ));
        }
        Ok(leaves)
    }

    pub fn compose(&self, inner: &PyTreeDef) -> PyTreeDef {
        let mut nodes = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == PyTreeNodeKind::Leaf {
                nodes.extend(inner.nodes.iter().cloned());
            } else {
                nodes.push(node.clone());
            }
        }
        PyTreeDef::new(nodes, self.registry.clone())
    }

    pub fn children(&self) -> Vec<PyTreeDef> {
        let Some(root) = self.nodes.last() else {
            return Vec::new();
        };
        let mut result = Vec::with_capacity(root.arity);
        let mut end = self.nodes.len() - 1;
        for _ in 0..root.arity {
            let child_len = self.nodes[end - 1].num_nodes;
            let start = end - child_len;
            result.push(PyTreeDef::new(
                self.nodes[start..end].to_vec(),
                self.registry.clone(),
            ));
            end = start;
        }
        result.reverse();
        result
    }

    pub fn tuple(registry: &PyTreeRegistry, treedefs: &[PyTreeDef]) -> Self {
        let mut nodes = Vec::new();
        let mut num_leaves = 0;
        for treedef in treedefs {
            nodes.extend(treedef.nodes.iter().cloned());
            num_leaves += treedef.num_leaves();
        }
        nodes.push(Node {
            kind: PyTreeNodeKind::Tuple,
            arity: treedefs.len(),
            aux_data: None,
            num_leaves,
            num_nodes: nodes.len() + 1,
        });
        Self::new(nodes, registry.clone())
    }

    pub fn num_leaves(&self) -> usize {
        self.nodes.last().map_or(0, |node| node.num_leaves)
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn node_data(&self) -> Option<PyTreeNodeData> {
        let node = self.nodes.last()?;
        if node.kind == PyTreeNodeKind::Leaf {
            return None;
        }
        Some(PyTreeNodeData {
            type_name: match &node.kind {
                PyTreeNodeKind::None => "NoneType".to_owned(),
                PyTreeNodeKind::Tuple => "tuple".to_owned(),
                PyTreeNodeKind::List => "list".to_owned(),
                PyTreeNodeKind::Dict => "dict".to_owned(),
                PyTreeNodeKind::Custom(name) => name.clone(),
                PyTreeNodeKind::Leaf => unreachable!(),
            },
            aux_data: node
                .aux_data
                .as_ref()
                .and_then(|values| values.first())
                .cloned(),
        })
    }

    pub fn from_node_data_and_children(
        registry: &PyTreeRegistry,
        node_data: Option<PyTreeNodeData>,
        children: &[PyTreeDef],
    ) -> PyTreeResult<Self> {
        let Some(node_data) = node_data else {
            return Ok(Self::new(vec![Node::leaf()], registry.clone()));
        };
        let kind = match node_data.type_name.as_str() {
            "NoneType" => PyTreeNodeKind::None,
            "tuple" => PyTreeNodeKind::Tuple,
            "list" => PyTreeNodeKind::List,
            "dict" => PyTreeNodeKind::Dict,
            name => PyTreeNodeKind::Custom(name.to_owned()),
        };
        let num_leaves = children.iter().map(Self::num_leaves).sum();
        let mut nodes = Vec::new();
        for child in children {
            nodes.extend(child.nodes.iter().cloned());
        }
        nodes.push(Node {
            kind,
            arity: children.len(),
            aux_data: node_data.aux_data.map(|data| vec![data]),
            num_leaves,
            num_nodes: nodes.len() + 1,
        });
        Ok(Self::new(nodes, registry.clone()))
    }

    pub fn serialize_using_proto(&self) -> PyTreeResult<Vec<u8>> {
        Err(NativeBoundaryError::unsupported(
            "jaxlib._jax.pytree.PyTreeDef.serialize_using_proto",
        ))
    }

    pub fn deserialize_using_proto(_registry: &PyTreeRegistry, _data: &[u8]) -> PyTreeResult<Self> {
        Err(NativeBoundaryError::unsupported(
            "jaxlib._jax.pytree.PyTreeDef.deserialize_using_proto",
        ))
    }

    pub fn walk<T, FN, FL>(&self, mut f_node: FN, mut f_leaf: FL, leaves: Vec<T>) -> PyTreeResult<T>
    where
        FN: FnMut(&PyTreeNodeKind, Option<&[String]>, Vec<T>) -> T,
        FL: FnMut(T) -> T,
    {
        if leaves.len() != self.num_leaves() {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.pytree.PyTreeDef.walk",
                format!(
                    "Expected {} leaves for walk, got {}",
                    self.num_leaves(),
                    leaves.len()
                ),
            ));
        }
        let mut leaf_iter = leaves.into_iter();
        let mut stack = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == PyTreeNodeKind::Leaf {
                stack.push(f_leaf(leaf_iter.next().unwrap()));
            } else {
                let start = stack.len() - node.arity;
                let children = stack.split_off(start);
                stack.push(f_node(&node.kind, node.aux_data.as_deref(), children));
            }
        }
        stack.pop().ok_or_else(|| {
            NativeBoundaryError::invalid("jaxlib._jax.pytree.PyTreeDef.walk", "empty PyTreeDef")
        })
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SequenceKey {
    idx: usize,
}

impl SequenceKey {
    pub const fn new(idx: usize) -> Self {
        Self { idx }
    }
    pub const fn idx(&self) -> usize {
        self.idx
    }
}

impl fmt::Display for SequenceKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}]", self.idx)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DictKey {
    key: String,
}

impl DictKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self { key: key.into() }
    }
    pub fn key(&self) -> &str {
        &self.key
    }
}

impl fmt::Display for DictKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "['{}']", self.key.replace('\'', "\\'"))
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct GetAttrKey {
    name: String,
}

impl GetAttrKey {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for GetAttrKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, ".{}", self.name)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct FlattenedIndexKey {
    key: usize,
}

impl FlattenedIndexKey {
    pub const fn new(key: usize) -> Self {
        Self { key }
    }
    pub const fn key(&self) -> usize {
        self.key
    }
}

impl fmt::Display for FlattenedIndexKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[<flat index {}>]", self.key)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum PyTreeKey {
    Sequence(SequenceKey),
    Dict(DictKey),
    GetAttr(GetAttrKey),
    FlattenedIndex(FlattenedIndexKey),
}

impl fmt::Display for PyTreeKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequence(key) => key.fmt(formatter),
            Self::Dict(key) => key.fmt(formatter),
            Self::GetAttr(key) => key.fmt(formatter),
            Self::FlattenedIndex(key) => key.fmt(formatter),
        }
    }
}
