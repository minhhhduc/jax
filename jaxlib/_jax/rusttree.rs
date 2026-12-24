//! Rust RustTree contract corresponding to upstream `jaxlib._jax.pytree`.
//!
//! Preserves the upstream C++ PyTree engine files unchanged while providing
//! the public descriptor/key contract to Rust callers under `RustTree` naming.

use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock};

use crate::mlir::NativeBoundaryError;

pub type RustTreeResult<T> = Result<T, NativeBoundaryError>;

#[allow(non_upper_case_globals)]
pub const version: u32 = 0;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum RustTreeValue {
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

impl RustTreeValue {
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
pub struct RustTreeRegistry(Arc<RegistryState>);

impl PartialEq for RustTreeRegistry {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for RustTreeRegistry {}

impl fmt::Debug for RustTreeRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RustTreeRegistry")
            .field("config", &self.0.config)
            .finish()
    }
}

impl RustTreeRegistry {
    pub fn new(config: RegistryConfig) -> Self {
        Self(Arc::new(RegistryState {
            config,
            custom_types: RwLock::new(BTreeMap::new()),
        }))
    }

    pub fn config(&self) -> RegistryConfig {
        self.0.config
    }

    pub fn register_node(&self, type_name: impl Into<String>, arity: usize) -> RustTreeResult<()> {
        let type_name = type_name.into();
        let mut types = self.0.custom_types.write().unwrap();
        if types.insert(type_name.clone(), arity).is_some() {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.rusttree.register_node",
                format!("Duplicate custom RustTreeDef type registration for {type_name}"),
            ));
        }
        Ok(())
    }

    pub fn register_dataclass_node(
        &self,
        type_name: impl Into<String>,
        data_fields: &[String],
        meta_fields: &[String],
    ) -> RustTreeResult<()> {
        self.register_node(type_name, data_fields.len() + meta_fields.len())
    }

    pub fn is_node(&self, value: &RustTreeValue) -> bool {
        match value {
            RustTreeValue::None => self.0.config.enable_none,
            RustTreeValue::Tuple(_) => self.0.config.enable_tuple,
            RustTreeValue::List(_) => self.0.config.enable_list,
            RustTreeValue::Dict(_) => self.0.config.enable_dict,
            RustTreeValue::Custom { type_name, .. } => {
                self.0.custom_types.read().unwrap().contains_key(type_name)
            }
            RustTreeValue::Leaf(_) => false,
        }
    }

    pub fn flatten(
        &self,
        tree: &RustTreeValue,
        leaf_predicate: Option<&dyn Fn(&RustTreeValue) -> bool>,
    ) -> RustTreeResult<(Vec<RustTreeValue>, RustTreeDef)> {
        let mut leaves = Vec::new();
        let mut nodes = Vec::new();
        self.flatten_inner(tree, leaf_predicate, &mut leaves, &mut nodes)?;
        Ok((leaves, RustTreeDef::new(nodes, self.clone())))
    }

    fn flatten_inner(
        &self,
        tree: &RustTreeValue,
        leaf_predicate: Option<&dyn Fn(&RustTreeValue) -> bool>,
        leaves: &mut Vec<RustTreeValue>,
        nodes: &mut Vec<Node>,
    ) -> RustTreeResult<()> {
        if leaf_predicate.is_some_and(|predicate| predicate(tree)) || !self.is_node(tree) {
            leaves.push(tree.clone());
            nodes.push(Node::leaf());
            return Ok(());
        }
        let start_nodes = nodes.len();
        let start_leaves = leaves.len();
        let (kind, children, aux_data) = match tree {
            RustTreeValue::None => (RustTreeNodeKind::None, Vec::new(), None),
            RustTreeValue::Tuple(children) => (RustTreeNodeKind::Tuple, children.clone(), None),
            RustTreeValue::List(children) => (RustTreeNodeKind::List, children.clone(), None),
            RustTreeValue::Dict(values) => (
                RustTreeNodeKind::Dict,
                values.values().cloned().collect(),
                Some(values.keys().cloned().collect()),
            ),
            RustTreeValue::Custom {
                type_name,
                children,
                aux_data,
            } => (
                RustTreeNodeKind::Custom(type_name.clone()),
                children.clone(),
                Some(vec![aux_data.clone()]),
            ),
            RustTreeValue::Leaf(_) => unreachable!("leaf handled above"),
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
        tree: &RustTreeValue,
    ) -> RustTreeResult<Option<(Vec<RustTreeValue>, Option<Vec<String>>)>> {
        if !self.is_node(tree) {
            return Ok(None);
        }
        let result = match tree {
            RustTreeValue::None => (Vec::new(), None),
            RustTreeValue::Tuple(children) | RustTreeValue::List(children) => (children.clone(), None),
            RustTreeValue::Dict(values) => (
                values.values().cloned().collect(),
                Some(values.keys().cloned().collect()),
            ),
            RustTreeValue::Custom {
                children, aux_data, ..
            } => (children.clone(), Some(vec![aux_data.clone()])),
            RustTreeValue::Leaf(_) => unreachable!("leaf handled above"),
        };
        Ok(Some(result))
    }

    pub fn flatten_one_level_with_keys(
        &self,
        tree: &RustTreeValue,
    ) -> RustTreeResult<Option<(Vec<(RustTreeKey, RustTreeValue)>, Option<Vec<String>>)>> {
        let Some((children, aux_data)) = self.flatten_one_level(tree)? else {
            return Ok(None);
        };
        let pairs = match tree {
            RustTreeValue::Tuple(_) | RustTreeValue::List(_) => children
                .into_iter()
                .enumerate()
                .map(|(idx, value)| (RustTreeKey::Sequence(SequenceKey::new(idx)), value))
                .collect(),
            RustTreeValue::Dict(values) => values
                .iter()
                .map(|(key, value)| (RustTreeKey::Dict(DictKey::new(key.clone())), value.clone()))
                .collect(),
            RustTreeValue::Custom { children, .. } => children
                .iter()
                .cloned()
                .enumerate()
                .map(|(idx, value)| {
                    (
                        RustTreeKey::FlattenedIndex(FlattenedIndexKey::new(idx)),
                        value,
                    )
                })
                .collect(),
            RustTreeValue::None | RustTreeValue::Leaf(_) => Vec::new(),
        };
        Ok(Some((pairs, aux_data)))
    }

    pub fn flatten_with_path(
        &self,
        tree: &RustTreeValue,
        leaf_predicate: Option<&dyn Fn(&[RustTreeKey], &RustTreeValue) -> bool>,
    ) -> RustTreeResult<(Vec<(Vec<RustTreeKey>, RustTreeValue)>, RustTreeDef)> {
        let mut leaves = Vec::new();
        let mut path = Vec::new();
        self.flatten_with_path_inner(tree, &mut path, leaf_predicate, &mut leaves)?;
        let (_, treedef) = self.flatten(tree, None)?;
        Ok((leaves, treedef))
    }

    fn flatten_with_path_inner(
        &self,
        tree: &RustTreeValue,
        path: &mut Vec<RustTreeKey>,
        leaf_predicate: Option<&dyn Fn(&[RustTreeKey], &RustTreeValue) -> bool>,
        leaves: &mut Vec<(Vec<RustTreeKey>, RustTreeValue)>,
    ) -> RustTreeResult<()> {
        if leaf_predicate.is_some_and(|predicate| predicate(path, tree)) || !self.is_node(tree) {
            leaves.push((path.clone(), tree.clone()));
            return Ok(());
        }
        match tree {
            RustTreeValue::None => {}
            RustTreeValue::Tuple(children) | RustTreeValue::List(children) => {
                for (idx, child) in children.iter().enumerate() {
                    path.push(RustTreeKey::Sequence(SequenceKey::new(idx)));
                    self.flatten_with_path_inner(child, path, leaf_predicate, leaves)?;
                    path.pop();
                }
            }
            RustTreeValue::Dict(values) => {
                for (key, child) in values {
                    path.push(RustTreeKey::Dict(DictKey::new(key.clone())));
                    self.flatten_with_path_inner(child, path, leaf_predicate, leaves)?;
                    path.pop();
                }
            }
            RustTreeValue::Custom { children, .. } => {
                for (idx, child) in children.iter().enumerate() {
                    path.push(RustTreeKey::FlattenedIndex(FlattenedIndexKey::new(idx)));
                    self.flatten_with_path_inner(child, path, leaf_predicate, leaves)?;
                    path.pop();
                }
            }
            RustTreeValue::Leaf(_) => unreachable!("leaf handled above"),
        }
        Ok(())
    }

    pub fn reduce(&self) -> &'static str {
        "jaxlib._jax.rusttree.RustTreeRegistry"
    }
}

static DEFAULT_REGISTRY: OnceLock<RustTreeRegistry> = OnceLock::new();

pub fn default_registry() -> RustTreeRegistry {
    DEFAULT_REGISTRY
        .get_or_init(|| RustTreeRegistry::new(RegistryConfig::default()))
        .clone()
}

pub fn treedef_tuple(registry: &RustTreeRegistry, treedefs: &[RustTreeDef]) -> RustTreeDef {
    RustTreeDef::tuple(registry, treedefs)
}

pub fn all_leaves(registry: &RustTreeRegistry, values: &[RustTreeValue]) -> bool {
    values.iter().all(|value| !registry.is_node(value))
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum RustTreeNodeKind {
    Leaf,
    None,
    Tuple,
    List,
    Dict,
    Custom(String),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Node {
    kind: RustTreeNodeKind,
    arity: usize,
    aux_data: Option<Vec<String>>,
    num_leaves: usize,
    num_nodes: usize,
}

impl Node {
    fn leaf() -> Self {
        Self {
            kind: RustTreeNodeKind::Leaf,
            arity: 0,
            aux_data: None,
            num_leaves: 1,
            num_nodes: 1,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RustTreeNodeData {
    pub type_name: String,
    pub aux_data: Option<String>,
}

#[derive(Clone, Eq, PartialEq)]
pub struct RustTreeDef {
    nodes: Arc<[Node]>,
    registry: RustTreeRegistry,
}

impl Hash for RustTreeDef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.nodes.hash(state);
    }
}

impl fmt::Debug for RustTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self}")
    }
}

impl fmt::Display for RustTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RustTreeDef({})", self.format_nodes(&self.nodes))
    }
}

impl RustTreeDef {
    fn new(nodes: Vec<Node>, registry: RustTreeRegistry) -> Self {
        Self {
            nodes: Arc::from(nodes),
            registry,
        }
    }

    fn format_nodes(&self, nodes: &[Node]) -> String {
        let Some(root) = nodes.last() else {
            return "*".to_owned();
        };
        if root.kind == RustTreeNodeKind::Leaf {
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
            RustTreeNodeKind::None => "None".to_owned(),
            RustTreeNodeKind::Tuple => format!("({})", child_text.join(", ")),
            RustTreeNodeKind::List => format!("[{}]", child_text.join(", ")),
            RustTreeNodeKind::Dict => {
                let keys = root.aux_data.as_deref().unwrap_or(&[]);
                let entries = keys
                    .iter()
                    .zip(child_text)
                    .map(|(key, child)| format!("{key:?}: {child}"))
                    .collect::<Vec<_>>();
                format!("{{{}}}", entries.join(", "))
            }
            RustTreeNodeKind::Custom(name) => {
                format!("CustomNode({name}[{}])", child_text.join(", "))
            }
            RustTreeNodeKind::Leaf => "*".to_owned(),
        }
    }

    pub fn registry(&self) -> &RustTreeRegistry {
        &self.registry
    }

    pub fn unflatten(&self, leaves: &[RustTreeValue]) -> RustTreeResult<RustTreeValue> {
        if leaves.len() != self.num_leaves() {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.rusttree.RustTreeDef.unflatten",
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
                RustTreeNodeKind::Leaf => stack.push(leaf_iter.next().unwrap().clone()),
                RustTreeNodeKind::None => stack.push(RustTreeValue::None),
                RustTreeNodeKind::Tuple
                | RustTreeNodeKind::List
                | RustTreeNodeKind::Custom(_)
                | RustTreeNodeKind::Dict => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    let value = match &node.kind {
                        RustTreeNodeKind::Tuple => RustTreeValue::Tuple(children),
                        RustTreeNodeKind::List => RustTreeValue::List(children),
                        RustTreeNodeKind::Dict => {
                            let keys = node.aux_data.clone().unwrap_or_default();
                            if keys.len() != children.len() {
                                return Err(NativeBoundaryError::invalid(
                                    "jaxlib._jax.rusttree.RustTreeDef.unflatten",
                                    "dict node key count does not match arity",
                                ));
                            }
                            RustTreeValue::Dict(keys.into_iter().zip(children).collect())
                        }
                        RustTreeNodeKind::Custom(name) => RustTreeValue::Custom {
                            type_name: name.clone(),
                            children,
                            aux_data: node
                                .aux_data
                                .as_ref()
                                .and_then(|values| values.first())
                                .cloned()
                                .unwrap_or_default(),
                        },
                        RustTreeNodeKind::Leaf | RustTreeNodeKind::None => unreachable!(),
                    };
                    stack.push(value);
                }
            }
        }
        Ok(stack.pop().unwrap_or(RustTreeValue::None))
    }

    pub fn flatten_up_to(&self, tree: &RustTreeValue) -> RustTreeResult<Vec<RustTreeValue>> {
        let (leaves, actual) = self.registry.flatten(tree, None)?;
        if actual != *self {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.rusttree.RustTreeDef.flatten_up_to",
                format!("RustTree structure mismatch: expected {self}, got {actual}"),
            ));
        }
        Ok(leaves)
    }

    pub fn compose(&self, inner: &RustTreeDef) -> RustTreeDef {
        let mut nodes = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == RustTreeNodeKind::Leaf {
                nodes.extend(inner.nodes.iter().cloned());
            } else {
                nodes.push(node.clone());
            }
        }
        RustTreeDef::new(nodes, self.registry.clone())
    }

    pub fn children(&self) -> Vec<RustTreeDef> {
        let Some(root) = self.nodes.last() else {
            return Vec::new();
        };
        let mut result = Vec::with_capacity(root.arity);
        let mut end = self.nodes.len() - 1;
        for _ in 0..root.arity {
            let child_len = self.nodes[end - 1].num_nodes;
            let start = end - child_len;
            result.push(RustTreeDef::new(
                self.nodes[start..end].to_vec(),
                self.registry.clone(),
            ));
            end = start;
        }
        result.reverse();
        result
    }

    pub fn tuple(registry: &RustTreeRegistry, treedefs: &[RustTreeDef]) -> Self {
        let mut nodes = Vec::new();
        let mut num_leaves = 0;
        for treedef in treedefs {
            nodes.extend(treedef.nodes.iter().cloned());
            num_leaves += treedef.num_leaves();
        }
        nodes.push(Node {
            kind: RustTreeNodeKind::Tuple,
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

    pub fn node_data(&self) -> Option<RustTreeNodeData> {
        let node = self.nodes.last()?;
        if node.kind == RustTreeNodeKind::Leaf {
            return None;
        }
        Some(RustTreeNodeData {
            type_name: match &node.kind {
                RustTreeNodeKind::None => "NoneType".to_owned(),
                RustTreeNodeKind::Tuple => "tuple".to_owned(),
                RustTreeNodeKind::List => "list".to_owned(),
                RustTreeNodeKind::Dict => "dict".to_owned(),
                RustTreeNodeKind::Custom(name) => name.clone(),
                RustTreeNodeKind::Leaf => unreachable!(),
            },
            aux_data: node
                .aux_data
                .as_ref()
                .and_then(|values| values.first())
                .cloned(),
        })
    }

    pub fn from_node_data_and_children(
        registry: &RustTreeRegistry,
        node_data: Option<RustTreeNodeData>,
        children: &[RustTreeDef],
    ) -> RustTreeResult<Self> {
        let Some(node_data) = node_data else {
            return Ok(Self::new(vec![Node::leaf()], registry.clone()));
        };
        let kind = match node_data.type_name.as_str() {
            "NoneType" => RustTreeNodeKind::None,
            "tuple" => RustTreeNodeKind::Tuple,
            "list" => RustTreeNodeKind::List,
            "dict" => RustTreeNodeKind::Dict,
            name => RustTreeNodeKind::Custom(name.to_owned()),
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

    pub fn serialize_using_proto(&self) -> RustTreeResult<Vec<u8>> {
        Err(NativeBoundaryError::unsupported(
            "jaxlib._jax.rusttree.RustTreeDef.serialize_using_proto",
        ))
    }

    pub fn deserialize_using_proto(_registry: &RustTreeRegistry, _data: &[u8]) -> RustTreeResult<Self> {
        Err(NativeBoundaryError::unsupported(
            "jaxlib._jax.rusttree.RustTreeDef.deserialize_using_proto",
        ))
    }

    pub fn walk<T, FN, FL>(&self, mut f_node: FN, mut f_leaf: FL, leaves: Vec<T>) -> RustTreeResult<T>
    where
        FN: FnMut(&RustTreeNodeKind, Option<&[String]>, Vec<T>) -> T,
        FL: FnMut(T) -> T,
    {
        if leaves.len() != self.num_leaves() {
            return Err(NativeBoundaryError::invalid(
                "jaxlib._jax.rusttree.RustTreeDef.walk",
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
            if node.kind == RustTreeNodeKind::Leaf {
                stack.push(f_leaf(leaf_iter.next().unwrap()));
            } else {
                let start = stack.len() - node.arity;
                let children = stack.split_off(start);
                stack.push(f_node(&node.kind, node.aux_data.as_deref(), children));
            }
        }
        stack.pop().ok_or_else(|| {
            NativeBoundaryError::invalid("jaxlib._jax.rusttree.RustTreeDef.walk", "empty RustTreeDef")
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
pub enum RustTreeKey {
    Sequence(SequenceKey),
    Dict(DictKey),
    GetAttr(GetAttrKey),
    FlattenedIndex(FlattenedIndexKey),
}

impl fmt::Display for RustTreeKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequence(key) => key.fmt(formatter),
            Self::Dict(key) => key.fmt(formatter),
            Self::GetAttr(key) => key.fmt(formatter),
            Self::FlattenedIndex(key) => key.fmt(formatter),
        }
    }
}
