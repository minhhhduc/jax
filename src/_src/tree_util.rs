//! Rust RustTree layer from `jax._src.tree_util` (R-23).
//!
//! Preserves baseline registry semantics, post-order `RustTreeDef` identity,
//! key-path traversal, flatten/unflatten, and error behavior without a Python
//! runtime while keeping upstream C++ RustTree sources untouched.

use std::any::{Any, TypeId};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use indexmap::IndexMap;

use super::core::{CoreIrValue, JaxprTuple, SourceError, SourceErrorClass};
use super::custom_api_util::ClassToken;
use super::deprecations::python_repr;
use super::linear_util::KeyPathProvider;
pub use jax_macros::{
    register_dataclass, register_pytree_node_class, register_pytree_with_keys_class,
};

pub type Leaf = CoreIrValue;
pub type RustTree = CoreIrValue;
pub type RustTreeValue = CoreIrValue;

pub type PlainFlattenMethod<T> = fn(&T) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError>;

/// Built-in None node wrapper (`Arc::new(())` is also recognized as None).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct RustTreeNone;

/// Built-in tuple node wrapper (`JaxprTuple` is also recognized as a tuple).
#[derive(Clone, Debug, Default)]
pub struct RustTreeTuple(pub Vec<RustTreeValue>);

/// Built-in list node wrapper (`Vec<RustTreeValue>` is also recognized as a list).
#[derive(Clone, Debug, Default)]
pub struct RustTreeList(pub Vec<RustTreeValue>);

/// Built-in dict node wrapper (`IndexMap<String, RustTreeValue>` is also recognized
/// and flattened in sorted key order).
#[derive(Clone, Debug, Default)]
pub struct RustTreeDict(pub BTreeMap<String, RustTreeValue>);

/// Helper returning a canonical `RustTreeNone` value.
pub fn pytree_none() -> RustTreeValue {
    Arc::new(RustTreeNone)
}

/// Hashable/Eq auxiliary metadata interface stored on `RustTreeDef` nodes.
pub trait RustTreeAux: Any + Send + Sync + fmt::Debug {
    fn aux_eq(&self, other: &dyn RustTreeAux) -> bool;
    fn aux_hash(&self) -> u64;
    fn aux_repr(&self) -> String;
}

#[derive(Debug)]
struct TypedAux<T>(T);

impl<T> RustTreeAux for TypedAux<T>
where
    T: Eq + Hash + fmt::Debug + Send + Sync + 'static,
{
    fn aux_eq(&self, other: &dyn RustTreeAux) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.0 == other.0)
    }

    fn aux_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        TypeId::of::<T>().hash(&mut hasher);
        self.0.hash(&mut hasher);
        hasher.finish()
    }

    fn aux_repr(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Shared, hashable, equality-comparable auxiliary metadata handle.
#[derive(Clone)]
pub struct RustTreeAuxValue(Arc<dyn RustTreeAux>);

impl RustTreeAuxValue {
    pub fn none() -> Self {
        Self::new(())
    }

    pub fn new<T>(value: T) -> Self
    where
        T: Eq + Hash + fmt::Debug + Send + Sync + 'static,
    {
        Self(Arc::new(TypedAux(value)))
    }

    pub fn from_arc(inner: Arc<dyn RustTreeAux>) -> Self {
        Self(inner)
    }

    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        (&*self.0 as &dyn Any)
            .downcast_ref::<TypedAux<T>>()
            .map(|wrapped| &wrapped.0)
    }

    pub fn repr_str(&self) -> String {
        self.0.aux_repr()
    }
}

impl PartialEq for RustTreeAuxValue {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.aux_eq(&*other.0)
    }
}

impl Eq for RustTreeAuxValue {}

impl Hash for RustTreeAuxValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.aux_hash().hash(state);
    }
}

impl fmt::Debug for RustTreeAuxValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0.aux_repr())
    }
}

impl fmt::Display for RustTreeAuxValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0.aux_repr())
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SequenceKey {
    pub idx: usize,
}

impl fmt::Display for SequenceKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}]", self.idx)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DictKey {
    pub key: String,
}

impl fmt::Display for DictKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}]", python_repr(&self.key))
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct GetAttrKey {
    pub name: String,
}

impl fmt::Display for GetAttrKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, ".{}", self.name)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct FlattenedIndexKey {
    pub key: usize,
}

impl fmt::Display for FlattenedIndexKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[<flat index {}>]", self.key)
    }
}

/// Key entry identifying a child edge in a RustTree key path.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum KeyEntry {
    Sequence(SequenceKey),
    Dict(DictKey),
    GetAttr(GetAttrKey),
    FlattenedIndex(FlattenedIndexKey),
    Custom(String),
}

impl KeyEntry {
    pub fn simple_str(&self) -> String {
        match self {
            Self::Sequence(k) => k.idx.to_string(),
            Self::Dict(k) => k.key.clone(),
            Self::GetAttr(k) => k.name.clone(),
            Self::FlattenedIndex(k) => k.key.to_string(),
            Self::Custom(s) => s.clone(),
        }
    }
}

impl fmt::Display for KeyEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequence(k) => k.fmt(formatter),
            Self::Dict(k) => k.fmt(formatter),
            Self::GetAttr(k) => k.fmt(formatter),
            Self::FlattenedIndex(k) => k.fmt(formatter),
            Self::Custom(s) => formatter.write_str(s),
        }
    }
}

pub type KeyPath = Vec<KeyEntry>;
pub type KeyLeafPair = (KeyEntry, RustTreeValue);
pub type IsLeafWithPathFn<'a> = &'a dyn Fn(&[KeyEntry], &RustTreeValue) -> bool;

/// Typed Rust equivalent of a source pytree node class.
pub trait RustTreeNodeClass: Any + Send + Sync + 'static {
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError>;

    fn tree_unflatten(
        aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError>
    where
        Self: Sized;
}

/// Static dataclass field information used when explicit data/meta lists are omitted.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RustTreeDataclassField {
    pub name: &'static str,
    pub init: bool,
    pub static_: bool,
}

impl RustTreeDataclassField {
    pub const fn new(name: &'static str, init: bool, static_: bool) -> Self {
        Self {
            name,
            init,
            static_,
        }
    }
}

/// Inventory metadata emitted by the shared `dataclass` attribute.
///
/// The registration attribute can consume this concrete type metadata even when
/// the two attributes are stacked and no hand-written descriptor copy exists.
pub struct RustTreeDataclassMetadataRegistration {
    type_id: fn() -> TypeId,
    fields: fn() -> &'static [RustTreeDataclassField],
}

impl RustTreeDataclassMetadataRegistration {
    pub const fn new(
        type_id: fn() -> TypeId,
        fields: fn() -> &'static [RustTreeDataclassField],
    ) -> Self {
        Self { type_id, fields }
    }

    fn matches<T: 'static>(&self) -> bool {
        (self.type_id)() == TypeId::of::<T>()
    }

    fn fields(&self) -> &'static [RustTreeDataclassField] {
        (self.fields)()
    }
}

inventory::collect!(RustTreeDataclassMetadataRegistration);

/// A typed value returned by a dataclass field getter.
pub enum RustTreeDataclassFieldValue {
    Data(RustTreeValue),
    Meta(RustTreeAuxValue),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RustTreeDataclassAux {
    pub meta: Vec<(String, RustTreeAuxValue)>,
}

/// Typed metadata and named-field access contract for `register_dataclass`.
pub trait RustTreeDataclass: Any + Send + Sync + 'static {
    /// Explicit lists supplied to `register_dataclass`, when present.
    const DATA_FIELDS: Option<&'static [&'static str]> = None;
    const META_FIELDS: Option<&'static [&'static str]> = None;
    /// Static dataclass descriptors used to infer omitted lists.
    const DATACLASS_FIELDS: Option<&'static [RustTreeDataclassField]> = None;
    const DROP_FIELDS: &'static [&'static str] = &[];

    fn dataclass_get_field(&self, name: &str) -> Result<RustTreeDataclassFieldValue, SourceError>;

    fn dataclass_construct(
        fields: Vec<(String, RustTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError>
    where
        Self: Sized;
}
/// Typed Rust equivalent of a source keyed pytree node class.
///
/// `tree_flatten` returns `None` when the class has no plain flatten method;
/// registration then derives the plain children from keyed pairs, matching the
/// source optional-method selection.
pub trait RustTreeWithKeysClass: Any + Send + Sync + 'static {
    fn tree_flatten_with_keys(&self) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError>;

    /// Class-level plain flatten method selected once at registration.
    const PLAIN_TREE_FLATTEN: Option<PlainFlattenMethod<Self>> = None;
    /// Plain flatten implementation used when [`Self::PLAIN_TREE_FLATTEN`]
    /// returns `Some`. Implementations with no plain method need not override it.
    fn tree_flatten(&self) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
        Err(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "plain RustTree flatten method is not registered",
        ))
    }

    fn tree_unflatten(
        aux_data: &RustTreeAuxValue,
        children: Vec<RustTreeValue>,
    ) -> Result<Self, SourceError>
    where
        Self: Sized;
}
/// Source `keystr`: pretty-print a key path.
pub fn keystr(keys: &[KeyEntry], simple: bool, separator: &str) -> String {
    keys.iter()
        .map(|key| {
            if simple {
                key.simple_str()
            } else {
                key.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(separator)
}

pub type FlattenFn = Arc<
    dyn Fn(&RustTreeValue) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> + Send + Sync,
>;
pub type FlattenWithKeysFn = Arc<
    dyn Fn(&RustTreeValue) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError> + Send + Sync,
>;
pub type UnflattenFn = Arc<
    dyn Fn(&RustTreeAuxValue, Vec<RustTreeValue>) -> Result<RustTreeValue, SourceError> + Send + Sync,
>;

pub type DataclassMetaFn =
    Arc<dyn Fn(&RustTreeValue) -> Result<RustTreeAuxValue, SourceError> + Send + Sync>;

pub type DataclassDataFn =
    Arc<dyn Fn(&RustTreeValue, usize) -> Result<RustTreeValue, SourceError> + Send + Sync>;

#[derive(Clone)]
struct CustomNodeRegistration {
    type_name: String,
    flatten: FlattenFn,
    flatten_full: Option<FlattenFn>,
    flatten_with_keys: Option<FlattenWithKeysFn>,
    dataclass_meta: Option<DataclassMetaFn>,
    dataclass_data: Option<DataclassDataFn>,
    dataclass_data_fields: Option<Arc<[String]>>,
    dataclass_data_count: usize,
    unflatten: UnflattenFn,
    dataclass: bool,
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

struct RustTreeRegistryInner {
    config: RegistryConfig,
    custom: RwLock<HashMap<TypeId, CustomNodeRegistration>>,
}

/// Registry of built-in and custom RustTree node types.
#[derive(Clone)]
pub struct RustTreeRegistry(Arc<RustTreeRegistryInner>);

impl PartialEq for RustTreeRegistry {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for RustTreeRegistry {}

static DEFAULT_REGISTRY: LazyLock<RustTreeRegistry> =
    LazyLock::new(|| RustTreeRegistry::new(RegistryConfig::default()));

static NONE_LEAF_REGISTRY: LazyLock<RustTreeRegistry> = LazyLock::new(|| {
    RustTreeRegistry::new(RegistryConfig {
        enable_none: false,
        ..RegistryConfig::default()
    })
});

static DISPATCH_REGISTRY: LazyLock<RustTreeRegistry> =
    LazyLock::new(|| RustTreeRegistry::new(RegistryConfig::default()));

static TRACING_REGISTRY: LazyLock<RustTreeRegistry> =
    LazyLock::new(|| RustTreeRegistry::new(RegistryConfig::default()));

pub fn default_registry() -> &'static RustTreeRegistry {
    &DEFAULT_REGISTRY
}

pub fn none_leaf_registry() -> &'static RustTreeRegistry {
    &NONE_LEAF_REGISTRY
}

pub fn dispatch_registry() -> &'static RustTreeRegistry {
    &DISPATCH_REGISTRY
}

pub fn tracing_registry() -> &'static RustTreeRegistry {
    &TRACING_REGISTRY
}

fn all_registries() -> [&'static RustTreeRegistry; 4] {
    [
        default_registry(),
        none_leaf_registry(),
        dispatch_registry(),
        tracing_registry(),
    ]
}

static RUSTTREE_REGISTRATION_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
/// Inventory entry emitted by the RustTree class-registration attributes.
pub struct RustTreeClassRegistration {
    register: fn() -> Result<(), SourceError>,
}

impl RustTreeClassRegistration {
    pub const fn new(register: fn() -> Result<(), SourceError>) -> Self {
        Self { register }
    }
}

inventory::collect!(RustTreeClassRegistration);

static RUSTTREE_CLASS_REGISTRATIONS: OnceLock<Result<(), (SourceErrorClass, String)>> =
    OnceLock::new();

thread_local! {
    static RUSTTREE_REGISTERING_CLASSES: Cell<bool> = const { Cell::new(false) };
}

fn ensure_pytree_class_registrations() -> Result<(), SourceError> {
    if RUSTTREE_REGISTERING_CLASSES.with(Cell::get) {
        return Ok(());
    }
    RUSTTREE_REGISTERING_CLASSES.with(|active| active.set(true));
    let result = RUSTTREE_CLASS_REGISTRATIONS.get_or_init(|| {
        for registration in inventory::iter::<RustTreeClassRegistration> {
            if let Err(error) = (registration.register)() {
                return Err((error.class, error.message));
            }
        }
        Ok(())
    });
    RUSTTREE_REGISTERING_CLASSES.with(|active| active.set(false));
    match result {
        Ok(()) => Ok(()),
        Err((class, message)) => Err(SourceError::new(*class, message.clone())),
    }
}
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum RustTreeNodeKind {
    Leaf,
    None,
    Tuple,
    List,
    Dict,
    Custom(TypeId),
    Dataclass(TypeId),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RustTreeNodeSpec {
    pub kind: RustTreeNodeKind,
    pub arity: usize,
    pub num_leaves: usize,
    pub num_nodes: usize,
    pub aux_data: RustTreeAuxValue,
    pub custom_name: Option<String>,
}

type FlattenedLevel = (
    RustTreeNodeKind,
    Option<String>,
    Vec<KeyLeafPair>,
    RustTreeAuxValue,
);

fn is_leaf_default(_: &[KeyEntry], _: &RustTreeValue) -> bool {
    false
}

impl RustTreeRegistry {
    pub fn new(config: RegistryConfig) -> Self {
        Self(Arc::new(RustTreeRegistryInner {
            config,
            custom: RwLock::new(HashMap::new()),
        }))
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn config(&self) -> RegistryConfig {
        self.0.config
    }

    pub fn is_node(&self, type_id: TypeId) -> bool {
        if self.0.config.enable_none
            && (type_id == TypeId::of::<RustTreeNone>() || type_id == TypeId::of::<()>())
        {
            return true;
        }
        if self.0.config.enable_tuple
            && (type_id == TypeId::of::<RustTreeTuple>() || type_id == TypeId::of::<JaxprTuple>())
        {
            return true;
        }
        if self.0.config.enable_list
            && (type_id == TypeId::of::<RustTreeList>()
                || type_id == TypeId::of::<Vec<RustTreeValue>>())
        {
            return true;
        }
        if self.0.config.enable_dict
            && (type_id == TypeId::of::<RustTreeDict>()
                || type_id == TypeId::of::<IndexMap<String, RustTreeValue>>())
        {
            return true;
        }
        self.0
            .custom
            .read()
            .expect("RustTreeRegistry custom lock poisoned")
            .contains_key(&type_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_node(
        &self,
        type_id: TypeId,
        type_name: impl Into<String>,
        flatten: FlattenFn,
        flatten_full: Option<FlattenFn>,
        unflatten: UnflattenFn,
        flatten_with_keys: Option<FlattenWithKeysFn>,
        dataclass_meta: Option<DataclassMetaFn>,
        dataclass_data: Option<DataclassDataFn>,
        dataclass_data_fields: Option<Arc<[String]>>,
        dataclass_data_count: usize,
        dataclass: bool,
    ) -> Result<(), SourceError> {
        let reg = CustomNodeRegistration {
            type_name: type_name.into(),
            flatten,
            flatten_full,
            flatten_with_keys,
            dataclass_meta,
            dataclass_data,
            dataclass_data_fields,
            dataclass_data_count,
            unflatten,
            dataclass,
        };
        let mut map = self
            .0
            .custom
            .write()
            .expect("RustTreeRegistry custom lock poisoned");
        if map.contains_key(&type_id) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Duplicate custom PyTreeDef type registration for {}.",
                    reg.type_name
                ),
            ));
        }
        map.insert(type_id, reg);
        Ok(())
    }
    fn custom_registration(&self, type_id: TypeId) -> Option<CustomNodeRegistration> {
        self.0
            .custom
            .read()
            .expect("RustTreeRegistry custom lock poisoned")
            .get(&type_id)
            .cloned()
    }

    fn try_flatten_node(
        &self,
        value: &RustTreeValue,
        with_keys: bool,
        full: bool,
    ) -> Result<Option<FlattenedLevel>, SourceError> {
        ensure_pytree_class_registrations()?;
        let any_ref: &dyn Any = &**value;
        let type_id = any_ref.type_id();

        if self.0.config.enable_none && (any_ref.is::<RustTreeNone>() || any_ref.is::<()>()) {
            return Ok(Some((
                RustTreeNodeKind::None,
                None,
                Vec::new(),
                RustTreeAuxValue::none(),
            )));
        }

        if self.0.config.enable_tuple {
            if let Some(tuple) = any_ref.downcast_ref::<RustTreeTuple>() {
                let pairs = tuple
                    .0
                    .iter()
                    .enumerate()
                    .map(|(idx, child)| {
                        (KeyEntry::Sequence(SequenceKey { idx }), Arc::clone(child))
                    })
                    .collect();
                return Ok(Some((
                    RustTreeNodeKind::Tuple,
                    None,
                    pairs,
                    RustTreeAuxValue::none(),
                )));
            }
            if let Some(tuple) = any_ref.downcast_ref::<JaxprTuple>() {
                let pairs = tuple
                    .items()
                    .iter()
                    .enumerate()
                    .map(|(idx, child)| {
                        (KeyEntry::Sequence(SequenceKey { idx }), Arc::clone(child))
                    })
                    .collect();
                return Ok(Some((
                    RustTreeNodeKind::Tuple,
                    None,
                    pairs,
                    RustTreeAuxValue::none(),
                )));
            }
        }

        if self.0.config.enable_list {
            let items = any_ref
                .downcast_ref::<RustTreeList>()
                .map(|l| l.0.as_slice())
                .or_else(|| {
                    any_ref
                        .downcast_ref::<Vec<RustTreeValue>>()
                        .map(Vec::as_slice)
                });
            if let Some(items) = items {
                let pairs = items
                    .iter()
                    .enumerate()
                    .map(|(idx, child)| {
                        (KeyEntry::Sequence(SequenceKey { idx }), Arc::clone(child))
                    })
                    .collect();
                return Ok(Some((
                    RustTreeNodeKind::List,
                    None,
                    pairs,
                    RustTreeAuxValue::none(),
                )));
            }
        }

        if self.0.config.enable_dict {
            if let Some(dict) = any_ref.downcast_ref::<RustTreeDict>() {
                let keys: Vec<String> = dict.0.keys().cloned().collect();
                let pairs = dict
                    .0
                    .iter()
                    .map(|(k, v)| (KeyEntry::Dict(DictKey { key: k.clone() }), Arc::clone(v)))
                    .collect();
                return Ok(Some((
                    RustTreeNodeKind::Dict,
                    None,
                    pairs,
                    RustTreeAuxValue::new(keys),
                )));
            }
            if let Some(dict) = any_ref.downcast_ref::<IndexMap<String, RustTreeValue>>() {
                let mut sorted_keys: Vec<String> = dict.keys().cloned().collect();
                sorted_keys.sort();
                let pairs = sorted_keys
                    .iter()
                    .map(|k| {
                        (
                            KeyEntry::Dict(DictKey { key: k.clone() }),
                            Arc::clone(&dict[k]),
                        )
                    })
                    .collect();
                return Ok(Some((
                    RustTreeNodeKind::Dict,
                    None,
                    pairs,
                    RustTreeAuxValue::new(sorted_keys),
                )));
            }
        }

        if let Some(reg) = self.custom_registration(type_id) {
            let (pairs, aux) = if with_keys {
                match &reg.flatten_with_keys {
                    Some(fwk) => fwk(value)?,
                    None => {
                        let (children, aux) = (reg.flatten)(value)?;
                        let pairs = children
                            .into_iter()
                            .enumerate()
                            .map(|(idx, child)| {
                                let key = reg
                                    .dataclass_data_fields
                                    .as_ref()
                                    .and_then(|fields| fields.get(idx))
                                    .map_or_else(
                                        || KeyEntry::FlattenedIndex(FlattenedIndexKey { key: idx }),
                                        |name| KeyEntry::GetAttr(GetAttrKey { name: name.clone() }),
                                    );
                                (key, child)
                            })
                            .collect();
                        (pairs, aux)
                    }
                }
            } else {
                let flatten = if full {
                    reg.flatten_full.as_ref().unwrap_or(&reg.flatten)
                } else {
                    &reg.flatten
                };
                let (children, aux) = flatten(value)?;
                let pairs = children
                    .into_iter()
                    .enumerate()
                    .map(|(idx, child)| {
                        (
                            KeyEntry::FlattenedIndex(FlattenedIndexKey { key: idx }),
                            child,
                        )
                    })
                    .collect();
                (pairs, aux)
            };
            return Ok(Some((
                if reg.dataclass {
                    RustTreeNodeKind::Dataclass(type_id)
                } else {
                    RustTreeNodeKind::Custom(type_id)
                },
                Some(reg.type_name),
                pairs,
                aux,
            )));
        }

        Ok(None)
    }

    pub fn flatten_one_level(
        &self,
        tree: &RustTreeValue,
    ) -> Result<Option<(Vec<RustTreeValue>, RustTreeAuxValue)>, SourceError> {
        Ok(self
            .try_flatten_node(tree, false, false)?
            .map(|(_, _, pairs, aux)| (pairs.into_iter().map(|(_, v)| v).collect(), aux)))
    }

    pub fn flatten_one_level_with_keys(
        &self,
        tree: &RustTreeValue,
    ) -> Result<Option<(Vec<KeyLeafPair>, RustTreeAuxValue)>, SourceError> {
        Ok(self
            .try_flatten_node(tree, true, false)?
            .map(|(_, _, pairs, aux)| (pairs, aux)))
    }

    pub fn flatten(
        &self,
        tree: &RustTreeValue,
        is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
    ) -> Result<(Vec<Leaf>, RustTreeDef), SourceError> {
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        match is_leaf {
            Some(pred) => {
                let mut kp = Vec::new();
                self.flatten_rec(
                    tree,
                    &mut kp,
                    &|_, x| pred(x),
                    None,
                    &mut nodes,
                    &mut leaves,
                )?;
            }
            None => {
                let mut kp = Vec::new();
                self.flatten_rec(
                    tree,
                    &mut kp,
                    &is_leaf_default,
                    None,
                    &mut nodes,
                    &mut leaves,
                )?;
            }
        }
        Ok((
            leaves,
            RustTreeDef {
                nodes: Arc::from(nodes),
                registry: self.clone(),
            },
        ))
    }

    pub fn flatten_with_path(
        &self,
        tree: &RustTreeValue,
        is_leaf: Option<IsLeafWithPathFn<'_>>,
    ) -> Result<(Vec<(KeyPath, Leaf)>, RustTreeDef), SourceError> {
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        let mut key_leaves = Vec::new();
        let mut kp = Vec::new();
        let pred = is_leaf.unwrap_or(&is_leaf_default);
        self.flatten_rec(
            tree,
            &mut kp,
            pred,
            Some(&mut key_leaves),
            &mut nodes,
            &mut leaves,
        )?;
        Ok((
            key_leaves,
            RustTreeDef {
                nodes: Arc::from(nodes),
                registry: self.clone(),
            },
        ))
    }

    fn flatten_rec(
        &self,
        tree: &RustTreeValue,
        key_path: &mut KeyPath,
        is_leaf: &dyn Fn(&[KeyEntry], &RustTreeValue) -> bool,
        mut key_leaves: Option<&mut Vec<(KeyPath, Leaf)>>,
        nodes: &mut Vec<RustTreeNodeSpec>,
        leaves: &mut Vec<Leaf>,
    ) -> Result<(usize, usize), SourceError> {
        if is_leaf(key_path, tree) {
            if let Some(kl) = key_leaves.as_deref_mut() {
                kl.push((key_path.clone(), Arc::clone(tree)));
            }
            leaves.push(Arc::clone(tree));
            nodes.push(RustTreeNodeSpec {
                kind: RustTreeNodeKind::Leaf,
                arity: 0,
                num_leaves: 1,
                num_nodes: 1,
                aux_data: RustTreeAuxValue::none(),
                custom_name: None,
            });
            return Ok((1, 1));
        }

        ensure_pytree_class_registrations()?;
        let type_id = (&**tree as &dyn Any).type_id();
        if let Some(reg) = self.custom_registration(type_id)
            && reg.dataclass
        {
            let meta = (reg
                .dataclass_meta
                .as_ref()
                .expect("dataclass metadata callback"))(tree)?;
            let data = reg
                .dataclass_data
                .as_ref()
                .expect("dataclass data callback");
            let data_fields = reg
                .dataclass_data_fields
                .as_ref()
                .expect("dataclass data field names");
            let mut num_leaves = 0;
            let mut num_nodes = 1;
            for index in 0..reg.dataclass_data_count {
                let child = data(tree, index)?;
                let field_name = data_fields
                    .get(index)
                    .expect("dataclass data field name index");
                key_path.push(KeyEntry::GetAttr(GetAttrKey {
                    name: field_name.clone(),
                }));
                let (child_leaves, child_nodes) = self.flatten_rec(
                    &child,
                    key_path,
                    is_leaf,
                    key_leaves.as_deref_mut(),
                    nodes,
                    leaves,
                )?;
                key_path.pop();
                num_leaves += child_leaves;
                num_nodes += child_nodes;
            }
            nodes.push(RustTreeNodeSpec {
                kind: RustTreeNodeKind::Dataclass(type_id),
                arity: reg.dataclass_data_count,
                num_leaves,
                num_nodes,
                aux_data: meta,
                custom_name: Some(reg.type_name),
            });
            return Ok((num_leaves, num_nodes));
        }
        match self.try_flatten_node(tree, key_leaves.is_some(), true)? {
            None => {
                if let Some(kl) = key_leaves.as_deref_mut() {
                    kl.push((key_path.clone(), Arc::clone(tree)));
                }
                leaves.push(Arc::clone(tree));
                nodes.push(RustTreeNodeSpec {
                    kind: RustTreeNodeKind::Leaf,
                    arity: 0,
                    num_leaves: 1,
                    num_nodes: 1,
                    aux_data: RustTreeAuxValue::none(),
                    custom_name: None,
                });
                Ok((1, 1))
            }
            Some((kind, custom_name, pairs, aux_data)) => {
                let arity = pairs.len();
                let mut num_leaves = 0;
                let mut num_nodes = 1;
                for (entry, child) in pairs {
                    key_path.push(entry);
                    let (cl, cn) = self.flatten_rec(
                        &child,
                        key_path,
                        is_leaf,
                        key_leaves.as_deref_mut(),
                        nodes,
                        leaves,
                    )?;
                    key_path.pop();
                    num_leaves += cl;
                    num_nodes += cn;
                }
                nodes.push(RustTreeNodeSpec {
                    kind,
                    arity,
                    num_leaves,
                    num_nodes,
                    aux_data,
                    custom_name,
                });
                Ok((num_leaves, num_nodes))
            }
        }
    }
}

/// Structural blueprint of a RustTree stored in post-order traversal order.
#[derive(Clone)]
pub struct RustTreeDef {
    nodes: Arc<[RustTreeNodeSpec]>,
    registry: RustTreeRegistry,
}

impl PartialEq for RustTreeDef {
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes
    }
}

impl Eq for RustTreeDef {}

impl Hash for RustTreeDef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.nodes.hash(state);
    }
}

impl RustTreeDef {
    pub fn num_leaves(&self) -> usize {
        self.nodes.last().map_or(0, |n| n.num_leaves)
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_leaf(&self) -> bool {
        self.num_nodes() == 1
    }

    pub fn is_strict_leaf(&self) -> bool {
        self.num_nodes() == 1 && self.num_leaves() == 1
    }

    pub fn node_data(&self) -> Option<(&RustTreeNodeKind, &RustTreeAuxValue)> {
        self.nodes.last().map(|n| (&n.kind, &n.aux_data))
    }

    pub fn registry(&self) -> &RustTreeRegistry {
        &self.registry
    }

    pub fn children(&self) -> Vec<RustTreeDef> {
        let Some(root) = self.nodes.last() else {
            return Vec::new();
        };
        let mut children = Vec::with_capacity(root.arity);
        let mut end = self.nodes.len() - 1;
        for _ in 0..root.arity {
            let child_len = self.nodes[end - 1].num_nodes;
            let start = end - child_len;
            children.push(RustTreeDef {
                nodes: Arc::from(&self.nodes[start..end]),
                registry: self.registry.clone(),
            });
            end = start;
        }
        children.reverse();
        children
    }

    pub fn tuple(registry: &RustTreeRegistry, treedefs: &[RustTreeDef]) -> Self {
        let total_nodes: usize = treedefs.iter().map(RustTreeDef::num_nodes).sum();
        let total_leaves: usize = treedefs.iter().map(RustTreeDef::num_leaves).sum();
        let mut nodes = Vec::with_capacity(total_nodes + 1);
        for td in treedefs {
            nodes.extend(td.nodes.iter().cloned());
        }
        nodes.push(RustTreeNodeSpec {
            kind: RustTreeNodeKind::Tuple,
            arity: treedefs.len(),
            num_leaves: total_leaves,
            num_nodes: total_nodes + 1,
            aux_data: RustTreeAuxValue::none(),
            custom_name: None,
        });
        Self {
            nodes: Arc::from(nodes),
            registry: registry.clone(),
        }
    }

    pub fn compose(&self, inner: &RustTreeDef) -> Self {
        let mut out_nodes: Vec<RustTreeNodeSpec> = Vec::new();
        let mut counts_stack: Vec<(usize, usize)> = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == RustTreeNodeKind::Leaf {
                out_nodes.extend(inner.nodes.iter().cloned());
                counts_stack.push((inner.num_leaves(), inner.num_nodes()));
            } else {
                let start = counts_stack.len() - node.arity;
                let mut sum_leaves = 0;
                let mut sum_nodes = 1;
                for &(cl, cn) in &counts_stack[start..] {
                    sum_leaves += cl;
                    sum_nodes += cn;
                }
                counts_stack.truncate(start);
                counts_stack.push((sum_leaves, sum_nodes));
                out_nodes.push(RustTreeNodeSpec {
                    kind: node.kind.clone(),
                    arity: node.arity,
                    num_leaves: sum_leaves,
                    num_nodes: sum_nodes,
                    aux_data: node.aux_data.clone(),
                    custom_name: node.custom_name.clone(),
                });
            }
        }
        Self {
            nodes: Arc::from(out_nodes),
            registry: self.registry.clone(),
        }
    }

    pub fn unflatten(&self, leaves: Vec<RustTreeValue>) -> Result<RustTreeValue, SourceError> {
        let expected = self.num_leaves();
        if leaves.len() != expected {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Expected {} leaves when unflattening, got {}",
                    expected,
                    leaves.len()
                ),
            ));
        }
        let mut leaf_iter = leaves.into_iter();
        let mut stack: Vec<RustTreeValue> = Vec::new();
        for node in self.nodes.iter() {
            match node.kind {
                RustTreeNodeKind::Leaf => {
                    stack.push(leaf_iter.next().expect("leaf count validated"));
                }
                RustTreeNodeKind::None => {
                    stack.push(pytree_none());
                }
                RustTreeNodeKind::Tuple => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    stack.push(Arc::new(RustTreeTuple(children)));
                }
                RustTreeNodeKind::List => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    stack.push(Arc::new(RustTreeList(children)));
                }
                RustTreeNodeKind::Dict => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    let keys = node.aux_data.downcast_ref::<Vec<String>>().ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            "missing dict key metadata in RustTreeDef",
                        )
                    })?;
                    let mut map = BTreeMap::new();
                    for (k, v) in keys.iter().zip(children) {
                        map.insert(k.clone(), v);
                    }
                    stack.push(Arc::new(RustTreeDict(map)));
                }
                RustTreeNodeKind::Custom(type_id) | RustTreeNodeKind::Dataclass(type_id) => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    let reg = self.registry.custom_registration(type_id).ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            format!(
                                "custom RustTree node {:?} is not registered in this registry",
                                node.custom_name
                            ),
                        )
                    })?;
                    stack.push((reg.unflatten)(&node.aux_data, children)?);
                }
            }
        }
        Ok(stack.pop().unwrap_or_else(pytree_none))
    }

    pub fn flatten_up_to(&self, full_tree: &RustTreeValue) -> Result<Vec<RustTreeValue>, SourceError> {
        let mut out = Vec::with_capacity(self.num_leaves());
        self.flatten_up_to_slice(&self.nodes, full_tree, &mut out)?;
        Ok(out)
    }

    fn flatten_up_to_slice(
        &self,
        slice: &[RustTreeNodeSpec],
        tree: &RustTreeValue,
        out: &mut Vec<RustTreeValue>,
    ) -> Result<(), SourceError> {
        let root = slice.last().expect("non-empty RustTreeDef slice");
        if root.kind == RustTreeNodeKind::Leaf {
            out.push(Arc::clone(tree));
            return Ok(());
        }
        let Some((kind, _, pairs, aux)) = self.registry.try_flatten_node(tree, false, true)? else {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Expected RustTree node {:?}, got leaf", root.kind),
            ));
        };
        if kind != root.kind || pairs.len() != root.arity || aux != root.aux_data {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "RustTree structure mismatch: expected {:?} (arity {}, aux {}), got {:?} (arity {}, aux {})",
                    root.kind,
                    root.arity,
                    root.aux_data,
                    kind,
                    pairs.len(),
                    aux
                ),
            ));
        }
        let mut child_slices = Vec::with_capacity(root.arity);
        let mut end = slice.len() - 1;
        for _ in 0..root.arity {
            let child_len = slice[end - 1].num_nodes;
            let start = end - child_len;
            child_slices.push(&slice[start..end]);
            end = start;
        }
        child_slices.reverse();
        for (child_slice, (_, child_val)) in child_slices.into_iter().zip(pairs) {
            self.flatten_up_to_slice(child_slice, &child_val, out)?;
        }
        Ok(())
    }

    pub fn walk<R, FNode, FLeaf>(
        &self,
        mut f_node: FNode,
        mut f_leaf: FLeaf,
        leaves: Vec<RustTreeValue>,
    ) -> Result<R, SourceError>
    where
        FNode: FnMut(&RustTreeNodeSpec, Vec<R>) -> Result<R, SourceError>,
        FLeaf: FnMut(RustTreeValue) -> Result<R, SourceError>,
    {
        if leaves.len() != self.num_leaves() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Expected {} leaves for walk, got {}",
                    self.num_leaves(),
                    leaves.len()
                ),
            ));
        }
        let mut leaf_iter = leaves.into_iter();
        let mut stack: Vec<R> = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == RustTreeNodeKind::Leaf {
                stack.push(f_leaf(leaf_iter.next().expect("leaf count validated"))?);
            } else {
                let start = stack.len() - node.arity;
                let children = stack.split_off(start);
                stack.push(f_node(node, children)?);
            }
        }
        stack.pop().ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "empty RustTreeDef in walk")
        })
    }

    fn format_slice(&self, slice: &[RustTreeNodeSpec]) -> String {
        let root = slice.last().expect("non-empty RustTreeDef slice");
        if root.kind == RustTreeNodeKind::Leaf {
            return "*".to_owned();
        }
        if root.kind == RustTreeNodeKind::None {
            return "None".to_owned();
        }
        let mut child_strs = Vec::with_capacity(root.arity);
        let mut end = slice.len() - 1;
        for _ in 0..root.arity {
            let child_len = slice[end - 1].num_nodes;
            let start = end - child_len;
            child_strs.push(self.format_slice(&slice[start..end]));
            end = start;
        }
        child_strs.reverse();
        match &root.kind {
            RustTreeNodeKind::Leaf => "*".to_owned(),
            RustTreeNodeKind::None => "None".to_owned(),
            RustTreeNodeKind::Tuple => match child_strs.as_slice() {
                [] => "()".to_owned(),
                [single] => format!("({single},)"),
                many => format!("({})", many.join(", ")),
            },
            RustTreeNodeKind::List => format!("[{}]", child_strs.join(", ")),
            RustTreeNodeKind::Dict => {
                let keys = root
                    .aux_data
                    .downcast_ref::<Vec<String>>()
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let entries: Vec<String> = keys
                    .iter()
                    .zip(child_strs)
                    .map(|(k, v)| format!("{}: {v}", python_repr(k)))
                    .collect();
                format!("{{{}}}", entries.join(", "))
            }
            RustTreeNodeKind::Custom(_) | RustTreeNodeKind::Dataclass(_) => {
                let name = root.custom_name.as_deref().unwrap_or("Custom");
                format!(
                    "CustomNode({name}[{}], [{}])",
                    root.aux_data.repr_str(),
                    child_strs.join(", ")
                )
            }
        }
    }
}

impl fmt::Debug for RustTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RustTreeDef({})", self.format_slice(&self.nodes))
    }
}

impl fmt::Display for RustTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RustTreeDef({})", self.format_slice(&self.nodes))
    }
}

pub fn tree_flatten(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<(Vec<Leaf>, RustTreeDef), SourceError> {
    default_registry().flatten(tree, is_leaf)
}

pub fn tree_unflatten(treedef: &RustTreeDef, leaves: Vec<Leaf>) -> Result<RustTreeValue, SourceError> {
    treedef.unflatten(leaves)
}

pub fn tree_leaves(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<Leaf>, SourceError> {
    Ok(tree_flatten(tree, is_leaf)?.0)
}

pub fn tree_leaves_checked(
    treedef_expected: &RustTreeDef,
    tree: &RustTreeValue,
) -> Result<Vec<Leaf>, SourceError> {
    let (flat_vals, treedef_actual) = tracing_registry().flatten(tree, None)?;
    if &treedef_actual != treedef_expected {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            format!("treedef mismatch: {treedef_actual} != {treedef_expected}"),
        ));
    }
    Ok(flat_vals)
}

pub fn tree_structure(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeDef, SourceError> {
    Ok(tree_flatten(tree, is_leaf)?.1)
}

pub fn treedef_tuple(treedefs: &[RustTreeDef]) -> RustTreeDef {
    RustTreeDef::tuple(default_registry(), treedefs)
}

pub fn treedef_tuple_tracing_registry(treedefs: &[RustTreeDef]) -> RustTreeDef {
    RustTreeDef::tuple(tracing_registry(), treedefs)
}

pub fn treedef_children(treedef: &RustTreeDef) -> Vec<RustTreeDef> {
    treedef.children()
}

pub fn treedef_is_leaf(treedef: &RustTreeDef) -> bool {
    treedef.is_leaf()
}

pub fn treedef_is_strict_leaf(treedef: &RustTreeDef) -> bool {
    treedef.is_strict_leaf()
}

pub fn all_leaves(
    items: &[RustTreeValue],
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<bool, SourceError> {
    for item in items {
        let leaves = tree_leaves(item, is_leaf)?;
        if leaves.len() != 1 || !Arc::ptr_eq(&leaves[0], item) {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn is_tree_node(type_id: TypeId) -> bool {
    default_registry().is_node(type_id)
}

#[allow(clippy::too_many_arguments)]
fn register_pytree_node_kind(
    type_id: TypeId,
    type_name: String,
    flatten: FlattenFn,
    flatten_full: Option<FlattenFn>,
    unflatten: UnflattenFn,

    flatten_with_keys: Option<FlattenWithKeysFn>,
    dataclass_meta: Option<DataclassMetaFn>,
    dataclass_data: Option<DataclassDataFn>,
    dataclass_data_fields: Option<Arc<[String]>>,
    dataclass_data_count: usize,
    dataclass: bool,
    registry: Option<&RustTreeRegistry>,
) -> Result<(), SourceError> {
    ensure_pytree_class_registrations()?;
    let _guard = RUSTTREE_REGISTRATION_LOCK
        .lock()
        .expect("RustTree registration lock poisoned");
    let registries: Vec<&RustTreeRegistry> =
        registry.map_or_else(|| all_registries().to_vec(), |registry| vec![registry]);
    if registries
        .iter()
        .any(|registry| registry.custom_registration(type_id).is_some())
    {
        let message = if dataclass {
            format!("Duplicate custom dataclass PyTreeDef type registration for {type_name}.")
        } else {
            format!("Duplicate custom PyTreeDef type registration for {type_name}.")
        };
        return Err(SourceError::new(SourceErrorClass::ValueError, message));
    }
    for registry in registries {
        registry.register_node(
            type_id,
            type_name.clone(),
            Arc::clone(&flatten),
            flatten_full.as_ref().map(Arc::clone),
            Arc::clone(&unflatten),
            flatten_with_keys.clone(),
            dataclass_meta.as_ref().map(Arc::clone),
            dataclass_data.as_ref().map(Arc::clone),
            dataclass_data_fields.as_ref().map(Arc::clone),
            dataclass_data_count,
            dataclass,
        )?;
    }
    Ok(())
}

pub fn register_pytree_node(
    type_id: TypeId,
    type_name: impl Into<String>,
    flatten: FlattenFn,
    unflatten: UnflattenFn,
    flatten_with_keys: Option<FlattenWithKeysFn>,
) -> Result<(), SourceError> {
    register_pytree_node_kind(
        type_id,
        type_name.into(),
        flatten,
        None,
        unflatten,
        flatten_with_keys,
        None,
        None,
        None,
        0,
        false,
        None,
    )
}
pub fn register_pytree_with_keys(
    type_id: TypeId,
    type_name: impl Into<String>,
    flatten_with_keys: FlattenWithKeysFn,
    unflatten: UnflattenFn,
    flatten: Option<FlattenFn>,
) -> Result<(), SourceError> {
    let flatten_fn = match flatten {
        Some(f) => f,
        None => {
            let fwk = Arc::clone(&flatten_with_keys);
            Arc::new(move |value: &RustTreeValue| {
                let (pairs, aux) = fwk(value)?;
                Ok((pairs.into_iter().map(|(_, v)| v).collect(), aux))
            })
        }
    };
    register_pytree_node(
        type_id,
        type_name,
        flatten_fn,
        unflatten,
        Some(flatten_with_keys),
    )
}
pub fn register_dataclass<T>(class: ClassToken) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_fields::<T>(class, T::DATA_FIELDS, T::META_FIELDS, T::DROP_FIELDS)
}

pub fn register_dataclass_with_fields<T>(
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_descriptors::<T>(class, data_fields, meta_fields, drop_fields, None)
}

fn python_repr_class(name: &str) -> String {
    format!("<class {}>", python_repr(name))
}
fn python_repr_field_list(fields: &[&str]) -> String {
    format!(
        "[{}]",
        fields
            .iter()
            .map(|field| python_repr(field))
            .collect::<Vec<_>>()
            .join(", "),
    )
}

fn python_repr_optional_field_list(fields: Option<&[&str]>) -> String {
    fields.map_or_else(|| "None".to_owned(), python_repr_field_list)
}

fn python_repr_field_set(fields: &BTreeSet<&str>) -> String {
    if fields.is_empty() {
        "set()".to_owned()
    } else {
        format!(
            "{{{}}}",
            fields
                .iter()
                .map(|field| python_repr(field))
                .collect::<Vec<_>>()
                .join(", "),
        )
    }
}
fn dataclass_metadata<T: RustTreeDataclass>() -> Option<&'static [RustTreeDataclassField]> {
    T::DATACLASS_FIELDS.or_else(|| {
        inventory::iter::<RustTreeDataclassMetadataRegistration>()
            .find(|registration| registration.matches::<T>())
            .map(RustTreeDataclassMetadataRegistration::fields)
    })
}

pub fn register_dataclass_with_descriptors<T>(
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
    descriptors: Option<&'static [RustTreeDataclassField]>,
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_descriptors_in::<T>(
        None,
        class,
        data_fields,
        meta_fields,
        drop_fields,
        descriptors,
    )
}

/// Register a dataclass in exactly one supplied registry.
pub fn register_dataclass_with_registry<T>(
    registry: &RustTreeRegistry,
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_descriptors_in::<T>(
        Some(registry),
        class,
        data_fields,
        meta_fields,
        drop_fields,
        None,
    )
}
fn register_dataclass_with_descriptors_in<T>(
    registry: Option<&RustTreeRegistry>,
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
    descriptors: Option<&'static [RustTreeDataclassField]>,
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    let descriptors = descriptors.or_else(dataclass_metadata::<T>);
    let (data_fields, meta_fields): (Vec<&str>, Vec<&str>) = match (data_fields, meta_fields) {
        (Some(data), Some(meta)) => (data.to_vec(), meta.to_vec()),
        (Some(_), None) | (None, Some(_)) => {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "register_dataclass: data_fields and meta_fields must both be specified when either is specified. Got data_fields={} meta_fields={}.",
                    python_repr_optional_field_list(data_fields),
                    python_repr_optional_field_list(meta_fields)
                ),
            ));
        }
        (None, None) => {
            let descriptors = descriptors.ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    format!(
                        "register_dataclass: data_fields and meta_fields are required when nodetype is not a dataclass. Got nodetype={}.",
                        python_repr_class(class.descriptor().display_name())
                    ),
                )
            })?;
            let data = descriptors
                .iter()
                .filter(|field| !field.static_ && !drop_fields.contains(&field.name))
                .map(|field| field.name)
                .collect();
            let meta = descriptors
                .iter()
                .filter(|field| field.static_ && !drop_fields.contains(&field.name))
                .map(|field| field.name)
                .collect();
            (data, meta)
        }
    };

    if let Some(descriptors) = descriptors {
        let init_fields: BTreeSet<&str> = descriptors
            .iter()
            .filter(|field| field.init && !drop_fields.contains(&field.name))
            .map(|field| field.name)
            .collect();
        let registered_fields: BTreeSet<&str> = data_fields
            .iter()
            .chain(meta_fields.iter())
            .copied()
            .collect();
        if registered_fields != init_fields {
            let missing: BTreeSet<&str> = init_fields
                .difference(&registered_fields)
                .copied()
                .collect();
            let unexpected: BTreeSet<&str> = registered_fields
                .difference(&init_fields)
                .copied()
                .collect();
            let mut message = "data_fields and meta_fields must include all dataclass fields with ``init=True`` and only them.".to_owned();
            if !missing.is_empty() {
                message.push_str(&format!(
                    " Missing fields: {}. Add them to drop_fields to suppress this error.",
                    python_repr_field_set(&missing)
                ));
            }
            if !unexpected.is_empty() {
                message.push_str(&format!(
                    " Unexpected fields: {}.",
                    python_repr_field_set(&unexpected)
                ));
            }
            return Err(SourceError::new(SourceErrorClass::ValueError, message));
        }
    }

    let overlap: BTreeSet<&str> = data_fields
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .intersection(&meta_fields.iter().copied().collect())
        .copied()
        .collect();
    if !overlap.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "data_fields and meta_fields must not overlap. Overlapping fields: {}.",
                python_repr_field_set(&overlap)
            ),
        ));
    }

    let data_fields: Vec<String> = data_fields
        .iter()
        .map(|field| (*field).to_owned())
        .collect();
    let meta_fields: Vec<String> = meta_fields
        .iter()
        .map(|field| (*field).to_owned())
        .collect();
    let flatten_data_fields = data_fields.clone();
    let flatten_meta_fields = meta_fields.clone();
    let flatten: FlattenFn = Arc::new(move |value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "pytree dataclass type mismatch",
            )
        })?;
        let mut children = Vec::with_capacity(flatten_data_fields.len());
        for field in &flatten_data_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Data(child) => children.push(child),
                RustTreeDataclassFieldValue::Meta(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a data field"),
                    ));
                }
            }
        }
        let mut meta = Vec::with_capacity(flatten_meta_fields.len());
        for field in &flatten_meta_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Meta(value) => meta.push((field.clone(), value)),
                RustTreeDataclassFieldValue::Data(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a metadata field"),
                    ));
                }
            }
        }
        Ok((children, RustTreeAuxValue::new(RustTreeDataclassAux { meta })))
    });
    let full_meta_fields = meta_fields.clone();
    let full_data_fields = data_fields.clone();
    let flatten_full: FlattenFn = Arc::new(move |value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "pytree dataclass type mismatch",
            )
        })?;
        let mut meta = Vec::with_capacity(full_meta_fields.len());
        for field in &full_meta_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Meta(value) => meta.push((field.clone(), value)),
                RustTreeDataclassFieldValue::Data(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a metadata field"),
                    ));
                }
            }
        }
        let mut children = Vec::with_capacity(full_data_fields.len());
        for field in &full_data_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Data(child) => children.push(child),
                RustTreeDataclassFieldValue::Meta(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a data field"),
                    ));
                }
            }
        }
        Ok((children, RustTreeAuxValue::new(RustTreeDataclassAux { meta })))
    });
    let callback_meta_fields = meta_fields.clone();
    let dataclass_meta: DataclassMetaFn = Arc::new(move |value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "pytree dataclass type mismatch",
            )
        })?;
        let mut meta = Vec::with_capacity(callback_meta_fields.len());
        for field in &callback_meta_fields {
            let RustTreeDataclassFieldValue::Meta(value) = typed.dataclass_get_field(field)? else {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("dataclass field `{field}` is not a metadata field"),
                ));
            };
            meta.push((field.clone(), value));
        }
        Ok(RustTreeAuxValue::new(RustTreeDataclassAux { meta }))
    });
    let callback_data_fields = data_fields.clone();
    let dataclass_data: DataclassDataFn = Arc::new(move |value, index| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "pytree dataclass type mismatch",
            )
        })?;
        let field = callback_data_fields.get(index).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::IndexError,
                "dataclass data field index out of range",
            )
        })?;
        let RustTreeDataclassFieldValue::Data(child) = typed.dataclass_get_field(field)? else {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!("dataclass field `{field}` is not a data field"),
            ));
        };
        Ok(child)
    });
    let unflatten_meta_fields = meta_fields.clone();
    let unflatten_data_fields = data_fields.clone();
    let unflatten: UnflattenFn = Arc::new(move |aux, children| {
        let dataclass_aux = aux.downcast_ref::<RustTreeDataclassAux>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "pytree dataclass metadata mismatch",
            )
        })?;
        if children.len() != unflatten_data_fields.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "dataclass expected {} data fields, got {}",
                    unflatten_data_fields.len(),
                    children.len()
                ),
            ));
        }
        if dataclass_aux.meta.len() != unflatten_meta_fields.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "dataclass expected {} metadata fields, got {}",
                    unflatten_meta_fields.len(),
                    dataclass_aux.meta.len()
                ),
            ));
        }
        let mut fields = Vec::with_capacity(unflatten_meta_fields.len() + children.len());
        for (expected, (name, value)) in unflatten_meta_fields.iter().zip(&dataclass_aux.meta) {
            if expected != name {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "dataclass metadata field mismatch: expected `{expected}`, got `{name}`"
                    ),
                ));
            }
            fields.push((name.clone(), RustTreeDataclassFieldValue::Meta(value.clone())));
        }
        for (name, child) in unflatten_data_fields.iter().zip(children) {
            fields.push((name.clone(), RustTreeDataclassFieldValue::Data(child)));
        }
        Ok(Arc::new(T::dataclass_construct(fields)?) as RustTreeValue)
    });
    register_pytree_node_kind(
        TypeId::of::<T>(),
        class.descriptor().display_name().to_owned(),
        flatten,
        Some(flatten_full),
        unflatten,
        None,
        Some(dataclass_meta),
        Some(dataclass_data),
        Some(Arc::from(data_fields.clone())),
        data_fields.len(),
        true,
        registry,
    )?;
    Ok(class)
}
pub fn register_pytree_node_class<T>(class: ClassToken) -> Result<ClassToken, SourceError>
where
    T: RustTreeNodeClass,
{
    let flatten: FlattenFn = Arc::new(|value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "pytree node class type mismatch",
            )
        })?;
        typed.tree_flatten()
    });
    let unflatten: UnflattenFn =
        Arc::new(|aux, children| Ok(Arc::new(T::tree_unflatten(aux, children)?) as RustTreeValue));
    register_pytree_node(
        TypeId::of::<T>(),
        class.descriptor().display_name().to_owned(),
        flatten,
        unflatten,
        None,
    )?;
    Ok(class)
}

pub fn register_pytree_with_keys_class<T>(class: ClassToken) -> Result<ClassToken, SourceError>
where
    T: RustTreeWithKeysClass,
{
    let flatten_with_keys: FlattenWithKeysFn = Arc::new(|value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "keyed pytree node class type mismatch",
            )
        })?;
        typed.tree_flatten_with_keys()
    });
    let plain_method = T::PLAIN_TREE_FLATTEN;
    let flatten: FlattenFn = match plain_method {
        Some(method) => Arc::new(move |value| {
            let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "keyed pytree node class type mismatch",
                )
            })?;
            method(typed)
        }),
        None => {
            let keyed_method: FlattenWithKeysFn = Arc::clone(&flatten_with_keys);
            Arc::new(move |value| {
                let (pairs, aux) = keyed_method(value)?;
                Ok((pairs.into_iter().map(|(_, child)| child).collect(), aux))
            })
        }
    };
    let unflatten: UnflattenFn =
        Arc::new(|aux, children| Ok(Arc::new(T::tree_unflatten(aux, children)?) as RustTreeValue));
    register_pytree_node(
        TypeId::of::<T>(),
        class.descriptor().display_name().to_owned(),
        flatten,
        unflatten,
        Some(flatten_with_keys),
    )?;
    Ok(class)
}
pub fn register_static<T>() -> Result<(), SourceError>
where
    T: Eq + Hash + Clone + fmt::Debug + Send + Sync + 'static,
{
    let type_id = TypeId::of::<T>();
    let type_name = std::any::type_name::<T>();
    let flatten_with_keys: FlattenWithKeysFn = Arc::new(|val: &RustTreeValue| {
        let typed = (&**val as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "static RustTree type mismatch")
        })?;
        Ok((Vec::new(), RustTreeAuxValue::new(typed.clone())))
    });
    let unflatten: UnflattenFn = Arc::new(|aux: &RustTreeAuxValue, children: Vec<RustTreeValue>| {
        if !children.is_empty() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "static RustTree node expects zero children",
            ));
        }
        let typed = aux.downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "static RustTree aux mismatch")
        })?;
        Ok(Arc::new(typed.clone()))
    });
    register_pytree_with_keys(type_id, type_name, flatten_with_keys, unflatten, None)
}

pub fn flatten_one_level(
    tree: &RustTreeValue,
) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
    default_registry().flatten_one_level(tree)?.ok_or_else(|| {
        SourceError::new(SourceErrorClass::ValueError, "can't tree-flatten leaf type")
    })
}

pub fn flatten_one_level_with_keys(
    tree: &RustTreeValue,
) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError> {
    default_registry()
        .flatten_one_level_with_keys(tree)?
        .ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "can't tree-flatten leaf type")
        })
}

pub fn tree_map<F>(
    mut f: F,
    tree: &RustTreeValue,
    rest: &[&RustTreeValue],
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeValue, SourceError>
where
    F: FnMut(&[RustTreeValue]) -> Result<RustTreeValue, SourceError>,
{
    let (leaves, treedef) = tree_flatten(tree, is_leaf)?;
    let mut all_leaves: Vec<Vec<RustTreeValue>> = Vec::with_capacity(1 + rest.len());
    all_leaves.push(leaves);
    for other in rest {
        all_leaves.push(treedef.flatten_up_to(other)?);
    }
    let num_leaves = all_leaves[0].len();
    let mut mapped = Vec::with_capacity(num_leaves);
    for idx in 0..num_leaves {
        let args: Vec<RustTreeValue> = all_leaves.iter().map(|v| Arc::clone(&v[idx])).collect();
        mapped.push(f(&args)?);
    }
    treedef.unflatten(mapped)
}

pub fn tree_flatten_with_path(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<(Vec<(KeyPath, Leaf)>, RustTreeDef), SourceError> {
    default_registry().flatten_with_path(tree, is_leaf)
}

pub fn tree_leaves_with_path(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<Vec<(KeyPath, Leaf)>, SourceError> {
    Ok(tree_flatten_with_path(tree, is_leaf)?.0)
}

pub fn generate_key_paths(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<Vec<(KeyPath, Leaf)>, SourceError> {
    tree_leaves_with_path(tree, is_leaf)
}

pub fn tree_map_with_path<F>(
    mut f: F,
    tree: &RustTreeValue,
    rest: &[&RustTreeValue],
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<RustTreeValue, SourceError>
where
    F: FnMut(&[KeyEntry], &[RustTreeValue]) -> Result<RustTreeValue, SourceError>,
{
    let (keypath_leaves, treedef) = tree_flatten_with_path(tree, is_leaf)?;
    let mut all_leaves: Vec<Vec<RustTreeValue>> = Vec::with_capacity(1 + rest.len());
    let (paths, first_leaves): (Vec<KeyPath>, Vec<RustTreeValue>) =
        keypath_leaves.into_iter().unzip();
    all_leaves.push(first_leaves);
    for other in rest {
        all_leaves.push(treedef.flatten_up_to(other)?);
    }
    let mut mapped = Vec::with_capacity(paths.len());
    for (idx, path) in paths.iter().enumerate() {
        let args: Vec<RustTreeValue> = all_leaves.iter().map(|v| Arc::clone(&v[idx])).collect();
        mapped.push(f(path, &args)?);
    }
    treedef.unflatten(mapped)
}

pub fn tree_transpose(
    outer_treedef: &RustTreeDef,
    inner_treedef: Option<&RustTreeDef>,
    pytree_to_transpose: &RustTreeValue,
) -> Result<RustTreeValue, SourceError> {
    let (flat, treedef) = tree_flatten(pytree_to_transpose, None)?;
    let inferred;
    let inner_treedef = match inner_treedef {
        Some(td) => td,
        None => {
            let subtrees = outer_treedef.flatten_up_to(pytree_to_transpose)?;
            let first = subtrees.first().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::ValueError,
                    "cannot infer inner_treedef for empty outer_treedef",
                )
            })?;
            inferred = tree_structure(first, None)?;
            &inferred
        }
    };
    let inner_size = inner_treedef.num_leaves();
    let outer_size = outer_treedef.num_leaves();
    if treedef.num_leaves() != inner_size * outer_size {
        let expected_treedef = outer_treedef.compose(inner_treedef);
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Mismatch\n{treedef}\n != \n{expected_treedef}"),
        ));
    }
    let mut subtrees = Vec::with_capacity(inner_size);
    for inner_idx in 0..inner_size {
        let mut outer_leaves = Vec::with_capacity(outer_size);
        for outer_idx in 0..outer_size {
            outer_leaves.push(Arc::clone(&flat[outer_idx * inner_size + inner_idx]));
        }
        subtrees.push(outer_treedef.unflatten(outer_leaves)?);
    }
    inner_treedef.unflatten(subtrees)
}

pub fn tree_reduce<T, F>(
    mut function: F,
    tree: &RustTreeValue,
    initializer: Option<T>,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, RustTreeValue) -> Result<T, SourceError>,
    T: Clone,
{
    let leaves = tree_leaves(tree, is_leaf)?;
    let mut iter = leaves.into_iter();
    let Some(first) = (match initializer {
        Some(init) => Some(init),
        None => {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "tree_reduce requires an initializer when leaves are dynamically typed",
            ));
        }
    }) else {
        unreachable!()
    };
    let mut acc = first;
    for leaf in &mut iter {
        acc = function(acc, leaf)?;
    }
    Ok(acc)
}

/// Source `tree_reduce_associative`: binary logarithmic-depth reduction.
pub fn tree_reduce_associative<T, F, L>(
    mut operation: F,
    mut leaf_map: L,
    tree: &RustTreeValue,
    identity: Option<T>,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, T) -> Result<T, SourceError>,
    L: FnMut(RustTreeValue) -> Result<T, SourceError>,
{
    let leaves = tree_leaves(tree, is_leaf)?;
    if leaves.is_empty() {
        return identity.ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "Must specify identity for parallel reduction of empty sequence.",
            )
        });
    }
    let mapped: Vec<T> = leaves
        .into_iter()
        .map(&mut leaf_map)
        .collect::<Result<Vec<_>, _>>()?;
    fn parallel_reduce<T, F>(seq: Vec<T>, op: &mut F) -> Result<T, SourceError>
    where
        F: FnMut(T, T) -> Result<T, SourceError>,
    {
        let len = seq.len();
        if len == 1 {
            return Ok(seq.into_iter().next().expect("len == 1"));
        }
        let mid = len / 2;
        let mut iter = seq.into_iter();
        let left: Vec<T> = iter.by_ref().take(mid).collect();
        let right: Vec<T> = iter.collect();
        let a = parallel_reduce(left, op)?;
        let b = parallel_reduce(right, op)?;
        op(a, b)
    }
    parallel_reduce(mapped, &mut operation)
}

pub fn tree_all<P>(
    tree: &RustTreeValue,
    mut truthy: P,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<bool, SourceError>
where
    P: FnMut(&RustTreeValue) -> Result<bool, SourceError>,
{
    for leaf in tree_leaves(tree, is_leaf)? {
        if !truthy(&leaf)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn broadcast_flattened_prefix_with_treedef(
    prefix_leaves: &[RustTreeValue],
    prefix_treedef: &RustTreeDef,
    full_treedef: &RustTreeDef,
) -> Result<Vec<RustTreeValue>, SourceError> {
    let mut ret = Vec::with_capacity(full_treedef.num_leaves());
    fn broadcast_rec(
        prefix_leaves: &[RustTreeValue],
        leaf_start: usize,
        leaf_end: usize,
        prefix_td: &RustTreeDef,
        full_td: &RustTreeDef,
        ret: &mut Vec<RustTreeValue>,
    ) -> Result<(), SourceError> {
        if prefix_td.is_strict_leaf() {
            if leaf_end - leaf_start != 1 {
                return Err(SourceError::new(
                    SourceErrorClass::AssertionError,
                    "prefix leaf slice must have length 1",
                ));
            }
            for _ in 0..full_td.num_leaves() {
                ret.push(Arc::clone(&prefix_leaves[leaf_start]));
            }
            return Ok(());
        }
        if full_td.is_strict_leaf() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "`prefix_treedef` is not a prefix of `full_treedef`",
            ));
        }
        let p_data = prefix_td.node_data();
        let f_data = full_td.node_data();
        if p_data != f_data {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("expected {f_data:?}, got {p_data:?}"),
            ));
        }
        let p_children = prefix_td.children();
        let f_children = full_td.children();
        if p_children.len() != f_children.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "prefix child count mismatch",
            ));
        }
        let mut prefix_i = leaf_start;
        for (p_child, f_child) in p_children.iter().zip(f_children.iter()) {
            let n = p_child.num_leaves();
            broadcast_rec(prefix_leaves, prefix_i, prefix_i + n, p_child, f_child, ret)?;
            prefix_i += n;
        }
        Ok(())
    }
    broadcast_rec(
        prefix_leaves,
        0,
        prefix_leaves.len(),
        prefix_treedef,
        full_treedef,
        &mut ret,
    )?;
    Ok(ret)
}

pub fn broadcast_prefix(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<RustTreeValue>, SourceError> {
    let (prefix_leaves, prefix_td) = tree_flatten(prefix_tree, is_leaf)?;
    let full_td = tree_structure(full_tree, None)?;
    broadcast_flattened_prefix_with_treedef(&prefix_leaves, &prefix_td, &full_td)
}

pub fn prefix_errors(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<String>, SourceError> {
    let (_, prefix_td) = tree_flatten(prefix_tree, is_leaf)?;
    let (_, full_td) = tree_flatten(full_tree, None)?;
    let mut errors = Vec::new();
    fn collect_errors(
        prefix_td: &RustTreeDef,
        full_td: &RustTreeDef,
        path: &str,
        errors: &mut Vec<String>,
    ) {
        if prefix_td.is_strict_leaf() {
            return;
        }
        if full_td.is_strict_leaf() {
            errors.push(format!(
                "pytree at {path} is a leaf in the full tree, but the prefix has node {:?}",
                prefix_td.node_data().map(|(k, _)| k)
            ));
            return;
        }
        let p_data = prefix_td.node_data();
        let f_data = full_td.node_data();
        if p_data != f_data {
            errors.push(format!(
                "pytree node mismatch at {path}: expected {f_data:?}, got {p_data:?}"
            ));
            return;
        }
        let p_children = prefix_td.children();
        let f_children = full_td.children();
        if p_children.len() != f_children.len() {
            errors.push(format!(
                "pytree arity mismatch at {path}: expected {} children, got {}",
                f_children.len(),
                p_children.len()
            ));
            return;
        }
        for (i, (pc, fc)) in p_children.iter().zip(f_children.iter()).enumerate() {
            let child_path = format!("{path}[{i}]");
            collect_errors(pc, fc, &child_path, errors);
        }
    }
    collect_errors(&prefix_td, &full_td, "root", &mut errors);
    Ok(errors)
}

/// A structural difference reported by [`equality_errors`].
pub type EqualityError = (KeyPath, String, String, String);

#[derive(Debug)]
struct EqualityLeaf;

#[derive(Clone, Debug, Eq, PartialEq)]
enum EqualityTypeKind {
    None,
    Tuple,
    List,
    Dict,
    Custom(TypeId),
    Leaf(TypeId),
}

struct EqualityTask {
    path: KeyPath,
    tree1: RustTreeValue,
    tree2: RustTreeValue,
}

/// Lazy structural-difference iterator matching source generator evaluation.
pub struct EqualityErrors<'a> {
    tasks: Vec<EqualityTask>,
    is_leaf: Option<&'a dyn Fn(&RustTreeValue) -> bool>,
}

impl EqualityErrors<'_> {
    fn fail(&mut self, error: SourceError) -> Option<Result<EqualityError, SourceError>> {
        self.tasks.clear();
        Some(Err(error))
    }
}

impl Iterator for EqualityErrors<'_> {
    type Item = Result<EqualityError, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let EqualityTask { path, tree1, tree2 } = self.tasks.pop()?;
            let td1 = match tree_structure(&tree1, self.is_leaf) {
                Ok(treedef) => treedef,
                Err(error) => return self.fail(error),
            };
            let strict1 = td1.is_strict_leaf();
            let td2 = if strict1 {
                match tree_structure(&tree2, self.is_leaf) {
                    Ok(treedef) => Some(treedef),
                    Err(error) => return self.fail(error),
                }
            } else {
                None
            };
            if strict1 && td2.as_ref().is_some_and(RustTreeDef::is_strict_leaf) {
                continue;
            }

            let type1 = equality_type_kind(&tree1);
            let type2 = equality_type_kind(&tree2);
            if type1 != type2 {
                return Some(Ok((
                    path,
                    equality_type_label(&tree1, Some(&td1)),
                    equality_type_label(&tree2, td2.as_ref()),
                    "their Python types differ".to_owned(),
                )));
            }

            if let (Some((name1, len1)), Some((name2, len2))) =
                (equality_sequence_len(&tree1), equality_sequence_len(&tree2))
                && len1 != len2
            {
                return Some(Ok((
                    path,
                    format!("{name1} of length {len1}"),
                    format!("{name2} of length {len2}"),
                    "the lengths do not match".to_owned(),
                )));
            }

            let (children1, metadata1) = match flatten_one_level(&tree1) {
                Ok(level) => level,
                Err(error) => return self.fail(error),
            };
            let (children2, metadata2) = match flatten_one_level(&tree2) {
                Ok(level) => level,
                Err(error) => return self.fail(error),
            };
            let keys1 = match equality_child_keys(&tree1) {
                Ok(keys) => keys,
                Err(error) => return self.fail(error),
            };
            let keys2 = match equality_child_keys(&tree2) {
                Ok(keys) => keys,
                Err(error) => return self.fail(error),
            };
            let label1 = equality_type_label(&tree1, Some(&td1));
            let label2 = equality_type_label(&tree2, td2.as_ref());
            if children1.len() != children2.len() {
                let mut diff = Vec::new();
                for key in keys1.iter().chain(keys2.iter()) {
                    if !keys1.contains(key) || !keys2.contains(key) {
                        let rendered = equality_key_repr(key);
                        if !diff.contains(&rendered) {
                            diff.push(rendered);
                        }
                    }
                }
                let explanation = if diff.is_empty() {
                    "the numbers of children do not match".to_owned()
                } else {
                    format!(
                        "the numbers of children do not match, with the symmetric difference of key sets: {{{}}}",
                        diff.join(" ")
                    )
                };
                return Some(Ok((
                    path,
                    format!(
                        "{label1} with {} child{}",
                        children1.len(),
                        if children1.len() == 1 { "" } else { "ren" }
                    ),
                    format!(
                        "{label2} with {} child{}",
                        children2.len(),
                        if children2.len() == 1 { "" } else { "ren" }
                    ),
                    explanation,
                )));
            }
            if metadata1 != metadata2 {
                return Some(Ok((
                    path,
                    format!("{label1} with pytree metadata {}", metadata1.repr_str()),
                    format!("{label2} with pytree metadata {}", metadata2.repr_str()),
                    "the pytree node metadata does not match".to_owned(),
                )));
            }
            if keys1 != keys2 {
                return self.fail(SourceError::new(
                    SourceErrorClass::AssertionError,
                    format!("equal pytree nodes gave different tree keys: {keys1:?} and {keys2:?}"),
                ));
            }
            for ((key, child1), child2) in keys1.into_iter().zip(children1).zip(children2).rev() {
                let mut child_path = path.clone();
                child_path.push(key);
                self.tasks.push(EqualityTask {
                    path: child_path,
                    tree1: child1,
                    tree2: child2,
                });
            }
        }
    }
}

fn equality_type_kind(value: &RustTreeValue) -> EqualityTypeKind {
    let any = &**value as &dyn Any;
    if any.is::<RustTreeNone>() || any.is::<()>() {
        EqualityTypeKind::None
    } else if any.is::<RustTreeTuple>() || any.is::<JaxprTuple>() {
        EqualityTypeKind::Tuple
    } else if any.is::<RustTreeList>() || any.is::<Vec<RustTreeValue>>() {
        EqualityTypeKind::List
    } else if any.is::<RustTreeDict>() || any.is::<IndexMap<String, RustTreeValue>>() {
        EqualityTypeKind::Dict
    } else if default_registry().is_node(any.type_id()) {
        EqualityTypeKind::Custom(any.type_id())
    } else {
        EqualityTypeKind::Leaf(any.type_id())
    }
}

fn equality_type_label(value: &RustTreeValue, treedef: Option<&RustTreeDef>) -> String {
    if (&**value as &dyn Any).is::<EqualityLeaf>() {
        return "pytree leaf".to_owned();
    }
    match equality_type_kind(value) {
        EqualityTypeKind::None => "<class 'NoneType'>".to_owned(),
        EqualityTypeKind::Tuple => "<class 'tuple'>".to_owned(),
        EqualityTypeKind::List => "<class 'list'>".to_owned(),
        EqualityTypeKind::Dict => "<class 'dict'>".to_owned(),
        EqualityTypeKind::Custom(type_id) => {
            let name = treedef
                .and_then(|td| td.nodes.last())
                .and_then(|node| node.custom_name.clone())
                .or_else(|| {
                    default_registry()
                        .custom_registration(type_id)
                        .map(|reg| reg.type_name)
                })
                .unwrap_or_else(|| "custom RustTree node".to_owned());
            format!("<class '{name}'>")
        }
        EqualityTypeKind::Leaf(_) => format!(
            "<class '{}'>",
            std::any::type_name_of_val(&**value as &dyn Any)
        ),
    }
}

fn equality_sequence_len(value: &RustTreeValue) -> Option<(&'static str, usize)> {
    let any = &**value as &dyn Any;
    if let Some(tuple) = any.downcast_ref::<RustTreeTuple>() {
        Some(("tuple", tuple.0.len()))
    } else if let Some(tuple) = any.downcast_ref::<JaxprTuple>() {
        Some(("tuple", tuple.items().len()))
    } else if let Some(list) = any.downcast_ref::<RustTreeList>() {
        Some(("list", list.0.len()))
    } else {
        any.downcast_ref::<Vec<RustTreeValue>>()
            .map(|list| ("list", list.len()))
    }
}

fn equality_key_repr(key: &KeyEntry) -> String {
    match key {
        KeyEntry::Dict(key) => python_repr(&key.key),
        KeyEntry::Sequence(key) => key.idx.to_string(),
        KeyEntry::GetAttr(key) => python_repr(&key.name),
        KeyEntry::FlattenedIndex(key) => key.key.to_string(),
        KeyEntry::Custom(key) => key.clone(),
    }
}

fn equality_child_keys(value: &RustTreeValue) -> Result<Vec<KeyEntry>, SourceError> {
    let treedef = tree_structure(value, None)?;
    if treedef.is_strict_leaf() {
        return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
    }
    let (pairs, _) = flatten_one_level_with_keys(value)?;
    Ok(pairs.into_iter().map(|(key, _)| key).collect())
}
/// Lazily describe structural differences between two Rust PyTrees.
pub fn equality_errors<'a>(
    tree1: &RustTreeValue,
    tree2: &RustTreeValue,
    is_leaf: Option<&'a dyn Fn(&RustTreeValue) -> bool>,
) -> EqualityErrors<'a> {
    EqualityErrors {
        tasks: vec![EqualityTask {
            path: Vec::new(),
            tree1: Arc::clone(tree1),
            tree2: Arc::clone(tree2),
        }],
        is_leaf,
    }
}

/// Eagerly unflatten treedefs, then lazily describe their differences.
pub fn equality_errors_pytreedef(
    tree1: &RustTreeDef,
    tree2: &RustTreeDef,
) -> Result<EqualityErrors<'static>, SourceError> {
    let leaf = Arc::new(EqualityLeaf) as RustTreeValue;
    let tree1 = tree1.unflatten(vec![Arc::clone(&leaf); tree1.num_leaves()])?;
    let tree2 = tree2.unflatten(vec![Arc::clone(&leaf); tree2.num_leaves()])?;
    Ok(equality_errors(&tree1, &tree2, None))
}
pub fn tree_broadcast(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeValue, SourceError> {
    let (leaves, prefix_td) = tree_flatten(prefix_tree, is_leaf)?;
    let full_td = tree_structure(full_tree, None)?;
    let mut result = Vec::with_capacity(full_td.num_leaves());
    for (x, subtree) in leaves.into_iter().zip(prefix_td.flatten_up_to(full_tree)?) {
        let count = tree_structure(&subtree, None)?.num_leaves();
        for _ in 0..count {
            result.push(Arc::clone(&x));
        }
    }
    full_td.unflatten(result)
}

/// Thin adapter connecting a Rust RustTree value to [`DebugInfo::set_result_paths`].
pub struct RustTreeKeyPaths<'a>(pub &'a RustTreeValue);

impl KeyPathProvider for RustTreeKeyPaths<'_> {
    fn generate_key_paths(&self) -> Result<Vec<String>, SourceError> {
        Ok(generate_key_paths(self.0, None)?
            .into_iter()
            .map(|(kp, _)| keystr(&kp, false, ""))
            .collect())
    }
}

// Compatibility aliases preserving upstream `PyTree*` names while `RustTree*` is canonical.
// `pub use` re-exports both type and value (tuple struct constructor) namespaces.
pub use self::RustTree as PyTree;
pub use self::RustTreeAux as PyTreeAux;
pub use self::RustTreeAuxValue as PyTreeAuxValue;
pub use self::RustTreeClassRegistration as PyTreeClassRegistration;
pub use self::RustTreeDataclass as PyTreeDataclass;
pub use self::RustTreeDataclassAux as PyTreeDataclassAux;
pub use self::RustTreeDataclassField as PyTreeDataclassField;
pub use self::RustTreeDataclassFieldValue as PyTreeDataclassFieldValue;
pub use self::RustTreeDataclassMetadataRegistration as PyTreeDataclassMetadataRegistration;
pub use self::RustTreeDef as PyTreeDef;
pub use self::RustTreeDict as PyTreeDict;
pub use self::RustTreeKeyPaths as PyTreeKeyPaths;
pub use self::RustTreeList as PyTreeList;
pub use self::RustTreeNodeClass as PyTreeNodeClass;
pub use self::RustTreeNodeKind as PyTreeNodeKind;
pub use self::RustTreeNodeSpec as PyTreeNodeSpec;
pub use self::RustTreeNone as PyTreeNone;
pub use self::RustTreeRegistry as PyTreeRegistry;
pub use self::RustTreeTuple as PyTreeTuple;
pub use self::RustTreeValue as PyTreeValue;
pub use self::RustTreeWithKeysClass as PyTreeWithKeysClass;
