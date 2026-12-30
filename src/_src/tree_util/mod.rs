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
    register_dataclass, register_rusttree_node_class, register_rusttree_with_keys_class,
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
pub fn rusttree_none() -> RustTreeValue {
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

fn ensure_rusttree_class_registrations() -> Result<(), SourceError> {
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
                    "Duplicate custom RustTreeDef type registration for {}.",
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
        ensure_rusttree_class_registrations()?;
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

        ensure_rusttree_class_registrations()?;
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


mod ops_equality;
mod treedef_register;

pub use self::ops_equality::*;
pub use self::treedef_register::*;
