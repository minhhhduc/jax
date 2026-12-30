//! Rust-side orchestration for `jax._src.config`.
//!
//! Storage is supplied by an injected native provider. This module owns the
//! option registry, source parsers, hooks, and scoped guards; it does not
//! implement a second process-global store or a second TLS layer.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::hash::Hash;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

pub use crate::_src::core::SourceErrorClass;
pub use crate::_src::dtypes::{ExplicitX64Mode, NumpyDtypePromotion};
use crate::_src::linear_util::property;
use jaxlib::python_compat::{integer_to_string, parse_decimal_integer, python_repr};

pub mod native;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConfigMetadata {
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
}

/// `Unset` is distinct from a valid native value representing Python `None`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NativeSlot<V> {
    Unset,
    Value(V),
}

/// Native storage and snapshot operations. A concrete adapter owns all
/// global/TLS storage and must preserve opaque value identity.
pub trait NativeConfigProvider: 'static {
    type Value: Clone + 'static;
    type Id: Copy + Eq + Hash + 'static;
    type Error: Error + 'static;

    fn register(
        &self,
        name: &str,
        default: Self::Value,
        metadata: ConfigMetadata,
    ) -> Result<Self::Id, Self::Error>;
    fn is_none(&self, value: &Self::Value) -> bool;
    fn get(&self, id: Self::Id) -> Result<Self::Value, Self::Error>;
    fn get_global(&self, id: Self::Id) -> Result<Self::Value, Self::Error>;
    fn get_local(&self, id: Self::Id) -> Result<NativeSlot<Self::Value>, Self::Error>;
    fn set_global(&self, id: Self::Id, value: Self::Value) -> Result<(), Self::Error>;
    fn set_local(&self, id: Self::Id, value: NativeSlot<Self::Value>) -> Result<(), Self::Error>;
    fn swap_local(
        &self,
        id: Self::Id,
        value: NativeSlot<Self::Value>,
    ) -> Result<NativeSlot<Self::Value>, Self::Error>;

    fn jit_configs(&self) -> Result<Vec<Self::Value>, Self::Error>;
    fn jit_config_names(&self) -> Result<Vec<String>, Self::Error>;
    fn trace_context(&self) -> Result<Vec<Self::Value>, Self::Error>;
    fn trace_context_names(&self) -> Result<Vec<String>, Self::Error>;
    fn jaxpr_eqn_ctx_vals(&self) -> Result<Vec<Self::Value>, Self::Error>;
    fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, Self::Error>;
    fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<Self::Value>],
    ) -> Result<Vec<NativeSlot<Self::Value>>, Self::Error>;
    fn set_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<Self::Value>],
    ) -> Result<(), Self::Error>;
}

#[derive(Clone, Debug)]
pub struct ConfigParseError {
    pub message: String,
    source: Option<Arc<dyn Error + Send + Sync>>,
    source_class: Option<SourceErrorClass>,
}

impl ConfigParseError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
            source_class: None,
        }
    }
    pub fn with_source<E>(message: impl Into<String>, source: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self {
            message: message.into(),
            source: Some(Arc::new(source)),
            source_class: None,
        }
    }

    pub fn with_class(class: SourceErrorClass, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
            source_class: Some(class),
        }
    }

    pub const fn source_class(&self) -> Option<SourceErrorClass> {
        self.source_class
    }
}

impl fmt::Display for ConfigParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}
impl Error for ConfigParseError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source
            .as_deref()
            .map(|error| error as &(dyn Error + 'static))
    }
}

#[derive(Clone, Debug)]
pub struct ConfigHookError {
    pub message: String,
    source: Option<Arc<dyn Error + Send + Sync>>,
}

impl ConfigHookError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }
    pub fn with_source<E>(message: impl Into<String>, source: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self {
            message: message.into(),
            source: Some(Arc::new(source)),
        }
    }
}
impl fmt::Display for ConfigHookError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}
impl Error for ConfigHookError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source
            .as_deref()
            .map(|error| error as &(dyn Error + 'static))
    }
}

/// A typed convenience codec. The source-facing API remains raw; this trait
/// only provides explicit typed read/write helpers for values with a verified
/// native representation.
pub trait NativeConfigCodec<P: NativeConfigProvider, T: Clone + 'static> {
    fn encode(value: T) -> Result<P::Value, ConfigParseError>;
    fn decode(value: P::Value) -> Result<T, ConfigParseError>;
}

pub type NativeParser<P> = Arc<
    dyn Fn(
        <P as NativeConfigProvider>::Value,
    ) -> Result<<P as NativeConfigProvider>::Value, ConfigParseError>,
>;
pub type GlobalHook<P> =
    Arc<dyn Fn(<P as NativeConfigProvider>::Value) -> Result<(), ConfigHookError>>;
pub type ThreadHook<P> =
    Arc<dyn Fn(Option<<P as NativeConfigProvider>::Value>) -> Result<(), ConfigHookError>>;
pub type BoolValidator<P> =
    Arc<dyn Fn(&<P as NativeConfigProvider>::Value) -> Result<(), ConfigParseError>>;
pub type EnumValidator<E> = Arc<dyn Fn(&E) -> Result<(), ConfigParseError>>;
pub type ConfigValues<P> = Vec<(String, <P as NativeConfigProvider>::Value)>;

impl<P, T> NativeConfigCodec<P, T> for T
where
    P: NativeConfigProvider,
    T: Clone + 'static,
    P::Value: From<T> + TryInto<T>,
    <P::Value as TryInto<T>>::Error: Error + Send + Sync + fmt::Display + 'static,
{
    fn encode(value: T) -> Result<P::Value, ConfigParseError> {
        Ok(P::Value::from(value))
    }

    fn decode(value: P::Value) -> Result<T, ConfigParseError> {
        value
            .try_into()
            .map_err(|error| ConfigParseError::with_source("native value conversion failed", error))
    }
}

pub enum ConfigError<E> {
    Provider(E),
    Parse(ConfigParseError),
    Hook(ConfigHookError),
    UnknownOption(String),
    DuplicateOption(String),
    ContextManagerRead(String),
    MissingContextValue(String),
    AlreadyEntered,
    NotEntered,
    UserContextNotEntered,
    ThreadViolation,
}

impl<E: fmt::Debug> fmt::Debug for ConfigError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(value) => formatter.debug_tuple("Provider").field(value).finish(),
            Self::Parse(value) => formatter.debug_tuple("Parse").field(value).finish(),
            Self::Hook(value) => formatter.debug_tuple("Hook").field(value).finish(),
            Self::UnknownOption(value) => {
                formatter.debug_tuple("UnknownOption").field(value).finish()
            }
            Self::DuplicateOption(value) => formatter
                .debug_tuple("DuplicateOption")
                .field(value)
                .finish(),
            Self::ContextManagerRead(value) => formatter
                .debug_tuple("ContextManagerRead")
                .field(value)
                .finish(),
            Self::MissingContextValue(value) => formatter
                .debug_tuple("MissingContextValue")
                .field(value)
                .finish(),
            Self::AlreadyEntered => formatter.write_str("AlreadyEntered"),
            Self::NotEntered => formatter.write_str("NotEntered"),
            Self::UserContextNotEntered => formatter.write_str("UserContextNotEntered"),
            Self::ThreadViolation => formatter.write_str("ThreadViolation"),
        }
    }
}

impl<E: fmt::Display> fmt::Display for ConfigError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(value) => write!(formatter, "native config provider: {value}"),
            Self::Parse(value) => value.fmt(formatter),
            Self::Hook(value) => value.fmt(formatter),
            Self::UnknownOption(name) => write!(formatter, "Unrecognized config option: {name}"),
            Self::DuplicateOption(name) => {
                write!(formatter, "Config option {name} already defined")
            }
            Self::ContextManagerRead(name) => write!(
                formatter,
                "For flags with a corresponding contextmanager, read their value via e.g. `config.{name}` rather than `config.FLAGS.{name}`."
            ),
            Self::MissingContextValue(name) => write!(
                formatter,
                "Context manager for {name} config option requires an argument representing the new value for the config option."
            ),
            Self::AlreadyEntered => {
                formatter.write_str("config context manager is already entered")
            }
            Self::NotEntered => formatter.write_str("config context manager is not entered"),
            Self::UserContextNotEntered => {
                formatter.write_str("'UserContext' object has no attribute '_prev_value'")
            }
            Self::ThreadViolation => {
                formatter.write_str("config context manager used from a different thread")
            }
        }
    }
}
impl<E: Error + 'static> Error for ConfigError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Provider(error) => Some(error),
            Self::Parse(error) => Some(error),
            Self::Hook(error) => Some(error),
            _ => None,
        }
    }
}

impl<E> ConfigError<E> {
    pub const fn source_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::Parse(error) => error.source_class(),
            Self::UserContextNotEntered => Some(SourceErrorClass::AttributeError),
            _ => None,
        }
    }
}

/// Callback protocol for a source `Flag`. The callback receives an Arc handle
/// to the exact value submitted to `_set`, not a later value read from state.
pub trait FlagHook<T: ?Sized> {
    fn call(&self, value: Arc<T>) -> Result<(), ConfigHookError>;
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoFlagHook;

impl<T: ?Sized> FlagHook<T> for NoFlagHook {
    fn call(&self, _value: Arc<T>) -> Result<(), ConfigHookError> {
        Ok(())
    }
}

impl<T: ?Sized, F> FlagHook<T> for F
where
    F: Fn(Arc<T>) -> Result<(), ConfigHookError>,
{
    fn call(&self, value: Arc<T>) -> Result<(), ConfigHookError> {
        self(value)
    }
}

struct FlagInner<T: ?Sized, H> {
    name: String,
    value: Mutex<Arc<T>>,
    hook: H,
}

/// A Python-free source `Flag` value holder. Cloning aliases the mutable value
/// and hook; it never clones the stored generic value.
pub struct Flag<T: ?Sized, H = NoFlagHook> {
    inner: Arc<FlagInner<T, H>>,
}

impl<T: ?Sized, H> Clone for Flag<T, H> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: ?Sized> Flag<T, NoFlagHook> {
    pub fn new(name: impl Into<String>, default: Arc<T>) -> Self {
        Self {
            inner: Arc::new(FlagInner {
                name: name.into(),
                value: Mutex::new(default),
                hook: NoFlagHook,
            }),
        }
    }
}

impl<T: ?Sized, H> Flag<T, H>
where
    H: FlagHook<T>,
{
    pub fn with_hook(
        name: impl Into<String>,
        default: Arc<T>,
        hook: H,
    ) -> Result<Self, ConfigHookError> {
        let flag = Self {
            inner: Arc::new(FlagInner {
                name: name.into(),
                value: Mutex::new(Arc::clone(&default)),
                hook,
            }),
        };
        flag.inner.hook.call(default)?;
        Ok(flag)
    }

    pub fn name(&self) -> &str {
        &self.inner.name
    }

    pub fn value(&self) -> Arc<T> {
        self.inner
            .value
            .lock()
            .expect("flag value poisoned")
            .clone()
    }

    /// Source `Flag._set`: publish first, then invoke the private hook.
    pub fn _set(&self, incoming: Arc<T>) -> Result<(), ConfigHookError> {
        let old = {
            let mut value = self.inner.value.lock().expect("flag value poisoned");
            std::mem::replace(&mut *value, Arc::clone(&incoming))
        };
        drop(old);
        self.inner.hook.call(incoming)
    }
}

impl<T: ?Sized, H> SourceTruthiness for Flag<T, H> {
    fn source_truthy(&self) -> Result<bool, ConfigParseError> {
        Err(ConfigParseError::with_class(
            SourceErrorClass::TypeError,
            "bool() not supported for instances of type 'Flag' (did you mean to use 'Flag.value' instead?)",
        ))
    }
}

pub fn flag<T: ?Sized>(name: impl Into<String>, default: Arc<T>) -> Flag<T> {
    Flag::new(name, default)
}

pub fn flag_with_hook<T: ?Sized, H>(
    name: impl Into<String>,
    default: Arc<T>,
    hook: H,
) -> Result<Flag<T, H>, ConfigHookError>
where
    H: FlagHook<T>,
{
    Flag::with_hook(name, default, hook)
}

struct FlagEntry<P: NativeConfigProvider, H> {
    flag: Flag<P::Value, H>,
    _provider: PhantomData<fn() -> P>,
}

impl<P, H> EntryOps<P> for FlagEntry<P, H>
where
    P: NativeConfigProvider,
    P::Value: Clone + 'static,
    H: FlagHook<P::Value> + Send + Sync + 'static,
{
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.flag._set(Arc::new(value)).map_err(ConfigError::Hook)
    }

    fn read_native(&self) -> Result<P::Value, ConfigError<P::Error>> {
        Ok((*self.flag.value()).clone())
    }
}

fn register_flag<P, D, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    option_type: &'static str,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    let name = name.into();
    config.add_option(
        name.clone(),
        flag(name, Arc::new(default.into())),
        option_type,
        meta_args,
        meta_kwargs,
    )
}

fn register_flag_with_hook<P, D, H, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    hook: H,
    option_type: &'static str,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value, H>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    H: FlagHook<P::Value> + Send + Sync + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    let name = name.into();
    let holder =
        flag_with_hook(name.clone(), Arc::new(default.into()), hook).map_err(ConfigError::Hook)?;
    config.add_option(name, holder, option_type, meta_args, meta_kwargs)
}

pub fn bool_flag<P, D, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    register_flag(config, name, default, "bool", meta_args, meta_kwargs)
}

pub fn int_flag<P, D, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    register_flag(config, name, default, "int", meta_args, meta_kwargs)
}

pub fn float_flag<P, D, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    register_flag(config, name, default, "float", meta_args, meta_kwargs)
}

pub fn string_flag<P, D, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    register_flag(config, name, default, "str", meta_args, meta_kwargs)
}

pub fn enum_flag<P, D, A, K>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    meta_args: A,
    meta_kwargs: K,
) -> Result<Flag<P::Value>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: Clone + 'static,
    A: Any + Send + Sync + 'static,
    K: Any + Send + Sync + 'static,
{
    register_flag(config, name, default, "enum", meta_args, meta_kwargs)
}

macro_rules! define_flag_with_hook {
    ($name:ident, $type_name:literal) => {
        pub fn $name<P, D, H, A, K>(
            config: &Config<P>,
            name: impl Into<String>,
            default: D,
            hook: H,
            meta_args: A,
            meta_kwargs: K,
        ) -> Result<Flag<P::Value, H>, ConfigError<P::Error>>
        where
            P: NativeConfigProvider,
            D: Into<P::Value>,
            P::Value: Clone + 'static,
            H: FlagHook<P::Value> + Send + Sync + 'static,
            A: Any + Send + Sync + 'static,
            K: Any + Send + Sync + 'static,
        {
            register_flag_with_hook(
                config,
                name,
                default,
                hook,
                $type_name,
                meta_args,
                meta_kwargs,
            )
        }
    };
}

define_flag_with_hook!(bool_flag_with_hook, "bool");
define_flag_with_hook!(int_flag_with_hook, "int");
define_flag_with_hook!(float_flag_with_hook, "float");
define_flag_with_hook!(string_flag_with_hook, "str");
define_flag_with_hook!(enum_flag_with_hook, "enum");

pub struct Config<P: NativeConfigProvider> {
    provider: Arc<P>,
    registry: Mutex<Registry<P>>,
}

struct Registry<P: NativeConfigProvider> {
    entries: HashMap<String, Arc<dyn EntryOps<P>>>,
    order: Vec<String>,
    metadata: HashMap<String, ConfigMetadata>,
    option_type: HashMap<String, String>,
    option_help: HashMap<String, String>,
    option_extra_description: HashMap<String, String>,
    option_meta_args: HashMap<String, Arc<dyn Any + Send + Sync>>,
    option_meta_kwargs: HashMap<String, Arc<dyn Any + Send + Sync>>,
    contextmanager_flags: HashSet<String>,
}

impl<P: NativeConfigProvider> Registry<P> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: Vec::new(),
            metadata: HashMap::new(),
            option_type: HashMap::new(),
            option_help: HashMap::new(),
            option_extra_description: HashMap::new(),
            option_meta_args: HashMap::new(),
            option_meta_kwargs: HashMap::new(),
            contextmanager_flags: HashSet::new(),
        }
    }
}

impl<P: NativeConfigProvider> Config<P> {
    pub fn new(provider: Arc<P>) -> Self {
        Self {
            provider,
            registry: Mutex::new(Registry::new()),
        }
    }

    pub fn provider(&self) -> &Arc<P> {
        &self.provider
    }

    pub fn register_state(
        &self,
        name: impl Into<String>,
        default: P::Value,
        options: StateOptions<P>,
    ) -> Result<State<P>, ConfigError<P::Error>> {
        self.register_state_impl(name, default, options, true, true)
    }

    fn register_state_raw_default(
        &self,
        name: impl Into<String>,
        default: P::Value,
        options: StateOptions<P>,
    ) -> Result<State<P>, ConfigError<P::Error>> {
        self.register_state_impl(name, default, options, false, false)
    }

    fn register_state_impl(
        &self,
        name: impl Into<String>,
        default: P::Value,
        options: StateOptions<P>,
        parse_default: bool,
        check_duplicate_before: bool,
    ) -> Result<State<P>, ConfigError<P::Error>> {
        let name = name.into();
        let mut registry = self.registry.lock().expect("config registry poisoned");
        if check_duplicate_before
            && (registry.entries.contains_key(&name) || registry.option_type.contains_key(&name))
        {
            return Err(ConfigError::DuplicateOption(name));
        }
        if options.contextmanager_flag {
            registry.contextmanager_flags.insert(name.clone());
        }
        drop(registry);
        let parser = options.parser.unwrap_or_else(|| Arc::new(Ok));
        let parsed_default = if parse_default {
            parser(default).map_err(ConfigError::Parse)?
        } else {
            default
        };
        let id = self
            .provider
            .register(&name, parsed_default.clone(), options.metadata)
            .map_err(ConfigError::Provider)?;
        let state = State {
            inner: Arc::new(StateInner {
                provider: Arc::clone(&self.provider),
                id,
                name: name.clone(),
                parser,
                global_hook: Mutex::new(options.global_hook),
                thread_local_hook: Mutex::new(options.thread_local_hook),
                default_context_manager_value: options.default_context_manager_value,
            }),
        };
        let hook = state
            .inner
            .global_hook
            .lock()
            .expect("config global hook poisoned")
            .clone();
        if let Some(hook) = hook {
            hook(parsed_default).map_err(ConfigError::Hook)?;
        }
        let mut registry = self.registry.lock().expect("config registry poisoned");
        if registry.entries.contains_key(&name) || registry.option_type.contains_key(&name) {
            return Err(ConfigError::DuplicateOption(name));
        }
        registry.order.push(name.clone());
        registry.metadata.insert(name.clone(), options.metadata);
        registry.entries.insert(name, state.inner.clone());
        Ok(state)
    }

    pub fn remove_contextmanager_flag(&self, name: &str) {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .contextmanager_flags
            .remove(name);
    }

    pub fn update(&self, name: &str, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.entry(name)?.update_native(value)
    }

    pub fn read(&self, name: &str) -> Result<P::Value, ConfigError<P::Error>> {
        let registry = self.registry.lock().expect("config registry poisoned");
        if registry.contextmanager_flags.contains(name) {
            return Err(ConfigError::ContextManagerRead(name.to_owned()));
        }
        let entry = registry
            .entries
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))?;
        drop(registry);
        entry.read_native()
    }

    pub fn read_current(&self, name: &str) -> Result<P::Value, ConfigError<P::Error>> {
        self.entry(name)?.read_native()
    }

    pub fn values(&self) -> Result<ConfigValues<P>, ConfigError<P::Error>> {
        let registry = self.registry.lock().expect("config registry poisoned");
        let entries = registry
            .order
            .iter()
            .map(|name| (name.clone(), registry.entries[name].clone()))
            .collect::<Vec<_>>();
        drop(registry);
        entries
            .into_iter()
            .map(|(name, entry)| entry.read_native().map(|value| (name, value)))
            .collect()
    }

    pub fn metadata(&self, name: &str) -> Result<ConfigMetadata, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .metadata
            .get(name)
            .copied()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }

    /// Source option help retained by the bounded registry adapter.
    pub fn option_help(&self, name: &str) -> Result<String, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .option_help
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }

    pub fn option_type(&self, name: &str) -> Result<String, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .option_type
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }

    /// Source option extra description retained by the bounded registry adapter.
    pub fn option_extra_description(&self, name: &str) -> Result<String, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .option_extra_description
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }

    fn record_option_metadata(
        &self,
        name: &str,
        option_type: String,
        help: String,
        extra_description: String,
    ) {
        let mut registry = self.registry.lock().expect("config registry poisoned");
        registry.option_type.insert(name.to_owned(), option_type);
        registry.option_help.insert(name.to_owned(), help);
        registry
            .option_extra_description
            .insert(name.to_owned(), extra_description);
    }

    /// Source `Config.add_option`: register an aliasable raw provider-value
    /// holder and keep its complete metadata. Flags intentionally do not
    /// validate or coerce values when they are updated.
    pub fn add_option<H, A, K>(
        &self,
        name: impl Into<String>,
        holder: Flag<P::Value, H>,
        option_type: impl Into<String>,
        meta_args: A,
        meta_kwargs: K,
    ) -> Result<Flag<P::Value, H>, ConfigError<P::Error>>
    where
        P::Value: Clone + 'static,
        H: FlagHook<P::Value> + Send + Sync + 'static,
        A: Any + Send + Sync + 'static,
        K: Any + Send + Sync + 'static,
    {
        let name = name.into();
        let option_type = option_type.into();
        let meta_args: Arc<dyn Any + Send + Sync> = Arc::new(meta_args);
        let meta_kwargs: Arc<dyn Any + Send + Sync> = Arc::new(meta_kwargs);
        let entry: Arc<dyn EntryOps<P>> = Arc::new(FlagEntry {
            flag: holder.clone(),
            _provider: PhantomData,
        });
        let mut registry = self.registry.lock().expect("config registry poisoned");
        if registry.entries.contains_key(&name) || registry.option_type.contains_key(&name) {
            return Err(ConfigError::DuplicateOption(name));
        }
        registry.option_type.insert(name.clone(), option_type);
        registry.option_help.insert(name.clone(), String::new());
        registry
            .option_extra_description
            .insert(name.clone(), String::new());
        registry.option_meta_args.insert(name.clone(), meta_args);
        registry
            .option_meta_kwargs
            .insert(name.clone(), meta_kwargs);
        registry
            .metadata
            .insert(name.clone(), ConfigMetadata::default());
        registry.order.push(name.clone());
        registry.entries.insert(name, entry);
        Ok(holder)
    }

    pub fn option_meta_args(
        &self,
        name: &str,
    ) -> Result<Arc<dyn Any + Send + Sync>, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .option_meta_args
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }

    pub fn option_meta_kwargs(
        &self,
        name: &str,
    ) -> Result<Arc<dyn Any + Send + Sync>, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .option_meta_kwargs
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }

    pub fn jit_configs(&self) -> Result<Vec<P::Value>, ConfigError<P::Error>> {
        self.provider.jit_configs().map_err(ConfigError::Provider)
    }
    pub fn jit_config_names(&self) -> Result<Vec<String>, ConfigError<P::Error>> {
        self.provider
            .jit_config_names()
            .map_err(ConfigError::Provider)
    }
    pub fn trace_context(&self) -> Result<Vec<P::Value>, ConfigError<P::Error>> {
        self.provider.trace_context().map_err(ConfigError::Provider)
    }
    pub fn trace_context_names(&self) -> Result<Vec<String>, ConfigError<P::Error>> {
        self.provider
            .trace_context_names()
            .map_err(ConfigError::Provider)
    }
    pub fn jaxpr_eqn_ctx_vals(&self) -> Result<Vec<P::Value>, ConfigError<P::Error>> {
        self.provider
            .jaxpr_eqn_ctx_vals()
            .map_err(ConfigError::Provider)
    }
    pub fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, ConfigError<P::Error>> {
        self.provider
            .jaxpr_eqn_ctx_names()
            .map_err(ConfigError::Provider)
    }
    pub fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<P::Value>],
    ) -> Result<Vec<NativeSlot<P::Value>>, ConfigError<P::Error>> {
        self.provider
            .swap_local_jaxpr_eqn_ctx(values)
            .map_err(ConfigError::Provider)
    }
    pub fn set_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<P::Value>],
    ) -> Result<(), ConfigError<P::Error>> {
        self.provider
            .set_local_jaxpr_eqn_ctx(values)
            .map_err(ConfigError::Provider)
    }

    fn entry(&self, name: &str) -> Result<Arc<dyn EntryOps<P>>, ConfigError<P::Error>> {
        self.registry
            .lock()
            .expect("config registry poisoned")
            .entries
            .get(name)
            .cloned()
            .ok_or_else(|| ConfigError::UnknownOption(name.to_owned()))
    }
}

/// A source `make_user_context` handle backed directly by the native provider.
/// Unlike ordinary registered states this deliberately does not enter the
/// `Config` registry: repeated `user_context` registrations are source-valid.
pub struct UserConfig<P: NativeConfigProvider> {
    provider: Arc<P>,
    id: P::Id,
}

impl<P: NativeConfigProvider> Clone for UserConfig<P> {
    fn clone(&self) -> Self {
        Self {
            provider: Arc::clone(&self.provider),
            id: self.id,
        }
    }
}

impl<P: NativeConfigProvider> UserConfig<P> {
    pub fn new(provider: Arc<P>, default: P::Value) -> Result<Self, ConfigError<P::Error>> {
        let id = provider
            .register(
                "user_context",
                default,
                ConfigMetadata {
                    include_in_jit_key: true,
                    include_in_trace_context: true,
                    include_in_jaxpr_eqn_ctx: false,
                },
            )
            .map_err(ConfigError::Provider)?;
        Ok(Self { provider, id })
    }

    #[property]
    pub fn value(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.provider.get(self.id).map_err(ConfigError::Provider)
    }

    pub fn get_global(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.provider
            .get_global(self.id)
            .map_err(ConfigError::Provider)
    }

    pub fn set_global(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.provider
            .set_global(self.id, value)
            .map_err(ConfigError::Provider)
    }

    pub fn call(&self, new_value: P::Value) -> UserContext<P> {
        UserContext {
            inner: Arc::new(UserContextInner {
                provider: Arc::clone(&self.provider),
                id: self.id,
                new_value,
                previous: Mutex::new(None),
            }),
        }
    }
}

pub fn make_user_context<P: NativeConfigProvider>(
    provider: Arc<P>,
    default: P::Value,
) -> Result<UserConfig<P>, ConfigError<P::Error>> {
    UserConfig::new(provider, default)
}

struct UserContextInner<P: NativeConfigProvider> {
    provider: Arc<P>,
    id: P::Id,
    new_value: P::Value,
    previous: Mutex<Option<Arc<NativeSlot<P::Value>>>>,
}

pub struct UserContext<P: NativeConfigProvider> {
    inner: Arc<UserContextInner<P>>,
}

impl<P: NativeConfigProvider> Clone for UserContext<P> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<P: NativeConfigProvider> UserContext<P> {
    pub fn enter(&self) -> Result<(), ConfigError<P::Error>> {
        let new_value = self.inner.new_value.clone();
        let previous = self
            .inner
            .provider
            .swap_local(self.inner.id, NativeSlot::Value(new_value))
            .map_err(ConfigError::Provider)?;
        let old_previous = self
            .inner
            .previous
            .lock()
            .expect("user context previous value poisoned")
            .replace(Arc::new(previous));
        drop(old_previous);
        Ok(())
    }

    pub fn exit(&self) -> Result<(), ConfigError<P::Error>> {
        let previous = self
            .inner
            .previous
            .lock()
            .expect("user context previous value poisoned")
            .as_ref()
            .cloned()
            .ok_or(ConfigError::UserContextNotEntered)?;
        let previous = match previous.as_ref() {
            NativeSlot::Unset => NativeSlot::Unset,
            NativeSlot::Value(value) => NativeSlot::Value(value.clone()),
        };
        self.inner
            .provider
            .set_local(self.inner.id, previous)
            .map_err(ConfigError::Provider)
    }
}

pub(crate) mod registrations;
mod state_core;
mod state_parsers;
mod states;

pub use self::state_core::*;
pub use self::state_parsers::*;
pub use self::states::*;
use self::state_core::{EntryOps, StateInner};
