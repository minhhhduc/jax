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

pub use super::core::SourceErrorClass;
pub use super::dtypes::{ExplicitX64Mode, NumpyDtypePromotion};
use super::linear_util::property;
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

pub struct StateOptions<P: NativeConfigProvider> {
    pub parser: Option<NativeParser<P>>,
    pub global_hook: Option<GlobalHook<P>>,
    pub thread_local_hook: Option<ThreadHook<P>>,
    pub default_context_manager_value: Option<P::Value>,
    pub contextmanager_flag: bool,
    pub metadata: ConfigMetadata,
}

impl<P: NativeConfigProvider> Default for StateOptions<P> {
    fn default() -> Self {
        Self {
            parser: None,
            global_hook: None,
            thread_local_hook: None,
            default_context_manager_value: None,
            contextmanager_flag: false,
            metadata: ConfigMetadata::default(),
        }
    }
}

trait EntryOps<P: NativeConfigProvider> {
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>>;
    fn read_native(&self) -> Result<P::Value, ConfigError<P::Error>>;
}

struct StateInner<P: NativeConfigProvider> {
    provider: Arc<P>,
    id: P::Id,
    name: String,
    parser: NativeParser<P>,
    global_hook: Mutex<Option<GlobalHook<P>>>,
    thread_local_hook: Mutex<Option<ThreadHook<P>>>,
    default_context_manager_value: Option<P::Value>,
}

impl<P: NativeConfigProvider> EntryOps<P> for StateInner<P> {
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        let parsed = (self.parser)(value).map_err(ConfigError::Parse)?;
        self.provider
            .set_global(self.id, parsed.clone())
            .map_err(ConfigError::Provider)?;
        let hook = self
            .global_hook
            .lock()
            .expect("config global hook poisoned")
            .clone();
        if let Some(hook) = hook {
            hook(parsed).map_err(ConfigError::Hook)?;
        }
        Ok(())
    }

    fn read_native(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.provider.get(self.id).map_err(ConfigError::Provider)
    }
}

/// Raw source-compatible native state handle.
pub struct State<P: NativeConfigProvider> {
    inner: Arc<StateInner<P>>,
}

impl<P: NativeConfigProvider> Clone for State<P> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<P: NativeConfigProvider> State<P> {
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Raw native `Config::Get`, preserving the provider value.
    pub fn value(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.inner
            .provider
            .get(self.inner.id)
            .map_err(ConfigError::Provider)
    }
    pub fn get_global(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.inner
            .provider
            .get_global(self.inner.id)
            .map_err(ConfigError::Provider)
    }
    pub fn get_local(&self) -> Result<NativeSlot<P::Value>, ConfigError<P::Error>> {
        self.inner
            .provider
            .get_local(self.inner.id)
            .map_err(ConfigError::Provider)
    }

    /// Raw native `Config::SetGlobal`; it intentionally bypasses parser/hooks.
    pub fn set_global(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.inner
            .provider
            .set_global(self.inner.id, value)
            .map_err(ConfigError::Provider)
    }
    /// Source `State._set`: parser, native set, then global hook.
    pub fn set(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.update_native(value)
    }
    pub fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.inner.update_native(value)
    }
    pub fn set_local(&self, value: NativeSlot<P::Value>) -> Result<(), ConfigError<P::Error>> {
        self.inner
            .provider
            .set_local(self.inner.id, value)
            .map_err(ConfigError::Provider)
    }
    pub fn swap_local(
        &self,
        value: NativeSlot<P::Value>,
    ) -> Result<NativeSlot<P::Value>, ConfigError<P::Error>> {
        self.inner
            .provider
            .swap_local(self.inner.id, value)
            .map_err(ConfigError::Provider)
    }

    pub fn typed_value<T>(&self) -> Result<T, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        P: NativeConfigProvider,
        T: NativeConfigCodec<P, T>,
    {
        T::decode(self.value()?).map_err(ConfigError::Parse)
    }
    pub fn typed_global<T>(&self) -> Result<T, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        T::decode(self.get_global()?).map_err(ConfigError::Parse)
    }
    pub fn typed_local<T>(&self) -> Result<Option<T>, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        match self.get_local()? {
            NativeSlot::Unset => Ok(None),
            NativeSlot::Value(value) => T::decode(value).map(Some).map_err(ConfigError::Parse),
        }
    }
    pub fn set_typed<T>(&self, value: T) -> Result<(), ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        self.set(T::encode(value).map_err(ConfigError::Parse)?)
    }
    pub fn with_typed<T>(&self, value: T) -> Result<StateContextManager<P>, ConfigError<P::Error>>
    where
        T: Clone + 'static,
        T: NativeConfigCodec<P, T>,
    {
        self.with(NativeSlot::Value(
            T::encode(value).map_err(ConfigError::Parse)?,
        ))
    }
    pub fn with(
        &self,
        value: NativeSlot<P::Value>,
    ) -> Result<StateContextManager<P>, ConfigError<P::Error>> {
        let value = match value {
            NativeSlot::Unset => {
                return Err(ConfigError::MissingContextValue(self.name().to_owned()));
            }
            NativeSlot::Value(value) => (self.inner.parser)(value).map_err(ConfigError::Parse)?,
        };
        Ok(StateContextManager {
            state: self.clone(),
            new_value: value,
            previous: None,
            entered: false,
            restored: false,
            auto_drop: false,
            thread_id: thread::current().id(),
            _not_send: PhantomData,
        })
    }
    pub fn with_default(&self) -> Result<StateContextManager<P>, ConfigError<P::Error>> {
        self.with(
            self.inner
                .default_context_manager_value
                .clone()
                .map_or(NativeSlot::Unset, NativeSlot::Value),
        )
    }

    pub fn add_hooks(
        &self,
        global_hook: Option<GlobalHook<P>>,
        thread_local_hook: Option<ThreadHook<P>>,
    ) -> Result<(), ConfigError<P::Error>> {
        *self
            .inner
            .global_hook
            .lock()
            .expect("config global hook poisoned") = global_hook.clone();
        *self
            .inner
            .thread_local_hook
            .lock()
            .expect("config thread-local hook poisoned") = thread_local_hook;
        if let Some(hook) = global_hook {
            hook(self.get_global()?).map_err(ConfigError::Hook)?;
        }
        Ok(())
    }
}

impl<P: NativeConfigProvider> StateInner<P> {
    fn update_native(&self, value: P::Value) -> Result<(), ConfigError<P::Error>> {
        <Self as EntryOps<P>>::update_native(self, value)
    }
}

pub struct StateContextManager<P: NativeConfigProvider> {
    state: State<P>,
    new_value: P::Value,
    previous: Option<NativeSlot<P::Value>>,
    entered: bool,
    restored: bool,
    auto_drop: bool,
    thread_id: ThreadId,
    _not_send: PhantomData<std::rc::Rc<()>>,
}

impl<P: NativeConfigProvider> StateContextManager<P> {
    pub fn enter(&mut self) -> Result<(), ConfigError<P::Error>> {
        self.check_thread()?;
        if self.entered {
            return Err(ConfigError::AlreadyEntered);
        }
        let previous = self
            .state
            .swap_local(NativeSlot::Value(self.new_value.clone()))?;
        self.previous = Some(previous);
        self.entered = true;
        self.restored = false;
        self.auto_drop = false;
        self.call_thread_hook(NativeSlot::Value(self.new_value.clone()))?;
        self.auto_drop = true;
        Ok(())
    }

    /// Fallible restoration path. `Drop` below is necessarily best effort.
    pub fn finish(&mut self) -> Result<(), ConfigError<P::Error>> {
        self.check_thread()?;
        if !self.entered {
            return Err(ConfigError::NotEntered);
        }
        let previous = self
            .previous
            .clone()
            .expect("entered context has previous slot");
        // Disable Drop before any fallible provider or hook call. If either
        // fails, a caller may retry finish explicitly without a double restore
        // or a second panic during unwinding.
        self.auto_drop = false;
        if !self.restored {
            self.state.set_local(previous.clone())?;
            self.restored = true;
        }
        self.call_thread_hook(previous)?;
        self.entered = false;
        self.previous = None;
        Ok(())
    }

    fn call_thread_hook(&self, slot: NativeSlot<P::Value>) -> Result<(), ConfigError<P::Error>> {
        let hook = self
            .state
            .inner
            .thread_local_hook
            .lock()
            .expect("config thread-local hook poisoned")
            .clone();
        if let Some(hook) = hook {
            let value = match slot {
                NativeSlot::Unset => None,
                NativeSlot::Value(value) if self.state.inner.provider.is_none(&value) => None,
                NativeSlot::Value(value) => Some(value),
            };
            hook(value).map_err(ConfigError::Hook)?;
        }
        Ok(())
    }

    fn check_thread(&self) -> Result<(), ConfigError<P::Error>> {
        if thread::current().id() != self.thread_id {
            return Err(ConfigError::ThreadViolation);
        }
        Ok(())
    }
}

impl<P: NativeConfigProvider> Drop for StateContextManager<P> {
    fn drop(&mut self) {
        if self.entered && self.auto_drop {
            let _ = self.finish();
        }
    }
}

pub trait SourceTruthiness {
    fn source_truthy(&self) -> Result<bool, ConfigParseError>;
}

/// Provider-facing optional bool protocol used by `optional_bool_state`.
/// Implementations preserve the original provider value for `None` rather
/// than manufacturing a second native representation.
pub trait SourceOptionalBoolValue {
    fn source_optional_truthy(&self) -> Result<Option<bool>, ConfigParseError>;
    fn source_none() -> Self;
}

impl SourceTruthiness for bool {
    fn source_truthy(&self) -> Result<bool, ConfigParseError> {
        Ok(*self)
    }
}

pub fn parse_bool_value<T: SourceTruthiness>(value: &T) -> Result<bool, ConfigParseError> {
    value.source_truthy()
}

pub fn bool_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceTruthiness + From<bool>,
{
    Ok(P::Value::from(value.source_truthy()?))
}

pub fn bool_state_parser_with_validator<P>(
    value: P::Value,
    validator: Option<&BoolValidator<P>>,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceTruthiness + From<bool>,
{
    if let Some(validator) = validator {
        validator(&value)?;
    }
    bool_state_parser::<P>(value)
}

pub fn optional_bool_state_parser_with_validator<P>(
    value: P::Value,
    validator: Option<&BoolValidator<P>>,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalBoolValue + From<bool>,
{
    if let Some(validator) = validator {
        validator(&value)?;
    }
    match value.source_optional_truthy()? {
        None => Ok(value),
        Some(value) => Ok(P::Value::from(value)),
    }
}

const UPGRADE_BOOL_HELP: &str = concat!(
    " This will be enabled by default in future versions of JAX, at which point all uses ",
    "of the flag will be considered deprecated (following the `API compatibility policy ",
    "<https://docs.jax.dev/en/latest/api_compatibility.html>`_)."
);
const UPGRADE_BOOL_EXTRA_DESCRIPTION: &str = " (transient)";

pub struct BoolStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub upgrade: bool,
    pub extra_description: String,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub validator: Option<BoolValidator<P>>,
}

impl<P: NativeConfigProvider> Default for BoolStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            upgrade: false,
            extra_description: String::new(),
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            validator: None,
        }
    }
}

pub struct StringStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub extra_description: String,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
}

impl<P: NativeConfigProvider> Default for StringStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            extra_description: String::new(),
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
        }
    }
}

/// Source `bool_state` factory over the injected configuration provider.
///
/// Environment lookup and name normalization follow the source order. The
/// constructor default is registered without invoking the update parser;
/// validators are applied only to later updates and context-manager values.
pub fn bool_state<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: bool,
    help: impl Into<String>,
    lookup: L,
    options: BoolStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness,
    L: Fn(&str) -> Option<String>,
{
    let original_name = name.into();
    let environment_name = original_name.to_uppercase();
    let default = bool_env_from(&environment_name, default, &lookup).map_err(ConfigError::Parse)?;
    let name = original_name.to_lowercase();
    let mut help = help.into();
    let mut extra_description = options.extra_description;
    if options.upgrade {
        help.push(' ');
        help.push_str(UPGRADE_BOOL_HELP);
        extra_description.push_str(UPGRADE_BOOL_EXTRA_DESCRIPTION);
    }
    let validator = options.validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        P::Value::from(default),
        StateOptions {
            parser: Some(Arc::new(move |value| {
                bool_state_parser_with_validator::<P>(value, validator.as_ref())
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: Some(P::Value::from(true)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "bool".into(), help, extra_description);
    Ok(state)
}

/// Optional variant of [`bool_state`], preserving a provider's native `None`.
pub fn optional_bool_state<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: Option<bool>,
    help: impl Into<String>,
    lookup: L,
    options: BoolStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceOptionalBoolValue,
    L: Fn(&str) -> Option<String>,
{
    let original_name = name.into();
    let environment_name = original_name.to_uppercase();
    let default = match default {
        Some(default) => {
            Some(bool_env_from(&environment_name, default, &lookup).map_err(ConfigError::Parse)?)
        }
        None => None,
    };
    let name = original_name.to_lowercase();
    let mut help = help.into();
    let mut extra_description = options.extra_description;
    if options.upgrade {
        help.push(' ');
        help.push_str(UPGRADE_BOOL_HELP);
        extra_description.push_str(UPGRADE_BOOL_EXTRA_DESCRIPTION);
    }
    let validator = options.validator.clone();
    let native_default = default.map_or_else(P::Value::source_none, P::Value::from);
    let state = config.register_state_raw_default(
        name.clone(),
        native_default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                optional_bool_state_parser_with_validator::<P>(value, validator.as_ref())
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: Some(P::Value::from(true)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "bool".into(), help, extra_description);
    Ok(state)
}

/// Source `string_state` factory. Environment/default strings are converted
/// through the provider's identity-preserving source string protocol.
pub fn string_state<P, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    options: StringStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: SourceStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    string_state_parser::<P>(default_value.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from_source_string(value),
        None => default_value,
    };
    let help = help.into();
    let extra_description = options.extra_description;
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(string_state_parser::<P>)),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "str".into(), help, extra_description);
    Ok(state)
}

/// Optional source string-state factory preserving the provider's native
/// `None` identity when no environment value is present.
pub fn optional_string_state<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: Option<String>,
    help: impl Into<String>,
    lookup: L,
    options: StringStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default
        .map(P::Value::from_source_string)
        .unwrap_or_else(P::Value::source_none);
    optional_string_state_value(config, name, default_value, help, lookup, options)
}

/// Canonical optional string-state factory over an already classified source
/// value. This preserves `None` and string-subclass identity when no
/// environment override is supplied.
pub fn optional_string_state_value<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: P::Value,
    help: impl Into<String>,
    lookup: L,
    options: StringStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    optional_string_state_parser::<P>(default.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from_source_string(value),
        None => default,
    };
    let help = help.into();
    let extra_description = options.extra_description;
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(optional_string_state_parser::<P>)),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "str".into(), help, extra_description);
    Ok(state)
}

/// Shared options for integer and floating-point state factories.
pub struct NumericStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub validator: Option<BoolValidator<P>>,
}

impl<P: NativeConfigProvider> Default for NumericStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            validator: None,
        }
    }
}

pub type IntStateOptions<P> = NumericStateOptions<P>;

/// Source options for floating-point state factories. Float states only
/// expose the two update hooks; the source factory does not accept numeric
/// validators or metadata flags.
pub struct FloatStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
}

impl<P: NativeConfigProvider> Default for FloatStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
        }
    }
}

fn parse_integer_environment(value: &str) -> Option<BigInt> {
    parse_decimal_integer(value).ok()
}
fn parse_float_environment(value: &str) -> Option<f64> {
    let mut normalized = String::with_capacity(value.len());
    for character in value.trim_matches(is_python_whitespace).chars() {
        if character == '_' {
            normalized.push(character);
            continue;
        }
        if let Some(digit) = unicode_decimal_digit(character) {
            normalized.push(char::from_digit(digit, 10)?);
        } else {
            normalized.push(character);
        }
    }
    let (sign, body) = if normalized.starts_with('+') || normalized.starts_with('-') {
        (&normalized[..1], &normalized[1..])
    } else {
        ("", normalized.as_str())
    };
    if matches!(body.to_ascii_lowercase().as_str(), "inf" | "infinity") {
        return Some(if sign == "-" {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if body.eq_ignore_ascii_case("nan") {
        return Some(if sign == "-" { -f64::NAN } else { f64::NAN });
    }
    if !valid_float_literal(body) {
        return None;
    }
    normalized.replace('_', "").parse().ok()
}

fn is_python_whitespace(character: char) -> bool {
    matches!(
        character,
        '\u{0009}'..='\u{000d}'
            | '\u{0020}'
            | '\u{0085}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

fn valid_float_literal(value: &str) -> bool {
    let bytes = value.as_bytes();
    let mut index = 0;
    let mut before_dot = false;
    let mut after_dot = false;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        before_dot = true;
        index += 1;
        if index < bytes.len() && bytes[index] == b'_' {
            if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                return false;
            }
            index += 1;
        }
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            after_dot = true;
            index += 1;
            if index < bytes.len() && bytes[index] == b'_' {
                if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                    return false;
                }
                index += 1;
            }
        }
    }
    if !before_dot && !after_dot {
        return false;
    }
    if index < bytes.len() && matches!(bytes[index], b'e' | b'E') {
        index += 1;
        if index < bytes.len() && matches!(bytes[index], b'+' | b'-') {
            index += 1;
        }
        let mut exponent_digits = false;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            exponent_digits = true;
            index += 1;
            if index < bytes.len() && bytes[index] == b'_' {
                if index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                    return false;
                }
                index += 1;
            }
        }
        if !exponent_digits {
            return false;
        }
    }
    index == bytes.len()
}

fn unicode_decimal_digit(character: char) -> Option<u32> {
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    let value = character as u32;
    let mut block_start = value;
    while block_start > 0 {
        let previous = char::from_u32(block_start - 1)?;
        if get_general_category(previous) != GeneralCategory::DecimalNumber {
            break;
        }
        block_start -= 1;
    }
    Some((value - block_start) % 10)
}

fn invalid_environment_value(name: &str, value: &str) -> ConfigParseError {
    ConfigParseError::with_class(
        SourceErrorClass::ValueError,
        format!("Invalid value \"{value}\" for JAX flag {name}"),
    )
}

/// Source `int_state` factory over the injected configuration provider.
pub fn int_state<P, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    options: IntStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: From<BigInt> + SourceNumericValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    int_state_parser::<P>(default_value.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from(
            parse_integer_environment(&value)
                .ok_or_else(|| invalid_environment_value(&name, &value))
                .map_err(ConfigError::Parse)?,
        ),
        None => default_value,
    };
    let validator = options.validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                int_state_parser_with_validator::<P, _>(value, |value| {
                    validator
                        .as_ref()
                        .map_or(Ok(()), |validator| validator(value))
                })
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "int".into(), help.into(), String::new());
    Ok(state)
}

/// Source `float_state` factory over the injected configuration provider.
pub fn float_state<P, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    options: FloatStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    D: Into<P::Value>,
    P::Value: From<f64> + SourceNumericValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    float_state_parser::<P>(default_value.clone()).map_err(ConfigError::Parse)?;
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => P::Value::from(
            parse_float_environment(&value)
                .ok_or_else(|| invalid_environment_value(&name, &value))
                .map_err(ConfigError::Parse)?,
        ),
        None => default_value,
    };
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(float_state_parser::<P>)),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata::default(),
        },
    )?;
    config.record_option_metadata(&name, "float".into(), help.into(), String::new());
    Ok(state)
}

/// Source-level classification used by the numeric config-state parsers.
///
/// The numeric helpers validate values without converting or cloning them, so
/// callers retain the original source value (and any identity it carries).
/// Python's `bool` and `IntEnum` cases are represented by `Integer` by their
/// provider, matching `isinstance(value, int)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SourceNumericInput {
    None,
    Integer,
    Float,
    Other,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceNumericDiagnostic {
    pub repr: String,
    pub type_name: String,
}

/// Shared source `str(value)`/`type(value)` diagnostic payload for parsers.
pub type SourceValueDiagnostic = SourceNumericDiagnostic;

pub trait SourceNumericValue {
    fn source_numeric_input(&self) -> SourceNumericInput;
    fn source_numeric_diagnostic(&self) -> Result<SourceNumericDiagnostic, ConfigParseError>;
}

pub fn int_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceNumericValue,
{
    int_state_parser_with_validator::<P, _>(value, |_| Ok(()))
}

pub fn int_state_parser_with_validator<P, F>(
    value: P::Value,
    validator: F,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceNumericValue,
    F: FnOnce(&P::Value) -> Result<(), ConfigParseError>,
{
    match value.source_numeric_input() {
        SourceNumericInput::None => Ok(value),
        SourceNumericInput::Integer => {
            validator(&value)?;
            Ok(value)
        }
        SourceNumericInput::Float | SourceNumericInput::Other => {
            let SourceNumericDiagnostic { repr, type_name } = value.source_numeric_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!(
                    "new int config value must be None or of type int, got {repr} of type {type_name}"
                ),
            ))
        }
    }
}

pub fn float_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceNumericValue,
{
    match value.source_numeric_input() {
        SourceNumericInput::None | SourceNumericInput::Integer | SourceNumericInput::Float => {
            Ok(value)
        }
        SourceNumericInput::Other => {
            let SourceNumericDiagnostic { repr, type_name } = value.source_numeric_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!(
                    "new float config value must be None or of type float, got {repr} of type {type_name}"
                ),
            ))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceStringInput<'a> {
    None,
    ExactString(&'a str),
    StringSubclass(&'a str),
    Other,
}

pub trait SourceStringValue {
    fn source_string_input(&self) -> SourceStringInput<'_>;
    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError>;
}

/// Provider-facing construction protocol for string-state defaults and
/// environment values. Implementations retain the provider's value identity.
pub trait SourceStringStateValue: SourceStringValue {
    fn from_source_string(value: String) -> Self;
}

pub trait SourceOptionalStringStateValue: SourceStringStateValue {
    fn source_none() -> Self;
}

/// Fallible source options for string-valued enum states.
pub trait SourceEnumOptions<V> {
    fn contains(&self, value: &V) -> Result<bool, ConfigParseError>;
    fn source_display(&self) -> Result<String, ConfigParseError>;
}

pub fn string_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
{
    match value.source_string_input() {
        SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_) => Ok(value),
        SourceStringInput::None | SourceStringInput::Other => {
            let SourceValueDiagnostic { repr, type_name } = value.source_string_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::TypeError,
                format!(
                    "new string config value must be of type str, got {repr} of type {type_name}."
                ),
            ))
        }
    }
}

pub fn optional_string_state_parser<P>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
{
    match value.source_string_input() {
        SourceStringInput::None
        | SourceStringInput::ExactString(_)
        | SourceStringInput::StringSubclass(_) => Ok(value),
        SourceStringInput::Other => {
            let SourceValueDiagnostic { repr, type_name } = value.source_string_diagnostic()?;
            Err(ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!(
                    "new string config value must be None or of type str, got {repr} of type {type_name}."
                ),
            ))
        }
    }
}

pub fn enum_string_state_parser<P, O>(
    value: P::Value,
    options: &O,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
    O: SourceEnumOptions<P::Value> + ?Sized,
{
    enum_string_state_parser_with_validator::<P, O, _>(value, options, |_| Ok(()))
}

pub fn enum_string_state_parser_with_validator<P, O, F>(
    value: P::Value,
    options: &O,
    validator: F,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
    O: SourceEnumOptions<P::Value> + ?Sized,
    F: FnOnce(&P::Value) -> Result<(), ConfigParseError>,
{
    let input = value.source_string_input();
    let SourceStringInput::ExactString(_) = input else {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, false));
    };
    if !options.contains(&value)? {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, false));
    }
    validator(&value)?;
    Ok(value)
}

pub fn optional_enum_string_state_parser<P, O>(
    value: P::Value,
    options: &O,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    P::Value: SourceStringValue,
    O: SourceEnumOptions<P::Value> + ?Sized,
{
    let input = value.source_string_input();
    if matches!(input, SourceStringInput::None) {
        return Ok(value);
    }
    let SourceStringInput::ExactString(_) = input else {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, true));
    };
    if !options.contains(&value)? {
        let display = options.source_display()?;
        return Err(enum_string_input_error(&value, display, true));
    }
    Ok(value)
}

fn enum_string_input_error<V: SourceStringValue>(
    value: &V,
    display: String,
    optional: bool,
) -> ConfigParseError {
    match value.source_string_diagnostic() {
        Ok(SourceValueDiagnostic { repr, type_name }) => {
            let prefix = if optional {
                "new enum value must be None or in"
            } else {
                "new enum value must be in"
            };
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{prefix} {display}, got {repr} of type {type_name}."),
            )
        }
        Err(error) => error,
    }
}

/// Shared options for string-valued enum factories.
pub struct EnumStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub extra_validator: Option<BoolValidator<P>>,
}

impl<P: NativeConfigProvider> Default for EnumStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            extra_validator: None,
        }
    }
}

/// Source options for optional string-valued enum states. Optional enum
/// factories do not accept an extra validator in the source API.
pub struct OptionalEnumStateOptions<P: NativeConfigProvider> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
}

impl<P: NativeConfigProvider> Default for OptionalEnumStateOptions<P> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
        }
    }
}

pub struct EnumClassStateOptions<P: NativeConfigProvider, E: SourceEnum> {
    pub update_global_hook: Option<GlobalHook<P>>,
    pub update_thread_local_hook: Option<ThreadHook<P>>,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
    pub extra_validator: Option<EnumValidator<E>>,
}

impl<P: NativeConfigProvider, E: SourceEnum> Default for EnumClassStateOptions<P, E> {
    fn default() -> Self {
        Self {
            update_global_hook: None,
            update_thread_local_hook: None,
            include_in_jit_key: false,
            include_in_trace_context: false,
            include_in_jaxpr_eqn_ctx: false,
            extra_validator: None,
        }
    }
}

#[derive(Clone)]
struct OwnedEnumOptions {
    values: Arc<[String]>,
    display: String,
}

impl<V: SourceStringValue> SourceEnumOptions<V> for OwnedEnumOptions {
    fn contains(&self, value: &V) -> Result<bool, ConfigParseError> {
        Ok(matches!(
            value.source_string_input(),
            SourceStringInput::ExactString(value) | SourceStringInput::StringSubclass(value)
                if self.values.iter().any(|candidate| candidate == value)
        ))
    }

    fn source_display(&self) -> Result<String, ConfigParseError> {
        Ok(self.display.clone())
    }
}

fn owned_enum_options(values: Vec<String>) -> OwnedEnumOptions {
    let display = format!(
        "[{}]",
        values
            .iter()
            .map(|value| python_repr(value))
            .collect::<Vec<_>>()
            .join(", ")
    );
    OwnedEnumOptions {
        values: Arc::from(values),
        display,
    }
}

/// Source `enum_state` factory over a live, fallible options provider.
pub fn enum_state<P, O, D, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_options: Arc<O>,
    default: D,
    help: impl Into<String>,
    lookup: L,
    factory_options: EnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    D: Into<P::Value>,
    P::Value: SourceStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default.into();
    if !matches!(
        default_value.source_string_input(),
        SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_)
    ) {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default_value,
            display,
            false,
        )));
    }
    if !enum_options
        .contains(&default_value)
        .map_err(ConfigError::Parse)?
    {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default_value,
            display,
            false,
        )));
    }
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => {
            let candidate = P::Value::from_source_string(value.clone());
            if !enum_options
                .contains(&candidate)
                .map_err(ConfigError::Parse)?
            {
                return Err(ConfigError::Parse(ConfigParseError::with_class(
                    SourceErrorClass::ValueError,
                    format!("Invalid value \"{value}\" for JAX flag {name}"),
                )));
            }
            candidate
        }
        None => default_value,
    };
    let parser_options = Arc::clone(&enum_options);
    let validator = factory_options.extra_validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                enum_string_state_parser_with_validator::<P, _, _>(
                    value,
                    parser_options.as_ref(),
                    |value| {
                        validator
                            .as_ref()
                            .map_or(Ok(()), |validator| validator(value))
                    },
                )
            })),
            global_hook: factory_options.update_global_hook,
            thread_local_hook: factory_options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: factory_options.include_in_jit_key,
                include_in_trace_context: factory_options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: factory_options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "enum".into(), help.into(), String::new());
    Ok(state)
}

/// Convenience `enum_state` adapter for an owned string-value list.
pub fn enum_state_values<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_values: Vec<String>,
    default: String,
    help: impl Into<String>,
    lookup: L,
    options: EnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<String>,
    P::Value: SourceStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    enum_state(
        config,
        name,
        Arc::new(owned_enum_options(enum_values)),
        default,
        help,
        lookup,
        options,
    )
}

/// Optional source `enum_state` factory preserving the provider's `None`.
pub fn optional_enum_state<P, O, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_options: Arc<O>,
    default: Option<String>,
    help: impl Into<String>,
    lookup: L,
    factory_options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_value = default
        .map(P::Value::from_source_string)
        .unwrap_or_else(P::Value::source_none);
    optional_enum_state_value(
        config,
        name,
        enum_options,
        default_value,
        help,
        lookup,
        factory_options,
    )
}

/// Canonical optional enum-state factory over a raw source value. The value
/// remains untouched when no environment override is supplied.
pub fn optional_enum_state_value<P, O, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_options: Arc<O>,
    default: P::Value,
    help: impl Into<String>,
    lookup: L,
    factory_options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    optional_enum_string_default::<P, O, L>(
        config,
        name,
        default,
        enum_options,
        help,
        lookup,
        factory_options,
    )
}

fn optional_enum_string_default<P, O, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: P::Value,
    enum_options: Arc<O>,
    help: impl Into<String>,
    lookup: L,
    factory_options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    O: SourceEnumOptions<P::Value> + Send + Sync + 'static,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    let default_input = default.source_string_input();
    if !matches!(
        default_input,
        SourceStringInput::None
            | SourceStringInput::ExactString(_)
            | SourceStringInput::StringSubclass(_)
    ) {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default, display, true,
        )));
    }
    if !matches!(default_input, SourceStringInput::None)
        && !enum_options
            .contains(&default)
            .map_err(ConfigError::Parse)?
    {
        let display = enum_options.source_display().map_err(ConfigError::Parse)?;
        return Err(ConfigError::Parse(enum_string_input_error(
            &default, display, true,
        )));
    }
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => {
            let candidate = P::Value::from_source_string(value.clone());
            if !enum_options
                .contains(&candidate)
                .map_err(ConfigError::Parse)?
            {
                return Err(ConfigError::Parse(ConfigParseError::with_class(
                    SourceErrorClass::ValueError,
                    format!("Invalid value \"{value}\" for JAX flag {name}"),
                )));
            }
            candidate
        }
        None => default,
    };
    let parser_options = Arc::clone(&enum_options);
    let state = config.register_state_raw_default(
        name.clone(),
        default,
        StateOptions {
            parser: Some(Arc::new(move |value| {
                optional_enum_string_state_parser::<P, _>(value, parser_options.as_ref())
            })),
            global_hook: factory_options.update_global_hook,
            thread_local_hook: factory_options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: factory_options.include_in_jit_key,
                include_in_trace_context: factory_options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: factory_options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "enum".into(), help.into(), String::new());
    Ok(state)
}

/// Convenience optional `enum_state` adapter for an owned string-value list.
pub fn optional_enum_state_values<P, L>(
    config: &Config<P>,
    name: impl Into<String>,
    enum_values: Vec<String>,
    default: Option<String>,
    help: impl Into<String>,
    lookup: L,
    options: OptionalEnumStateOptions<P>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: SourceOptionalStringStateValue,
    L: Fn(&str) -> Option<String>,
{
    optional_enum_state(
        config,
        name,
        Arc::new(owned_enum_options(enum_values)),
        default,
        help,
        lookup,
        options,
    )
}

/// Source-level classification for an enum parser input.
///
/// For `Other`, `repr` is the provider's source `str(value)` text (the text
/// interpolated as `{new_val}` by the Python diagnostic), not Rust `Debug`
/// output or Python `repr(value)`. `type_name` is the source type text (the
/// text interpolated as `{type(new_val)}`). The field names retain the
/// historical codec shape; providers must supply these source-facing values.
pub enum SourceEnumInput<E> {
    String(String),
    /// A `str` subclass, including a source `StrEnum` member. `repr` preserves
    /// the original member for constructor diagnostics when conversion fails.
    StringSubclass {
        value: String,
        repr: String,
    },
    Enum(E),
    Other {
        repr: String,
        type_name: String,
    },
}

pub trait SourceEnumValue<E> {
    fn source_enum_input(&self) -> Result<SourceEnumInput<E>, ConfigParseError>;
}

pub fn enum_state_parser<P, E>(value: P::Value) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    E: SourceEnum,
    P::Value: SourceEnumValue<E> + From<E>,
{
    enum_state_parser_with_validator::<P, E, _>(value, |_| Ok(()))
}

/// Source `enum_class_state` parser. The string branch returns immediately
/// after enum construction, matching the source quirk that skips
/// `extra_validator` for strings; exact enum instances run the validator.
pub fn enum_state_parser_with_validator<P, E, F>(
    value: P::Value,
    extra_validator: F,
) -> Result<P::Value, ConfigParseError>
where
    P: NativeConfigProvider,
    E: SourceEnum,
    P::Value: SourceEnumValue<E> + From<E>,
    F: FnOnce(&E) -> Result<(), ConfigParseError>,
{
    let parsed = match value.source_enum_input()? {
        SourceEnumInput::String(value) => return Ok(P::Value::from(E::from_source_str(&value)?)),
        SourceEnumInput::StringSubclass { value, repr } => {
            return Ok(P::Value::from(E::from_source_str_with_repr(&value, &repr)?));
        }
        SourceEnumInput::Enum(value) => value,
        SourceEnumInput::Other { repr, type_name } => {
            return Err(ConfigParseError::with_class(
                SourceErrorClass::TypeError,
                format!(
                    "new enum value must be an instance of {}, got {} of type {}.",
                    E::source_name(),
                    repr,
                    type_name
                ),
            ));
        }
    };
    extra_validator(&parsed)?;
    Ok(P::Value::from(parsed))
}

/// Source `enum_class_state` factory over the injected configuration provider.
pub fn enum_class_state<P, E, L>(
    config: &Config<P>,
    name: impl Into<String>,
    default: E,
    help: impl Into<String>,
    lookup: L,
    options: EnumClassStateOptions<P, E>,
) -> Result<State<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    E: SourceEnum,
    P::Value: SourceEnumValue<E> + From<E>,
    L: Fn(&str) -> Option<String>,
{
    let original_name = name.into();
    let name = original_name.to_lowercase();
    let environment_name = name.to_uppercase();
    let default = match lookup(&environment_name) {
        Some(value) => E::from_source_str(&value).map_err(|error| {
            ConfigError::Parse(ConfigParseError::with_source(
                format!("Invalid value \"{value}\" for JAX flag {name}"),
                error,
            ))
        })?,
        None => default,
    };
    let validator = options.extra_validator.clone();
    let state = config.register_state_raw_default(
        name.clone(),
        P::Value::from(default),
        StateOptions {
            parser: Some(Arc::new(move |value| {
                enum_state_parser_with_validator::<P, E, _>(value, |value| {
                    validator
                        .as_ref()
                        .map_or(Ok(()), |validator| validator(value))
                })
            })),
            global_hook: options.update_global_hook,
            thread_local_hook: options.update_thread_local_hook,
            default_context_manager_value: None,
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: options.include_in_jit_key,
                include_in_trace_context: options.include_in_trace_context,
                include_in_jaxpr_eqn_ctx: options.include_in_jaxpr_eqn_ctx,
            },
        },
    )?;
    config.record_option_metadata(&name, "enum_class".into(), help.into(), String::new());
    Ok(state)
}

pub fn bool_env(varname: &str, default: bool) -> Result<bool, ConfigParseError> {
    bool_env_from(varname, default, |name| std::env::var(name).ok())
}

pub fn bool_env_from(
    varname: &str,
    default: bool,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<bool, ConfigParseError> {
    let value = lookup(varname)
        .unwrap_or_else(|| default.to_string())
        .to_lowercase();
    match value.as_str() {
        "y" | "yes" | "t" | "true" | "on" | "1" => Ok(true),
        "n" | "no" | "f" | "false" | "off" | "0" => Ok(false),
        _ => Err(ConfigParseError::new(format!(
            "invalid truth value {} for environment {}",
            python_repr(&value),
            python_repr(varname)
        ))),
    }
}

/// Source int_env: parse an integer environment value without narrowing it.
pub fn int_env<D: Into<BigInt>>(varname: &str, default: D) -> Result<BigInt, ConfigParseError> {
    int_env_from(varname, default, |name| std::env::var(name).ok())
}

/// Source int_env with an injected environment lookup.
pub fn int_env_from<D: Into<BigInt>>(
    varname: &str,
    default: D,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<BigInt, ConfigParseError> {
    let default = default.into();
    integer_to_string(&default).map_err(|error| {
        ConfigParseError::with_class(SourceErrorClass::ValueError, error.to_string())
    })?;
    match lookup(varname) {
        Some(value) => parse_decimal_integer(&value).map_err(|error| {
            ConfigParseError::with_class(SourceErrorClass::ValueError, error.to_string())
        }),
        None => Ok(default),
    }
}
pub trait SourceEnum: Clone + 'static {
    fn source_name() -> &'static str;
    fn from_source_str(value: &str) -> Result<Self, ConfigParseError>;

    fn from_source_str_with_repr(value: &str, _repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value)
    }
}

pub fn parse_enum_class<E: SourceEnum>(
    value: Result<E, ConfigParseError>,
) -> Result<E, ConfigParseError> {
    value
}

impl SourceEnum for ExplicitX64Mode {
    fn source_name() -> &'static str {
        "<enum 'ExplicitX64Mode'>"
    }

    fn from_source_str(value: &str) -> Result<Self, ConfigParseError> {
        match value {
            "warn" => Ok(Self::Warn),
            "error" => Ok(Self::Error),
            "allow" => Ok(Self::Allow),
            _ => Err(ConfigParseError::new(format!(
                "{} is not a valid ExplicitX64Mode",
                python_repr(value)
            ))),
        }
    }

    fn from_source_str_with_repr(value: &str, repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value).map_err(|_| {
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{repr} is not a valid ExplicitX64Mode"),
            )
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LegacyPrngKeyState {
    Allow,
    Warn,
    Error,
}

impl LegacyPrngKeyState {
    pub const ALLOW: Self = Self::Allow;
    pub const WARN: Self = Self::Warn;
    pub const ERROR: Self = Self::Error;

    pub const fn value(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Allow => "ALLOW",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }

    pub const fn repr(self) -> &'static str {
        match self {
            Self::Allow => "<LegacyPrngKeyState.ALLOW: 'allow'>",
            Self::Warn => "<LegacyPrngKeyState.WARN: 'warn'>",
            Self::Error => "<LegacyPrngKeyState.ERROR: 'error'>",
        }
    }
}

impl fmt::Display for LegacyPrngKeyState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.value())
    }
}

impl SourceEnum for LegacyPrngKeyState {
    fn source_name() -> &'static str {
        "<enum 'LegacyPrngKeyState'>"
    }

    fn from_source_str(value: &str) -> Result<Self, ConfigParseError> {
        match value {
            "allow" => Ok(Self::Allow),
            "warn" => Ok(Self::Warn),
            "error" => Ok(Self::Error),
            _ => Err(ConfigParseError::new(format!(
                "{} is not a valid LegacyPrngKeyState",
                python_repr(value)
            ))),
        }
    }

    fn from_source_str_with_repr(value: &str, repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value).map_err(|_| {
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{repr} is not a valid LegacyPrngKeyState"),
            )
        })
    }
}
impl SourceEnum for NumpyDtypePromotion {
    fn source_name() -> &'static str {
        "<enum 'NumpyDtypePromotion'>"
    }

    fn from_source_str(value: &str) -> Result<Self, ConfigParseError> {
        match value {
            "standard" => Ok(Self::Standard),
            "strict" => Ok(Self::Strict),
            _ => Err(ConfigParseError::new(format!(
                "{} is not a valid NumpyDtypePromotion",
                python_repr(value)
            ))),
        }
    }

    fn from_source_str_with_repr(value: &str, repr: &str) -> Result<Self, ConfigParseError> {
        Self::from_source_str(value).map_err(|_| {
            ConfigParseError::with_class(
                SourceErrorClass::ValueError,
                format!("{repr} is not a valid NumpyDtypePromotion"),
            )
        })
    }
}

pub struct InitialStates<P: NativeConfigProvider> {
    pub enable_x64: State<P>,
    pub explicit_x64_dtypes: State<P>,
    pub numpy_dtype_promotion: State<P>,
}

/// The source debugging/checking states declared alongside the initial config
/// states. `checking_leaks` is the source `functools.partial` alias for the
/// tracer-leak state and is exposed as a context-manager constructor.
pub struct CheckStates<P: NativeConfigProvider> {
    pub enable_checks: State<P>,
    pub debug_key_reuse: State<P>,
    pub use_hlo_logistic_lowering: State<P>,
    pub check_tracer_leaks: State<P>,
    pub check_static_indices: State<P>,
}

impl<P: NativeConfigProvider> CheckStates<P> {
    pub fn checking_leaks(&self) -> Result<StateContextManager<P>, ConfigError<P::Error>>
    where
        P::Value: From<bool> + SourceTruthiness,
    {
        self.check_tracer_leaks
            .with(NativeSlot::Value(P::Value::from(true)))
    }
}

/// The source configuration declarations between the jax2tf and export flags.
///
/// Registration is deliberately sequential: if a later environment default or
/// provider registration fails, earlier declarations remain registered just as
/// they do in the Python module's top-level execution.
pub struct ExportStates<P: NativeConfigProvider> {
    pub jax2tf_associative_scan_reductions: State<P>,
    pub jax2tf_default_native_serialization: State<P>,
    pub jax_serialization_version: State<P>,
    pub jax_export_calling_convention_version: State<P>,
    pub export_ignore_forward_compatibility: State<P>,
    pub export_deserialize_expired_versions: State<P>,
}

pub fn register_export_states<P>(
    config: &Config<P>,
) -> Result<ExportStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    register_export_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_export_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<ExportStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    let jax2tf_associative_scan_reductions = bool_state(
        config,
        "jax2tf_associative_scan_reductions",
        false,
        concat!(
            "JAX has two separate lowering rules for the cumulative reduction ",
            "primitives (cumsum, cumprod, cummax, cummin). On CPUs and GPUs it uses ",
            "a lax.associative_scan, while for TPUs it uses the HLO ReduceWindow. ",
            "The latter has a slow implementation on CPUs and GPUs. ",
            "By default, jax2tf uses the TPU lowering. Set this flag to True to ",
            "use the associative scan lowering usage, and only if it makes a difference ",
            "for your application. ",
            "See the jax2tf README.md for more details."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    let jax2tf_default_native_serialization =
        bool_env_from("JAX2TF_DEFAULT_NATIVE_SERIALIZATION", true, &lookup)
            .map_err(ConfigError::Parse)?;
    let jax2tf_default_native_serialization = bool_state(
        config,
        "jax2tf_default_native_serialization",
        jax2tf_default_native_serialization,
        concat!(
            "Sets the default value of the native_serialization parameter to ",
            "jax2tf.convert. Prefer using the parameter instead of the flag, ",
            "the flag may be removed in the future. ",
            "Starting with JAX 0.4.31 non-native serialization is deprecated."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    let jax_serialization_version =
        int_env_from("JAX_SERIALIZATION_VERSION", BigInt::from(0), &lookup)
            .map_err(ConfigError::Parse)?;
    let jax_serialization_version = int_state(
        config,
        "jax_serialization_version",
        jax_serialization_version,
        "DEPRECATED: use jax_export_calling_convention_version.",
        &lookup,
        IntStateOptions::default(),
    )?;

    let jax_export_calling_convention_version = int_env_from(
        "JAX_EXPORT_CALLING_CONVENTION_VERSION",
        BigInt::from(10),
        &lookup,
    )
    .map_err(ConfigError::Parse)?;
    let jax_export_calling_convention_version = int_state(
        config,
        "jax_export_calling_convention_version",
        jax_export_calling_convention_version,
        concat!(
            "The calling convention version number to use for exporting. This must be ",
            "within the range of versions supported by the tf.XlaCallModule ",
            "used in your deployment environment. ",
            "See https://docs.jax.dev/en/latest/501/export.html#calling-convention-versions."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;

    let export_ignore_forward_compatibility =
        bool_env_from("JAX_EXPORT_IGNORE_FORWARD_COMPATIBILIY", false, &lookup)
            .map_err(ConfigError::Parse)?;
    let export_ignore_forward_compatibility = bool_state(
        config,
        "jax_export_ignore_forward_compatibility",
        export_ignore_forward_compatibility,
        concat!(
            "Whether to ignore the forward compatibility lowering rules. ",
            "See https://docs.jax.dev/en/latest/501/export.html#compatibility-guarantees-for-custom-calls."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    let export_deserialize_expired_versions =
        bool_env_from("JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS", false, &lookup)
            .map_err(ConfigError::Parse)?;
    let export_deserialize_expired_versions = bool_state(
        config,
        "jax_export_deserialize_expired_versions",
        export_deserialize_expired_versions,
        concat!(
            "Whether to allow deserialization of expired versions of JAX exports. ",
            "If you turn this on, you may see obscure downstream errors in JAX or ",
            "the compiler and runtime. Furthermore, you accept the fact that the ",
            "behavior of the deserialized model may change at any time. ",
            "Read carefully ",
            "https://docs.jax.dev/en/latest/501/export.html#compatibility-guarantees."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    Ok(ExportStates {
        jax2tf_associative_scan_reductions,
        jax2tf_default_native_serialization,
        jax_serialization_version,
        jax_export_calling_convention_version,
        export_ignore_forward_compatibility,
        export_deserialize_expired_versions,
    })
}
/// The source configuration declarations from captured-constant diagnostics
/// through random seed offsets. They are registered in source order.
pub struct DebugStates<P: NativeConfigProvider> {
    pub captured_constants_warn_bytes: State<P>,
    pub captured_constants_report_frames: State<P>,
    pub raise_on_ppermute_sort_diff: State<P>,
    pub debug_leaked_clients_on_clear_backends: State<P>,
    pub debug_nans: State<P>,
    pub debug_infs: State<P>,
    pub log_compiles: State<P>,
    pub explain_cache_misses: State<P>,
    pub log_checkpoint_residuals: State<P>,
    pub scan3: State<P>,
    pub remat3: State<P>,
    pub custom_vjp3: State<P>,
    pub custom_jvp3: State<P>,
    pub remat_barrier_no_cotangents: State<P>,
    pub distributed_debug: State<P>,
    pub random_seed_offset: State<P>,
}

pub fn register_debug_states<P>(config: &Config<P>) -> Result<DebugStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    register_debug_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_debug_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<DebugStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    let captured_constants_warn_bytes = int_state(
        config,
        "jax_captured_constants_warn_bytes",
        BigInt::from(2_000_000_000_i64),
        concat!(
            "The number of bytes of parameters that may be captured as constants ",
            "before a warning is issued. Defaults to approximately 2GB. ",
            "Set to -1 to disable issuing a warning."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let captured_constants_report_frames = int_state(
        config,
        "jax_captured_constants_report_frames",
        BigInt::from(0),
        concat!(
            "The number of stack frames reported for each captured constant ",
            "indicating the file and operation where the constant was captured. ",
            "Set to -1 to print the complete set of frames, or 0 to disable. ",
            "N.b. the report is only generated if the total amount of captured ",
            "constants exceeds `jax_captured_constants_warn_bytes`, as it is expensive ",
            "to generate the report."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let raise_on_ppermute_sort_diff = bool_state(
        config,
        "jax_raise_on_ppermute_sort_diff",
        true,
        concat!(
            "Raises an error if ppermute axis_name are not in the same order as the",
            " mesh axis_names because it leads to wrong answers."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let debug_leaked_clients_on_clear_backends = bool_state(
        config,
        "jax_debug_leaked_clients_on_clear_backends",
        false,
        "Check that clear_backends actually clears the backends.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let debug_nans = bool_state(
        config,
        "jax_debug_nans",
        false,
        concat!(
            "Add nan checks to every operation. When a nan is detected on the ",
            "output of a jit-compiled computation, call into the un-compiled ",
            "version in an attempt to more precisely identify the operation ",
            "which produced the nan."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let debug_infs = bool_state(
        config,
        "jax_debug_infs",
        false,
        concat!(
            "Add inf checks to every operation. When an inf is detected on the ",
            "output of a jit-compiled computation, call into the un-compiled ",
            "version in an attempt to more precisely identify the operation ",
            "which produced the inf."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let log_compiles = bool_state(
        config,
        "jax_log_compiles",
        false,
        concat!(
            "Log a message each time `jit` or `pmap` compiles an XLA computation.",
            " Logging is performed with `logging`. When this option is set, the log",
            " level is WARNING; otherwise the level is DEBUG.\n\nSee",
            " https://docs.jax.dev/en/latest/201/slow-compilation.html",
            " for more details."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let explain_cache_misses = bool_state(
        config,
        "jax_explain_cache_misses",
        false,
        concat!(
            "Each time there is a miss on one of the main caches (e.g. the tracing",
            " cache), log an explanation. Logging is performed with `logging`. When",
            " this option is set, the log level is WARNING; otherwise the level is",
            " DEBUG.\n\nSee https://docs.jax.dev/en/latest/201/slow-compilation.html",
            " for more details."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let log_checkpoint_residuals = bool_state(
        config,
        "jax_log_checkpoint_residuals",
        false,
        concat!(
            "Log a message every time jax.checkpoint (aka jax.remat) is ",
            "partially evaluated (e.g. for autodiff), printing what residuals ",
            "are saved."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let scan3 = bool_state(
        config,
        "jax_scan3",
        false,
        "If True, embrace the future of loops.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let remat3 = bool_state(
        config,
        "jax_remat3",
        false,
        "If True, embrace the future of remat.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let custom_vjp3 = bool_state(
        config,
        "jax_custom_vjp3",
        false,
        "If True, embrace the future of custom autodiff rules.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let custom_jvp3 = bool_state(
        config,
        "jax_custom_jvp3",
        false,
        "If True, embrace the future of custom autodiff rules.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let remat_barrier_no_cotangents = bool_state(
        config,
        "jax_remat_barrier_no_cotangents",
        false,
        concat!(
            "If True, embrace the future of remat CSE-prevention barriers, ",
            "which do not pin cotangents."
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let distributed_debug = bool_state(
        config,
        "jax_distributed_debug",
        false,
        concat!(
            "Enable logging useful for debugging multi-process distributed ",
            "computations. Logging is performed with `logging` at WARNING ",
            "level."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let random_seed_offset = int_state(
        config,
        "jax_random_seed_offset",
        BigInt::from(0),
        "Offset to all random seeds (e.g. argument to jax.random.key()).",
        &lookup,
        IntStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(DebugStates {
        captured_constants_warn_bytes,
        captured_constants_report_frames,
        raise_on_ppermute_sort_diff,
        debug_leaked_clients_on_clear_backends,
        debug_nans,
        debug_infs,
        log_compiles,
        explain_cache_misses,
        log_checkpoint_residuals,
        scan3,
        remat3,
        custom_vjp3,
        custom_jvp3,
        remat_barrier_no_cotangents,
        distributed_debug,
        random_seed_offset,
    })
}
/// The source PRNG and lowering declarations from LegacyPrngKeyState through
/// remove_size_one_mesh_axis_from_type, registered in source order.
pub struct PrngStates<P: NativeConfigProvider> {
    pub legacy_prng_key: State<P>,
    pub enable_custom_prng: State<P>,
    pub default_prng_impl: State<P>,
    pub threefry_partitionable: State<P>,
    pub threefry_gpu_kernel_lowering: State<P>,
    pub use_direct_linearize: State<P>,
    pub use_simplified_jaxpr_constants: State<P>,
    pub embedded_constants_max_bytes: State<P>,
    pub remove_size_one_mesh_axis_from_type: State<P>,
}

pub fn register_prng_states<P>(config: &Config<P>) -> Result<PrngStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<String>
        + SourceStringStateValue
        + From<LegacyPrngKeyState>
        + SourceEnumValue<LegacyPrngKeyState>,
{
    register_prng_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_prng_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<PrngStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<String>
        + SourceStringStateValue
        + From<LegacyPrngKeyState>
        + SourceEnumValue<LegacyPrngKeyState>,
{
    let legacy_prng_key = enum_class_state(
        config,
        "jax_legacy_prng_key",
        LegacyPrngKeyState::Allow,
        "Specify the behavior when raw PRNG keys are passed to jax.random APIs.",
        &lookup,
        EnumClassStateOptions::default(),
    )?;
    let enable_custom_prng = bool_state(
        config,
        "jax_enable_custom_prng",
        false,
        concat!(
            "Enables an internal upgrade that allows one to define custom ",
            "pseudo-random number generator implementations."
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            ..Default::default()
        },
    )?;
    let default_prng_impl = enum_state_values(
        config,
        "jax_default_prng_impl",
        vec![
            "threefry2x32".to_owned(),
            "threefry4x32".to_owned(),
            "rbg".to_owned(),
            "unsafe_rbg".to_owned(),
            "philox2x32".to_owned(),
            "philox4x32".to_owned(),
        ],
        "threefry2x32".to_owned(),
        concat!(
            "Select the default PRNG implementation, used when one is not ",
            "explicitly provided at seeding time."
        ),
        &lookup,
        EnumStateOptions::default(),
    )?;
    let threefry_partitionable = bool_state(
        config,
        "jax_threefry_partitionable",
        true,
        concat!(
            "Enables internal threefry implementation changes that ",
            "render it automatically partitionable in some cases. Without this ",
            "flag, using the standard jax.random pseudo-random number generation ",
            "may result in extraneous communication and/or redundant distributed ",
            "computation. With this flag, the communication overheads disappear ",
            "in some cases."
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            include_in_jaxpr_eqn_ctx: true,
            ..Default::default()
        },
    )?;
    let threefry_gpu_kernel_lowering = bool_state(
        config,
        "jax_threefry_gpu_kernel_lowering",
        false,
        concat!(
            "On GPU, lower threefry PRNG operations to a kernel implementation. ",
            "This makes compile times faster at a potential runtime memory ",
            "cost."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let use_direct_linearize = bool_state(
        config,
        "jax_use_direct_linearize",
        true,
        "Use direct linearization instead JVP followed by partial eval",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let use_simplified_jaxpr_constants = bool_state(
        config,
        "jax_use_simplified_jaxpr_constants",
        true,
        concat!(
            "Enable a simplification of the handling of closed-over constants ",
            "in Jaxpr. The value `True` enables the new behavior. ",
            "This flag will exist only briefly, while we transition ",
            "users. See https://docs.jax.dev/en/latest/internals/constants.html. ",
            "DO NOT RELY ON THIS FLAG."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let embedded_constants_max_bytes = int_state(
        config,
        "jax_embedded_constants_max_bytes",
        BigInt::from(1024),
        concat!(
            "Maximum size in bytes of a constant that is allowed to be ",
            "embedded in the lowered HLO. Constants larger than this ",
            "are hoisted as additional arguments to the executable. ",
            "See https://docs.jax.dev/en/latest/internals/constants.html."
        ),
        &lookup,
        IntStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let remove_size_one_mesh_axis_from_type = bool_state(
        config,
        "jax_remove_size_one_mesh_axis_from_type",
        false,
        "Removes mesh axes of size 1 from ShapedArray.sharding and vma",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            include_in_jaxpr_eqn_ctx: true,
            ..Default::default()
        },
    )?;
    Ok(PrngStates {
        legacy_prng_key,
        enable_custom_prng,
        default_prng_impl,
        threefry_partitionable,
        threefry_gpu_kernel_lowering,
        use_direct_linearize,
        use_simplified_jaxpr_constants,
        embedded_constants_max_bytes,
        remove_size_one_mesh_axis_from_type,
    })
}
pub fn register_check_states<P>(config: &Config<P>) -> Result<CheckStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + SourceOptionalBoolValue,
{
    register_check_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_check_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<CheckStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + SourceOptionalBoolValue,
{
    let enable_checks = bool_state(
        config,
        "jax_enable_checks",
        false,
        "Turn on invariant checking for JAX internals. Makes things slower.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let debug_key_reuse = bool_state(
        config,
        "jax_debug_key_reuse",
        false,
        concat!(
            "Turn on experimental key reuse checking. With this configuration enabled, ",
            "typed PRNG keys (i.e. keys created with jax.random.key()) will have their ",
            "usage tracked, and incorrect reuse of a previously-used key will lead to ",
            "an error. Currently enabling this leads to a small Python overhead on ",
            "every call to a JIT-compiled function with keys as inputs or outputs."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let use_hlo_logistic_lowering = optional_bool_state(
        config,
        "jax_use_hlo_logistic_lowering",
        None,
        concat!(
            "Uses `hlo.logistic` during lowering of logistic_p on TPUs. There are 3 ",
            "valid values:\n",
            " `None` - JAX chooses (Uses `hlo.logistic` for TPU gen >= 8 else uses ",
            "current lowering)\n",
            " `True` - use `hlo.logistic`\n",
            " `False` - use the current lowering of logistic_p."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let check_tracer_leaks = bool_state(
        config,
        "jax_check_tracer_leaks",
        false,
        concat!(
            "Turn on checking for leaked tracers as soon as a trace completes. ",
            "Enabling leak checking may have performance impacts (some caching is ",
            "disabled, and other overheads may be added). Additionally, be aware ",
            "that some Python debuggers can cause false positives, so it is ",
            "recommended to disable any debuggers while leak checking is enabled."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let check_static_indices = bool_state(
        config,
        "jax_check_static_indices",
        false,
        concat!(
            "Turn on bounds checks for static indices during array indexing operations.",
            " These will only be checked when indexing mode is PROMISE_IN_BOUNDS, which",
            " is the default for gather-type operations."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(CheckStates {
        enable_checks,
        debug_key_reuse,
        use_hlo_logistic_lowering,
        check_tracer_leaks,
        check_static_indices,
    })
}

pub fn register_initial_states<P>(
    config: &Config<P>,
) -> Result<InitialStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + TryInto<bool>
        + From<ExplicitX64Mode>
        + From<NumpyDtypePromotion>
        + SourceEnumValue<ExplicitX64Mode>
        + SourceEnumValue<NumpyDtypePromotion>,
    <P::Value as TryInto<bool>>::Error: Error + Send + Sync + fmt::Display + 'static,
{
    register_initial_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_initial_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<InitialStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + TryInto<bool>
        + From<ExplicitX64Mode>
        + From<NumpyDtypePromotion>
        + SourceEnumValue<ExplicitX64Mode>
        + SourceEnumValue<NumpyDtypePromotion>,
    <P::Value as TryInto<bool>>::Error: Error + Send + Sync + fmt::Display + 'static,
{
    let bool_default =
        bool_env_from("JAX_ENABLE_X64", false, &lookup).map_err(ConfigError::Parse)?;
    let explicit = lookup("JAX_EXPLICIT_X64_DTYPES")
        .map(|value| {
            ExplicitX64Mode::from_source_str(&value).map_err(|error| {
                ConfigParseError::with_source(
                    format!("Invalid value \"{value}\" for JAX flag jax_explicit_x64_dtypes"),
                    error,
                )
            })
        })
        .transpose()
        .map_err(ConfigError::Parse)?
        .unwrap_or(ExplicitX64Mode::Warn);
    let promotion = lookup("JAX_NUMPY_DTYPE_PROMOTION")
        .map(|value| {
            NumpyDtypePromotion::from_source_str(&value).map_err(|error| {
                ConfigParseError::with_source(
                    format!("Invalid value \"{value}\" for JAX flag jax_numpy_dtype_promotion"),
                    error,
                )
            })
        })
        .transpose()
        .map_err(ConfigError::Parse)?
        .unwrap_or(NumpyDtypePromotion::Standard);

    let explicit_x64_dtypes = config.register_state(
        "jax_explicit_x64_dtypes",
        P::Value::from(explicit),
        StateOptions {
            parser: Some(Arc::new(enum_state_parser::<P, ExplicitX64Mode>)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let numpy_dtype_promotion = config.register_state(
        "jax_numpy_dtype_promotion",
        P::Value::from(promotion),
        StateOptions {
            parser: Some(Arc::new(enum_state_parser::<P, NumpyDtypePromotion>)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let enable_x64 = config.register_state(
        "jax_enable_x64",
        P::Value::from(bool_default),
        StateOptions {
            parser: Some(Arc::new(bool_state_parser::<P>)),
            default_context_manager_value: Some(P::Value::from(true)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    config.remove_contextmanager_flag("jax_enable_x64");
    Ok(InitialStates {
        enable_x64,
        explicit_x64_dtypes,
        numpy_dtype_promotion,
    })
}

/// The source configuration declarations from `_check_vma` through
/// `share_binary_between_hosts_timeout_ms`, registered in source order.
pub struct AdditionalStates<P: NativeConfigProvider> {
    pub check_vma: State<P>,
    pub softmax_custom_jvp: State<P>,
    pub raise_persistent_cache_errors: State<P>,
    pub persistent_cache_min_compile_time_secs: State<P>,
    pub persistent_cache_min_entry_size_bytes: State<P>,
    pub persistent_cache_enable_xla_caches: State<P>,
    pub compilation_cache_include_metadata_in_key: State<P>,
    pub hlo_source_file_canonicalization_regex: State<P>,
    pub source_url_schema: State<P>,
    pub include_full_tracebacks_in_locations: State<P>,
    pub traceback_in_locations_limit: State<P>,
    pub share_binary_between_hosts: State<P>,
    pub share_binary_between_hosts_timeout_ms: State<P>,
}

pub fn register_additional_states<P>(
    config: &Config<P>,
) -> Result<AdditionalStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<f64>
        + SourceOptionalStringStateValue,
{
    register_additional_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_additional_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<AdditionalStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<f64>
        + SourceOptionalStringStateValue,
{
    let check_vma = bool_state(
        config,
        "check_vma",
        false,
        "internal implementation detail of shard_map, DO NOT USE",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let softmax_custom_jvp = bool_state(
        config,
        "jax_softmax_custom_jvp",
        true,
        concat!(
            "Use a new custom_jvp rule for jax.nn.softmax. The new rule should ",
            "improve memory usage and stability. Set True to use new ",
            "behavior. See https://github.com/jax-ml/jax/pull/15677"
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let raise_persistent_cache_errors = bool_state(
        config,
        "jax_raise_persistent_cache_errors",
        false,
        concat!(
            "If true, exceptions raised when reading or writing to the ",
            "persistent compilation cache will be allowed through, halting ",
            "program execution if not manually caught. If false, exceptions are ",
            "caught and raised as warnings, allowing program execution to ",
            "continue. Defaults to false so cache bugs or intermittent issues ",
            "are non-fatal."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let persistent_cache_min_compile_time_secs = float_state(
        config,
        "jax_persistent_cache_min_compile_time_secs",
        1.0,
        concat!(
            "The minimum compile time of a computation to be written to the ",
            "persistent compilation cache. This threshold can be raised to ",
            "decrease the number of entries written to the cache."
        ),
        &lookup,
        FloatStateOptions::default(),
    )?;
    let persistent_cache_min_entry_size_bytes = int_state(
        config,
        "jax_persistent_cache_min_entry_size_bytes",
        BigInt::from(0),
        concat!(
            "The minimum size (in bytes) of an entry that will be cached in the ",
            "persistent compilation cache: ",
            "* -1: disable the size restriction and prevent overrides. ",
            "* Leave at default (0) to allow for overrides. The override will ",
            "  typically ensure that the minimum size is optimal for the ",
            "  filesystem being used for the cache. ",
            "* > 0: the actual minimum size desired; no overrides."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let persistent_cache_enable_xla_caches = optional_string_state(
        config,
        "jax_persistent_cache_enable_xla_caches",
        Some("xla_gpu_per_fusion_autotune_cache_dir".to_owned()),
        concat!(
            "When the persistent cache is enabled, additional XLA caching will ",
            "also be enabled automatically. This option can be used to configure",
            "which XLA caching methods will be enabled."
        ),
        &lookup,
        StringStateOptions::default(),
    )?;
    let compilation_cache_include_metadata_in_key = bool_state(
        config,
        "jax_compilation_cache_include_metadata_in_key",
        false,
        concat!(
            "Include metadata, such as file names and line numbers, in the",
            " compilation cache key. If false, the cache will still get hits even",
            " if functions or files are moved, etc. However, it means that",
            " executables loaded from the cache may have stale metadata, which",
            " may show up in, e.g., profiles."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let hlo_source_file_canonicalization_regex = optional_string_state(
        config,
        "jax_hlo_source_file_canonicalization_regex",
        None,
        concat!(
            "Used to canonicalize the source_path metadata of HLO instructions ",
            "by removing the given regex. If set, re.sub() is called on each ",
            "source_file with the given regex, and all matches are removed."
        ),
        &lookup,
        StringStateOptions {
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let source_url_schema = optional_string_state(
        config,
        "jax_source_url_schema",
        None,
        concat!(
            "URL format string used to generate links to source files in the HTML",
            " jaxpr dumps. Can contain `{file}` and `{line}` placeholders."
        ),
        &lookup,
        StringStateOptions::default(),
    )?;
    let include_full_tracebacks_in_locations = bool_state(
        config,
        "jax_include_full_tracebacks_in_locations",
        true,
        "Include Python tracebacks in MLIR locations in IR emitted by JAX.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let traceback_in_locations_limit = int_state(
        config,
        "jax_traceback_in_locations_limit",
        BigInt::from(100),
        concat!(
            "Limit the number of frames at the Python traceback frames included in ",
            "MLIR locations. If set to the negative value, traceback will not be ",
            "limited."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let share_binary_between_hosts = bool_state(
        config,
        "jax_share_binary_between_hosts",
        false,
        "If set to True, the compiled module will be shared between hosts directly.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let share_binary_between_hosts_timeout_ms = int_state(
        config,
        "jax_share_binary_between_hosts_timeout_ms",
        BigInt::from(20 * 60 * 1000),
        "Timeout for the compiled module share.",
        &lookup,
        IntStateOptions::default(),
    )?;
    Ok(AdditionalStates {
        check_vma,
        softmax_custom_jvp,
        raise_persistent_cache_errors,
        persistent_cache_min_compile_time_secs,
        persistent_cache_min_entry_size_bytes,
        persistent_cache_enable_xla_caches,
        compilation_cache_include_metadata_in_key,
        hlo_source_file_canonicalization_regex,
        source_url_schema,
        include_full_tracebacks_in_locations,
        traceback_in_locations_limit,
        share_binary_between_hosts,
        share_binary_between_hosts_timeout_ms,
    })
}
#[cfg(test)]
mod factory_parser_tests {
    use super::{parse_float_environment, parse_integer_environment, valid_float_literal};
    use num_bigint::BigInt;

    #[test]
    fn integer_environment_matches_unicode_and_digit_limit_boundaries() {
        assert_eq!(
            parse_integer_environment("  +١٢٣_٤٥٦  "),
            Some(BigInt::from(123_456_u32))
        );
        assert_eq!(
            parse_integer_environment(&"1".repeat(4300))
                .unwrap()
                .to_string()
                .len(),
            4300
        );
        assert!(parse_integer_environment(&"1".repeat(4301)).is_none());
        assert!(parse_integer_environment("_1").is_none());
        assert!(parse_integer_environment("1_").is_none());
        assert!(parse_integer_environment("1__2").is_none());
    }

    #[test]
    fn float_environment_rejects_malformed_underscores_and_accepts_forms() {
        for invalid in ["_1", "1_", "1__2", "1_.0", "1._0", "1e_2", "1e+"] {
            assert!(
                !valid_float_literal(invalid),
                "{invalid} should be rejected"
            );
            assert!(parse_float_environment(invalid).is_none());
        }
        for valid in ["1", ".5", "1.", "1_000.25", "1.0e+2", "١.٢"] {
            assert!(
                parse_float_environment(valid).is_some(),
                "{valid} should parse"
            );
        }
        assert!(parse_float_environment("-Infinity").unwrap().is_infinite());
        assert!(parse_float_environment("nan").unwrap().is_nan());
        assert_eq!(
            parse_float_environment("-nan").unwrap().to_bits(),
            (-f64::NAN).to_bits()
        );
    }
}
