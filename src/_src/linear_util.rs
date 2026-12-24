//! Debug metadata from `jax._src.linear_util`.
//!
//! The transformation and `WrappedFun` portions of the upstream module are
//! intentionally still active.  This file owns the small, immutable metadata
//! value used by those consumers.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use indexmap::IndexMap;
use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

use super::core::{AbstractValueRef, CoreIrValue, SourceError, SourceErrorClass};
use super::deprecations;
use super::deprecations::python_repr;
use super::tree_util::RustTreeAuxValue;

pub use jax_macros::property;

type SourceReprThunk = Arc<dyn Fn() -> Result<String, SourceError> + Send + Sync>;

/// Identity-bearing marker used while a result tree is not available yet.
/// Its source object repr is an explicit provider because Python's default
/// object repr includes a process address that Rust must not fabricate.
#[derive(Clone)]
pub struct InitialResultPaths {
    identity: Arc<()>,
    repr: Option<SourceReprThunk>,
}

impl fmt::Debug for InitialResultPaths {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("InitialResultPaths")
    }
}

impl InitialResultPaths {
    fn singleton() -> Self {
        Self {
            identity: Arc::new(()),
            repr: None,
        }
    }

    /// Returns whether two markers are the same source singleton.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.identity, &other.identity)
    }

    /// Attach the source object's repr supplied by the owning boundary.
    pub fn with_source_repr<F>(&self, repr: F) -> Self
    where
        F: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self {
            identity: self.identity.clone(),
            repr: Some(Arc::new(repr)),
        }
    }

    /// Render the source object's identity repr. The default is the Rust
    /// equivalent's real shared identity address; callers may override it at
    /// an external source boundary when platform formatting must match a
    /// different object-repr convention.
    pub fn try_source_repr(&self) -> Result<String, SourceError> {
        if let Some(repr) = &self.repr {
            return repr();
        }
        Ok(format!(
            "<jax._src.linear_util.InitialResultPaths object at 0x{:x}>",
            Arc::as_ptr(&self.identity) as usize
        ))
    }
}

/// The process-wide initial-result-paths marker.
pub fn initial_result_paths() -> InitialResultPaths {
    static MARKER: std::sync::OnceLock<InitialResultPaths> = std::sync::OnceLock::new();
    MARKER.get_or_init(InitialResultPaths::singleton).clone()
}

/// A source-backed provider for JAX RustTree key paths.
///
/// Implementations must perform the actual `tree_util.generate_key_paths`
/// operation.  The provider returns the upstream `keystr(path)` form; this
/// module only applies linear-util's source-defined cleaning operation.
pub trait KeyPathProvider {
    /// Generate key strings in the source RustTree leaf order.
    fn generate_key_paths(&self) -> Result<Vec<String>, SourceError>;
}

/// The separately retained handled exception behind a suppressed Store error.
#[derive(Debug)]
pub enum StoreHandlerContext {
    /// The comparison or truthiness provider failed.
    Provider(Arc<dyn std::error::Error + Send + Sync>),
    /// The exception active while a source `raise ... from None` was issued.
    Implicit(Arc<dyn std::error::Error + Send + Sync>),
    /// A false comparison handled the original occupied exception.
    Occupied(Arc<StoreException>),
}

impl StoreHandlerContext {
    /// Return the original provider error, when this is a provider context.
    pub fn provider_error(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Provider(error) => Some(error.as_ref()),
            Self::Implicit(_) | Self::Occupied(_) => None,
        }
    }

    /// Return the provider's source error without erasing its source cause.
    pub fn provider_source_error(&self) -> Option<&SourceError> {
        self.provider_error()?.downcast_ref::<SourceError>()
    }

    /// Return the original occupied exception handled by a false comparison.
    pub fn occupied_error(&self) -> Option<&StoreException> {
        match self {
            Self::Provider(_) | Self::Implicit(_) => None,
            Self::Occupied(error) => Some(error),
        }
    }

    /// Return a source exception retained as implicit context.
    pub fn implicit_error(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Implicit(error) => Some(error.as_ref()),
            Self::Provider(_) | Self::Occupied(_) => None,
        }
    }
}

/// The exact exception raised by an occupied or empty source store.
#[derive(Debug)]
pub struct StoreException {
    message: &'static str,
    handler_context: Option<Arc<StoreHandlerContext>>,
    suppress_context: bool,
}

impl Clone for StoreException {
    fn clone(&self) -> Self {
        Self {
            message: self.message,
            handler_context: self.handler_context.clone(),
            suppress_context: self.suppress_context,
        }
    }
}

impl PartialEq for StoreException {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
    }
}

impl Eq for StoreException {}

impl StoreException {
    fn occupied() -> Self {
        Self {
            message: "Store occupied",
            handler_context: None,
            suppress_context: false,
        }
    }

    fn occupied_not_equal() -> Self {
        Self {
            message: "Store occupied with not-equal value",
            handler_context: None,
            suppress_context: false,
        }
    }

    fn empty() -> Self {
        Self {
            message: "Store empty",
            handler_context: None,
            suppress_context: false,
        }
    }

    fn neither_store_occupied() -> Self {
        Self {
            message: "neither store occupied",
            handler_context: None,
            suppress_context: true,
        }
    }

    fn both_stores_occupied() -> Self {
        Self {
            message: "both stores occupied",
            handler_context: None,
            suppress_context: false,
        }
    }

    fn with_context(mut self, context: StoreHandlerContext) -> Self {
        self.handler_context = Some(Arc::new(context));
        self.suppress_context = true;
        self
    }

    /// Return the handled exception context, while `source()` remains `None`.
    pub fn handler_context(&self) -> Option<&StoreHandlerContext> {
        self.handler_context.as_deref()
    }

    /// Whether display should suppress the handled context (`raise ... from None`).
    pub fn suppresses_context(&self) -> bool {
        self.suppress_context
    }
}

impl fmt::Display for StoreException {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message)
    }
}

impl std::error::Error for StoreException {}

/// Identity-bearing adaptation of the source `_EMPTY_STORE_VALUE` object.
#[derive(Clone, Debug)]
pub struct EmptyStoreValue(Arc<()>);

impl EmptyStoreValue {
    /// Construct a fresh marker object, analogous to `EmptyStoreValue()` in
    /// the source. Only the process singleton returned by
    /// [`empty_store_value`] represents an empty store.
    pub fn new() -> Self {
        Self(Arc::new(()))
    }

    /// Alias making the source distinction between fresh and canonical
    /// marker instances explicit at Rust call sites.
    pub fn fresh() -> Self {
        Self::new()
    }

    /// Test source identity rather than value equality.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl PartialEq for EmptyStoreValue {
    fn eq(&self, other: &Self) -> bool {
        self.is_same(other)
    }
}

impl Eq for EmptyStoreValue {}

impl Hash for EmptyStoreValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

impl Default for EmptyStoreValue {
    fn default() -> Self {
        Self::new()
    }
}

/// Return the one process-wide empty-store marker.
pub fn empty_store_value() -> EmptyStoreValue {
    static EMPTY: OnceLock<EmptyStoreValue> = OnceLock::new();
    EMPTY.get_or_init(|| EmptyStoreValue(Arc::new(()))).clone()
}

/// Source-spelled alias for the singleton empty marker.
pub fn _empty_store_value() -> EmptyStoreValue {
    empty_store_value()
}

enum StoreState<T> {
    Empty(EmptyStoreValue),
    Occupied(Arc<T>),
}

/// Single-assignment storage preserving stored-value identity through `Arc`.
///
/// `Store<Option<T>>` is the source-equivalent way to store a valid `None`;
/// emptiness is represented by the separate identity-bearing marker.
pub struct Store<T> {
    state: Mutex<StoreState<T>>,
}

impl<T> Store<T> {
    /// Create an empty store using the process singleton marker.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(StoreState::Empty(empty_store_value())),
        }
    }

    /// Store one value. A second store attempt is rejected without replacing
    /// the original value.
    pub fn store(&self, value: T) -> Result<(), StoreException>
    where
        T: Any + 'static,
    {
        let mut state = self.state.lock().expect("store mutex poisoned");
        if matches!(*state, StoreState::Occupied(_)) {
            return Err(StoreException::occupied());
        }
        if is_canonical_empty_value(&value) {
            return Ok(());
        }
        *state = StoreState::Occupied(Arc::new(value));
        Ok(())
    }

    /// Clear the store, dropping any old value after releasing the mutex.
    pub fn reset(&self) {
        let old = {
            let mut state = self.state.lock().expect("store mutex poisoned");
            std::mem::replace(&mut *state, StoreState::Empty(empty_store_value()))
        };
        drop(old);
    }

    /// Return the stored value handle, preserving object identity.
    #[property]
    pub fn val(&self) -> Result<Arc<T>, StoreException> {
        let state = self.state.lock().expect("store mutex poisoned");
        match &*state {
            StoreState::Occupied(value) => Ok(value.clone()),
            StoreState::Empty(_) => Err(StoreException::empty()),
        }
    }

    /// Source `__bool__`/`__nonzero__` equivalent.
    pub fn is_occupied(&self) -> bool {
        let state = self.state.lock().expect("store mutex poisoned");
        match &*state {
            StoreState::Occupied(_) => true,
            StoreState::Empty(marker) => {
                debug_assert!(marker.is_same(marker));
                false
            }
        }
    }

    fn current(&self) -> Option<Arc<T>> {
        let state = self.state.lock().expect("store mutex poisoned");
        match &*state {
            StoreState::Occupied(value) => Some(value.clone()),
            StoreState::Empty(_) => None,
        }
    }
}

impl<T> Default for Store<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Merge two source auxiliary-store reads in source order.
///
/// The first callback runs exactly once. A `StoreException` from it means the
/// second callback must be attempted; any other error propagates immediately.
/// A successful first read still probes the second callback once to ensure it
/// is empty. Concrete error identity is retained in the boxed provider
/// boundary, while StoreException classification uses the outer concrete
/// error identity rather than display text or an arbitrary source chain.
pub fn merge_linear_aux<T, F1, F2, E1, E2>(
    aux1: F1,
    aux2: F2,
) -> Result<(bool, Arc<T>), Box<dyn std::error::Error + Send + Sync>>
where
    F1: FnOnce() -> Result<Arc<T>, E1>,
    F2: FnOnce() -> Result<Arc<T>, E2>,
    E1: std::error::Error + Send + Sync + 'static,
    E2: std::error::Error + Send + Sync + 'static,
{
    match aux1() {
        Ok(out1) => match aux2() {
            Ok(_out2) => Err(Box::new(StoreException::both_stores_occupied())),
            Err(error) if is_store_exception(&error) => Ok((true, out1)),
            Err(error) => Err(Box::new(error)),
        },
        Err(error) if is_store_exception(&error) => match aux2() {
            Ok(out2) => Ok((false, out2)),
            Err(error) if is_store_exception(&error) => {
                let neither = StoreException::neither_store_occupied()
                    .with_context(StoreHandlerContext::Implicit(Arc::new(error)));
                Err(Box::new(neither))
            }
            Err(error) => Err(Box::new(error)),
        },
        Err(error) => Err(Box::new(error)),
    }
}

fn is_store_exception<E: std::error::Error + 'static>(error: &E) -> bool {
    let error = error as &(dyn std::error::Error + 'static);
    error.downcast_ref::<StoreException>().is_some()
}

/// Equality-aware single-assignment storage.
pub struct EqualStore<T> {
    store: Store<T>,
}

impl<T> EqualStore<T> {
    /// Create an empty equality-aware store.
    pub fn new() -> Self {
        Self {
            store: Store::new(),
        }
    }

    /// Return the stored value handle, preserving object identity.
    #[property]
    pub fn val(&self) -> Result<Arc<T>, StoreException> {
        self.store.val()
    }

    /// Clear this store.
    pub fn reset(&self) {
        self.store.reset();
    }

    /// Store using ordinary Rust equality. This is the direct adaptation for
    /// values whose comparison and truthiness are infallible.
    pub fn store(&self, value: T) -> Result<(), StoreException>
    where
        T: Any + 'static + PartialEq,
    {
        self.store_with(value, |old, new| Ok::<bool, StoreException>(old == new))
    }

    /// Store using one explicit source equality/truthiness provider.
    ///
    /// The provider runs outside all storage locks. Any provider failure is
    /// suppressed exactly like `raise StoreException("Store occupied") from
    /// None` in the source, while a false result raises the distinct
    /// not-equal message. A true result retains the original object.
    pub fn store_with<F, E>(&self, value: T, equal_truthy: F) -> Result<(), StoreException>
    where
        T: Any + 'static,
        F: FnOnce(&T, &T) -> Result<bool, E>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let Some(old) = self.store.current() else {
            return self.store.store(value);
        };

        let occupied = StoreException::occupied();
        match equal_truthy(old.as_ref(), &value) {
            Ok(true) => Ok(()),
            Ok(false) => Err(StoreException::occupied_not_equal()
                .with_context(StoreHandlerContext::Occupied(Arc::new(occupied)))),
            Err(error) => {
                Err(occupied.with_context(StoreHandlerContext::Provider(Arc::new(error))))
            }
        }
    }

    /// Whether this store currently contains a value.
    pub fn is_occupied(&self) -> bool {
        self.store.is_occupied()
    }
}

/// Return whether an owned insertion value is the canonical source marker.
///
/// The direct marker and the established `Arc<dyn Any + Send + Sync>` object
/// handle are the supported typed representations. Other wrappers are not
/// recursively inspected or assigned marker semantics.
fn is_canonical_empty_value<T: Any + 'static>(value: &T) -> bool {
    let value = value as &dyn Any;
    if let Some(marker) = value.downcast_ref::<EmptyStoreValue>() {
        return marker.is_same(&empty_store_value());
    }
    if let Some(handle) = value.downcast_ref::<Arc<dyn Any + Send + Sync>>() {
        return handle
            .as_ref()
            .downcast_ref::<EmptyStoreValue>()
            .is_some_and(|marker| marker.is_same(&empty_store_value()));
    }
    false
}

impl<T> Default for EqualStore<T> {
    fn default() -> Self {
        Self::new()
    }
}

type ResultPathThunk = Arc<dyn Fn() -> Result<Vec<String>, SourceError> + Send + Sync>;
type ResultPathReprThunk = Arc<dyn Fn() -> Result<String, SourceError> + Send + Sync>;

/// The four source representations accepted by `DebugInfo.result_paths`.
pub enum ResultPaths {
    /// The identity marker used before a thunk is installed.
    Initial(InitialResultPaths),
    /// Resolved paths.
    Known(Arc<[String]>),
    /// A deferred source callback. It is only evaluated by
    /// [`DebugInfo::resolve_result_paths`].
    Callable(ResultPathThunk),
    /// A deferred callback with an explicit source representation provider.
    CallableWithRepr {
        callback: ResultPathThunk,
        repr: ResultPathReprThunk,
    },
    /// Unknown paths (`None` in the source named tuple).
    Unknown,
}

impl Clone for ResultPaths {
    fn clone(&self) -> Self {
        match self {
            Self::Initial(value) => Self::Initial(value.clone()),
            Self::Known(value) => Self::Known(value.clone()),
            Self::Callable(value) => Self::Callable(value.clone()),
            Self::CallableWithRepr { callback, repr } => Self::CallableWithRepr {
                callback: callback.clone(),
                repr: repr.clone(),
            },
            Self::Unknown => Self::Unknown,
        }
    }
}

impl PartialEq for ResultPaths {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Initial(a), Self::Initial(b)) => a.is_same(b),
            (Self::Known(a), Self::Known(b)) => a == b,
            (Self::Callable(a), Self::Callable(b)) => Arc::ptr_eq(a, b),
            (
                Self::CallableWithRepr { callback: a, .. },
                Self::CallableWithRepr { callback: b, .. },
            ) => Arc::ptr_eq(a, b),
            (Self::Unknown, Self::Unknown) => true,
            _ => false,
        }
    }
}

impl Eq for ResultPaths {}

impl Hash for ResultPaths {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Initial(v) => (Arc::as_ptr(&v.identity) as usize).hash(state),
            Self::Known(v) => v.hash(state),
            Self::Callable(cb) => (Arc::as_ptr(cb) as *const () as usize).hash(state),
            Self::CallableWithRepr { callback, .. } => {
                (Arc::as_ptr(callback) as *const () as usize).hash(state)
            }
            Self::Unknown => {}
        }
    }
}

impl fmt::Debug for ResultPaths {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initial(_) => formatter.write_str("InitialResultPaths"),
            Self::Known(value) => formatter.debug_tuple("Known").field(value).finish(),
            Self::Callable(_) => formatter.write_str("Callable(<thunk>)"),
            Self::CallableWithRepr { .. } => formatter.write_str("Callable(<thunk>, <repr>)"),
            Self::Unknown => formatter.write_str("Unknown"),
        }
    }
}

impl ResultPaths {
    /// Construct resolved paths while sharing their immutable allocation.
    pub fn known(paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::Known(paths.into_iter().map(Into::into).collect::<Vec<_>>().into())
    }

    /// Construct the deferred callback representation.
    pub fn callable<F>(callback: F) -> Self
    where
        F: Fn() -> Result<Vec<String>, SourceError> + Send + Sync + 'static,
    {
        Self::Callable(Arc::new(callback))
    }

    /// Construct a deferred callback with an explicit source repr provider.
    pub fn callable_with_repr<F, R>(callback: F, repr: R) -> Self
    where
        F: Fn() -> Result<Vec<String>, SourceError> + Send + Sync + 'static,
        R: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self::CallableWithRepr {
            callback: Arc::new(callback),
            repr: Arc::new(repr),
        }
    }

    /// Construct the source singleton representation.
    pub fn initial() -> Self {
        Self::Initial(initial_result_paths())
    }

    /// Construct the source singleton with an explicit object repr provider.
    pub fn initial_with_repr<F>(repr: F) -> Self
    where
        F: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self::Initial(initial_result_paths().with_source_repr(repr))
    }

    /// Returns resolved paths when this value is known.
    pub fn as_slice(&self) -> Option<&[String]> {
        match self {
            Self::Known(paths) => Some(paths),
            _ => None,
        }
    }
}

/// Immutable metadata about a traced function and its flattened arguments/results.
///
/// ```compile_fail
/// use jax::_src::linear_util::{DebugInfo, ResultPaths};
/// let mut info = DebugInfo::new("jit", "f", None, ResultPaths::Unknown);
/// info.traced_for = "grad".into();
/// ```
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DebugInfo {
    traced_for: Arc<str>,
    func_src_info: Arc<str>,
    arg_names: Option<Arc<[String]>>,
    result_paths: ResultPaths,
}

impl DebugInfo {
    /// Construct the source named-tuple equivalent.
    pub fn new(
        traced_for: impl Into<String>,
        func_src_info: impl Into<String>,
        arg_names: Option<Vec<String>>,
        result_paths: ResultPaths,
    ) -> Self {
        Self {
            traced_for: Arc::from(traced_for.into()),
            func_src_info: Arc::from(func_src_info.into()),
            arg_names: arg_names.map(Into::into),
            result_paths,
        }
    }

    /// Read-only access to the source `traced_for` field.
    pub fn traced_for(&self) -> &Arc<str> {
        &self.traced_for
    }

    /// Read-only access to the source `func_src_info` field.
    pub fn func_src_info(&self) -> &Arc<str> {
        &self.func_src_info
    }

    /// Read-only access to the source `arg_names` field.
    pub fn arg_names(&self) -> Option<&Arc<[String]>> {
        self.arg_names.as_ref()
    }

    /// Read-only access to the source `result_paths` field.
    pub fn result_paths(&self) -> &ResultPaths {
        &self.result_paths
    }

    /// Render the NamedTuple representation used by source assertion
    /// diagnostics rather than Rust's struct-style `Debug` form. A bare
    /// callable result-path thunk has no representable source identity;
    /// callers requiring an assertion diagnostic for it must construct the
    /// value with [`ResultPaths::callable_with_repr`].
    pub fn try_source_repr(&self) -> Result<String, SourceError> {
        Ok(format!(
            "DebugInfo(traced_for={}, func_src_info={}, arg_names={}, result_paths={})",
            python_repr(self.traced_for.as_ref()),
            python_repr(self.func_src_info.as_ref()),
            self.arg_names
                .as_deref()
                .map_or_else(|| "None".to_owned(), source_tuple_repr),
            self.result_paths_source_repr()?,
        ))
    }

    fn result_paths_source_repr(&self) -> Result<String, SourceError> {
        match &self.result_paths {
            ResultPaths::Unknown => Ok("None".to_owned()),
            ResultPaths::Known(values) => Ok(source_tuple_repr(values)),
            ResultPaths::Initial(marker) => marker.try_source_repr(),
            ResultPaths::Callable(_) => Err(SourceError::new(
                super::core::SourceErrorClass::ProviderError,
                "DebugInfo result_paths requires a source representation provider",
            )),
            ResultPaths::CallableWithRepr { repr, .. } => repr(),
        }
    }

    /// Explicit replacement, analogous to `NamedTuple._replace`.
    pub fn replace(&self, replacement: DebugInfoReplacement) -> Self {
        Self {
            traced_for: replacement
                .traced_for
                .map(Arc::from)
                .unwrap_or_else(|| self.traced_for.clone()),
            func_src_info: replacement
                .func_src_info
                .map(Arc::from)
                .unwrap_or_else(|| self.func_src_info.clone()),
            arg_names: replacement
                .arg_names
                .map(|value| value.map(Into::into))
                .unwrap_or_else(|| self.arg_names.clone()),
            result_paths: replacement
                .result_paths
                .unwrap_or_else(|| self.result_paths.clone()),
        }
    }

    /// Return a copy with result paths resolved. The initial marker is an
    /// assertion failure, matching the upstream identity assertion.
    pub fn resolve_result_paths(&self) -> Result<Self, SourceError> {
        match &self.result_paths {
            ResultPaths::Initial(marker) => {
                assert!(
                    !marker.is_same(&initial_result_paths()),
                    "initial result paths were not replaced"
                );
                unreachable!()
            }
            ResultPaths::Callable(callback) => {
                let paths = callback()?;
                Ok(self.replace(DebugInfoReplacement {
                    result_paths: Some(ResultPaths::known(paths)),
                    ..DebugInfoReplacement::default()
                }))
            }
            ResultPaths::CallableWithRepr { callback, .. } => {
                let paths = callback()?;
                Ok(self.replace(DebugInfoReplacement {
                    result_paths: Some(ResultPaths::known(paths)),
                    ..DebugInfoReplacement::default()
                }))
            }
            ResultPaths::Known(_) | ResultPaths::Unknown => Ok(self.clone()),
        }
    }

    /// The first space-delimited component, as in `func_src_info.split(" ")[0]`.
    pub fn func_name(&self) -> &str {
        self.func_src_info.split(' ').next().unwrap_or("")
    }

    /// Replace only the function-name component, preserving source spacing.
    pub fn replace_func_name(&self, name: impl Into<String>) -> Self {
        let mut components: Vec<&str> = self.func_src_info.split(' ').collect();
        if components.is_empty() {
            components.push("");
        }
        let mut source = name.into();
        if components.len() > 1 {
            source.push(' ');
            source.push_str(&components[1..].join(" "));
        }
        self.replace(DebugInfoReplacement {
            func_src_info: Some(source),
            ..DebugInfoReplacement::default()
        })
    }

    /// Delegate result-tree traversal to a source-backed provider.
    pub fn set_result_paths<P: KeyPathProvider>(&self, value: &P) -> Result<Self, SourceError> {
        let paths = value
            .generate_key_paths()?
            .into_iter()
            .map(|path| format!("result{}", clean_keystr_arg_names(&path)))
            .collect::<Vec<_>>();
        Ok(self.replace(DebugInfoReplacement {
            result_paths: Some(ResultPaths::known(paths)),
            ..DebugInfoReplacement::default()
        }))
    }

    /// Return the filename parsed by the exact source regex.
    pub fn func_filename(&self) -> Option<String> {
        parse_func_src_info(&self.func_src_info).map(|(filename, _)| filename)
    }

    /// Return the source line using arbitrary-precision Unicode decimal parsing.
    pub fn func_lineno(&self) -> Option<BigInt> {
        parse_func_src_info(&self.func_src_info).map(|(_, line)| line)
    }

    pub fn safe_arg_names(&self, expected_count: usize) -> Vec<String> {
        self.assert_arg_names(expected_count);
        self.arg_names
            .as_deref()
            .map_or_else(|| vec![String::new(); expected_count], ToOwned::to_owned)
    }

    pub fn assert_arg_names(&self, expected_count: usize) {
        self.try_assert_arg_names(expected_count)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// Check the source argument-name invariant without unwinding.  The
    /// constructor uses this form so a malformed debug payload remains a
    /// classified source assertion failure.
    pub fn try_assert_arg_names(&self, expected_count: usize) -> Result<(), SourceError> {
        if self
            .arg_names
            .as_deref()
            .is_none_or(|names| names.len() == expected_count)
        {
            Ok(())
        } else {
            let repr = self.try_source_repr()?;
            Err(SourceError::new(
                super::core::SourceErrorClass::AssertionError,
                format!("({}, {repr})", expected_count),
            ))
        }
    }

    pub fn filter_arg_names(&self, keep: &[bool]) -> Option<Vec<String>> {
        self.arg_names.as_ref().map(|_| {
            self.safe_arg_names(keep.len())
                .into_iter()
                .zip(keep.iter().copied())
                .filter_map(|(value, keep)| keep.then_some(value))
                .collect()
        })
    }

    pub fn safe_result_paths(&self, expected_count: usize) -> Vec<String> {
        let ResultPaths::Known(paths) = &self.result_paths else {
            assert!(
                matches!(self.result_paths, ResultPaths::Unknown),
                "{:?}",
                self
            );
            return vec![String::new(); expected_count];
        };
        self.assert_result_paths(expected_count);
        paths.to_vec()
    }

    pub fn assert_result_paths(&self, expected_count: usize) {
        self.try_assert_result_paths(expected_count)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// Check the source result-path invariant without unwinding.
    pub fn try_assert_result_paths(&self, expected_count: usize) -> Result<(), SourceError> {
        match &self.result_paths {
            ResultPaths::Unknown => Ok(()),
            ResultPaths::Known(paths) if paths.len() == expected_count => Ok(()),
            ResultPaths::Known(_) => self.assertion_error(Some(expected_count)),
            ResultPaths::Initial(_)
            | ResultPaths::Callable(_)
            | ResultPaths::CallableWithRepr { .. } => self.assertion_error(None),
        }
    }

    fn assertion_error(&self, expected_count: Option<usize>) -> Result<(), SourceError> {
        let repr = self.try_source_repr()?;
        let message = expected_count.map_or(repr.clone(), |count| format!("({count}, {repr})"));
        Err(SourceError::new(
            super::core::SourceErrorClass::AssertionError,
            message,
        ))
    }

    pub fn filter_result_paths(&self, keep: &[bool]) -> Option<Vec<String>> {
        let ResultPaths::Known(paths) = &self.result_paths else {
            assert!(
                matches!(self.result_paths, ResultPaths::Unknown),
                "{:?}",
                self
            );
            return None;
        };
        Some(
            paths
                .iter()
                .zip(keep.iter().copied())
                .filter_map(|(value, keep)| keep.then_some(value.clone()))
                .collect(),
        )
    }

    pub fn with_unknown_names(&self) -> Self {
        self.replace(DebugInfoReplacement {
            arg_names: Some(None),
            result_paths: Some(ResultPaths::Unknown),
            ..DebugInfoReplacement::default()
        })
    }
}

fn source_tuple_repr(values: &[String]) -> String {
    match values {
        [] => "()".to_owned(),
        [value] => format!("({},)", python_repr(value)),
        values => format!(
            "({})",
            values
                .iter()
                .map(|value| python_repr(value))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Function-shaped constructor for callers that mirror the source helper
/// style. It intentionally uses a distinct internal macro export name so a
/// future `api_util::debug_info` can occupy the root macro namespace.
pub fn debug_info(
    traced_for: impl Into<String>,
    func_src_info: impl Into<String>,
    arg_names: Option<Vec<String>>,
    result_paths: ResultPaths,
) -> DebugInfo {
    DebugInfo::new(traced_for, func_src_info, arg_names, result_paths)
}

/// Explicit field update for [`DebugInfo::replace`]. `None` means unchanged;
/// `Some(None)` clears an optional field.
#[derive(Default)]
pub struct DebugInfoReplacement {
    pub traced_for: Option<String>,
    pub func_src_info: Option<String>,
    pub arg_names: Option<Option<Vec<String>>>,
    pub result_paths: Option<ResultPaths>,
}

/// The warning-producing missing-debug-info compatibility helper.
#[track_caller]
pub fn missing_debug_info(for_what: &str) -> Result<DebugInfo, deprecations::DeprecationError> {
    let message = format!(
        "{for_what} is missing a DebugInfo object. This behavior is deprecated, use api_util.debug_info() to construct a proper DebugInfo object and propagate it to this function. See https://github.com/jax-ml/jax/issues/26480 for more details."
    );
    deprecations::warn_with_category(&message, "DeprecationWarning", 2_i8)?;
    Ok(DebugInfo::new(
        "missing_debug_info",
        "<missing_debug_info>",
        None,
        ResultPaths::Unknown,
    ))
}

/// Source-spelled compatibility alias for [`missing_debug_info`].
#[track_caller]
pub fn _missing_debug_info(for_what: &str) -> Result<DebugInfo, deprecations::DeprecationError> {
    missing_debug_info(for_what)
}

/// Source spelling retained as a public Rust helper for callers that need the
/// exact clean operation without constructing metadata.
pub fn clean_keystr_arg_names(path: &str) -> String {
    let mut result = String::with_capacity(path.len());
    let mut rest = path;
    while let Some(start) = rest.find("<flat index ") {
        result.push_str(&rest[..start]);
        let after = &rest[start + 12..];
        let Some(end) = after.find('>') else {
            result.push_str(&rest[start..]);
            return result;
        };
        if end == 0 {
            result.push_str(&rest[start..start + 12 + end + 1]);
            rest = &after[end + 1..];
            continue;
        }
        result.push_str(&after[..end]);
        rest = &after[end + 1..];
    }
    result.push_str(rest);
    result
}

fn parse_func_src_info(source: &str) -> Option<(String, BigInt)> {
    // Python's `$` accepts one terminal newline, while `.` does not accept an
    // embedded newline. Do exactly that rather than trimming arbitrary text.
    let source = source.strip_suffix('\n').unwrap_or(source);
    let first_space = source.find(' ')?;
    if first_space == 0 {
        return None;
    }
    let remainder = &source[first_space..];
    let location = remainder.strip_prefix(" at ")?;
    let colon = location.rfind(':')?;
    let filename = &location[..colon];
    let digits = &location[colon + 1..];
    if filename.is_empty()
        || filename.contains('\n')
        || digits.is_empty()
        || !digits.chars().all(is_decimal_digit)
    {
        return None;
    }
    Some((filename.to_owned(), parse_unicode_integer(digits)))
}

fn is_decimal_digit(character: char) -> bool {
    get_general_category(character) == GeneralCategory::DecimalNumber
        && decimal_value(character).is_some()
}

fn decimal_value(character: char) -> Option<u32> {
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

fn parse_unicode_integer(digits: &str) -> BigInt {
    digits.chars().fold(BigInt::from(0_u8), |value, character| {
        value * 10_u8 + decimal_value(character).expect("validated decimal digit")
    })
}

/// Callable signature wrapped by [`WrappedFun`].
pub type WrappedCallable = Arc<
    dyn Fn(&[CoreIrValue], &IndexMap<String, CoreIrValue>) -> Result<CoreIrValue, SourceError>
        + Send
        + Sync,
>;

/// Generator-style transform step signature applied by [`WrappedFun::wrap`].
pub type TransformGenerator = Arc<
    dyn Fn(
            WrappedCallable,
            Option<WrappedStore>,
            &[RustTreeAuxValue],
            &[CoreIrValue],
            &IndexMap<String, CoreIrValue>,
        ) -> Result<CoreIrValue, SourceError>
        + Send
        + Sync,
>;

/// Auxiliary store slot attached to one transformation layer of [`WrappedFun`].
#[derive(Clone)]
pub enum WrappedStore {
    Store(Arc<Store<CoreIrValue>>),
    EqualStore(Arc<EqualStore<CoreIrValue>>),
}

impl WrappedStore {
    pub fn store_val(&self, val: CoreIrValue) -> Result<(), StoreException> {
        match self {
            Self::Store(s) => s.store(val),
            Self::EqualStore(s) => s.store_with(val, |old, new| {
                let eq = match (
                    (&**old as &dyn Any).downcast_ref::<RustTreeAuxValue>(),
                    (&**new as &dyn Any).downcast_ref::<RustTreeAuxValue>(),
                ) {
                    (Some(a), Some(b)) => a == b,
                    _ => Arc::ptr_eq(old, new),
                };
                Ok::<bool, std::convert::Infallible>(eq)
            }),
        }
    }

    pub fn val(&self) -> Result<Arc<CoreIrValue>, StoreException> {
        match self {
            Self::Store(s) => s.val(),
            Self::EqualStore(s) => s.val(),
        }
    }

    pub fn reset(&self) {
        match self {
            Self::Store(s) => s.reset(),
            Self::EqualStore(s) => s.reset(),
        }
    }
}

/// Auxiliary-output thunk returned by [`transformation_with_aux2`].
pub type AuxOutThunk = Arc<dyn Fn() -> Result<Arc<CoreIrValue>, StoreException> + Send + Sync>;

/// Represents a function `f` together with stacked transformations, stores,
/// static parameters, optional input type, and [`DebugInfo`].
#[derive(Clone)]
pub struct WrappedFun {
    f_id: usize,
    f: WrappedCallable,
    f_transformed: WrappedCallable,
    transforms: Vec<(usize, String, Vec<RustTreeAuxValue>)>,
    stores: Vec<Option<WrappedStore>>,
    params: Vec<(String, RustTreeAuxValue)>,
    raw_params: IndexMap<String, CoreIrValue>,
    in_type: Option<Vec<AbstractValueRef>>,
    debug_info: DebugInfo,
    name: String,
}

impl WrappedFun {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn f_id(&self) -> usize {
        self.f_id
    }

    pub fn transforms(&self) -> &[(usize, String, Vec<RustTreeAuxValue>)] {
        &self.transforms
    }

    pub fn stores(&self) -> &[Option<WrappedStore>] {
        &self.stores
    }

    pub fn params(&self) -> &[(String, RustTreeAuxValue)] {
        &self.params
    }

    pub fn in_type(&self) -> Option<&[AbstractValueRef]> {
        self.in_type.as_deref()
    }

    pub fn debug_info(&self) -> &DebugInfo {
        &self.debug_info
    }

    pub fn wrap(
        &self,
        gen_id: usize,
        gen_name: impl Into<String>,
        gen_fn: TransformGenerator,
        gen_static_args: Vec<RustTreeAuxValue>,
        out_store: Option<WrappedStore>,
    ) -> Self {
        let prev = Arc::clone(&self.f_transformed);
        let static_args_clone = gen_static_args.clone();
        let store_clone = out_store.clone();
        let f_transformed: WrappedCallable = Arc::new(move |args, kwargs| {
            gen_fn(
                Arc::clone(&prev),
                store_clone.clone(),
                &static_args_clone,
                args,
                kwargs,
            )
        });
        let mut transforms = Vec::with_capacity(self.transforms.len() + 1);
        transforms.push((gen_id, gen_name.into(), gen_static_args));
        transforms.extend(self.transforms.iter().cloned());

        let mut stores = Vec::with_capacity(self.stores.len() + 1);
        stores.push(out_store);
        stores.extend(self.stores.iter().cloned());

        Self {
            f_id: self.f_id,
            f: Arc::clone(&self.f),
            f_transformed,
            transforms,
            stores,
            params: self.params.clone(),
            raw_params: self.raw_params.clone(),
            in_type: None,
            debug_info: self.debug_info.clone(),
            name: self.name.clone(),
        }
    }

    pub fn populate_stores(
        &self,
        other_stores: &[Option<WrappedStore>],
    ) -> Result<(), StoreException> {
        for (self_store, other_store) in self.stores.iter().zip(other_stores.iter()) {
            if let (Some(self_s), Some(other_s)) = (self_store, other_store) {
                let val = other_s.val()?;
                self_s.store_val(Arc::clone(&*val))?;
            }
        }
        Ok(())
    }

    pub fn call_wrapped(
        &self,
        args: &[CoreIrValue],
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        (self.f_transformed)(args, kwargs)
    }

    pub fn replace_debug_info(&self, dbg: DebugInfo) -> Self {
        let mut cloned = self.clone();
        cloned.debug_info = dbg;
        cloned
    }

    pub fn with_unknown_names(&self) -> Self {
        self.replace_debug_info(self.debug_info.with_unknown_names())
    }
}

impl fmt::Debug for WrappedFun {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Wrapped function:\n")?;
        for (i, (_, gen_name, args)) in self.transforms.iter().enumerate() {
            writeln!(formatter, "{i}   : {gen_name}   {args:?}")?;
        }
        writeln!(formatter, "Core: {}", self.name)
    }
}

impl PartialEq for WrappedFun {
    fn eq(&self, other: &Self) -> bool {
        let in_type_eq = match (&self.in_type, &other.in_type) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.ptr_eq(y))
            }
            _ => false,
        };
        self.f_id == other.f_id
            && self.transforms == other.transforms
            && self.params == other.params
            && in_type_eq
            && self.debug_info == other.debug_info
    }
}

impl Eq for WrappedFun {}

impl Hash for WrappedFun {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.f_id.hash(state);
        self.transforms.hash(state);
        self.params.hash(state);
        if let Some(in_type) = &self.in_type {
            true.hash(state);
            in_type.len().hash(state);
            for aval in in_type {
                aval.allocation_id().hash(state);
            }
        } else {
            false.hash(state);
        }
        self.debug_info.hash(state);
    }
}

/// Source `lu.wrap_init`: wraps a callable into a [`WrappedFun`] with sorted
/// static params and `ResultPaths::Unknown`.
pub fn wrap_init(
    name: impl Into<String>,
    f: WrappedCallable,
    params: Option<IndexMap<String, (CoreIrValue, RustTreeAuxValue)>>,
    debug_info: DebugInfo,
) -> WrappedFun {
    let name = name.into();
    let f_id = Arc::as_ptr(&f) as *const () as usize;
    let mut sorted_params = Vec::new();
    let mut raw_params = IndexMap::new();
    if let Some(params) = params {
        let mut entries: Vec<(String, (CoreIrValue, RustTreeAuxValue))> =
            params.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, (raw, aux)) in entries {
            sorted_params.push((k.clone(), aux));
            raw_params.insert(k, raw);
        }
    }
    let debug_info = debug_info.replace(DebugInfoReplacement {
        result_paths: Some(ResultPaths::Unknown),
        ..DebugInfoReplacement::default()
    });
    let f_inner = Arc::clone(&f);
    let captured_params = raw_params.clone();
    let f_transformed: WrappedCallable = Arc::new(move |args, kwargs| {
        if captured_params.is_empty() {
            f_inner(args, kwargs)
        } else {
            let mut merged = kwargs.clone();
            for (k, v) in &captured_params {
                merged.insert(k.clone(), Arc::clone(v));
            }
            f_inner(args, &merged)
        }
    });
    WrappedFun {
        f_id,
        f,
        f_transformed,
        transforms: Vec::new(),
        stores: Vec::new(),
        params: sorted_params,
        raw_params,
        in_type: None,
        debug_info,
        name,
    }
}

/// Source `lu.annotate`: attach an optional input type to a [`WrappedFun`].
pub fn annotate(
    fun: &WrappedFun,
    in_type: Option<Vec<AbstractValueRef>>,
) -> Result<WrappedFun, SourceError> {
    if fun.in_type.is_some() {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "WrappedFun already has an input type",
        ));
    }
    let Some(in_type) = in_type else {
        return Ok(fun.clone());
    };
    let mut annotated = fun.clone();
    annotated.in_type = Some(in_type);
    Ok(annotated)
}

/// Source `lu.transformation2`: attach one transformation layer without a store.
pub fn transformation2(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
) -> WrappedFun {
    fun.wrap(gen_id, gen_name, gen_fn, gen_static_args, None)
}

/// Compatibility entrypoint for the legacy source spelling.
///
/// The Rust boundary accepts the already-normalized [`TransformGenerator`]
/// callback; generator-coroutine adaptation remains at the Python/native
/// caller boundary.
pub fn transformation(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
) -> WrappedFun {
    transformation2(gen_id, gen_name, gen_fn, fun, gen_static_args)
}

/// Source `lu.transformation_with_aux2`: attach one transformation layer with
/// an auxiliary output store and thunk.
pub fn transformation_with_aux2(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
    use_eq_store: bool,
    unk_names: bool,
) -> (WrappedFun, AuxOutThunk) {
    let out_store = if use_eq_store {
        WrappedStore::EqualStore(Arc::new(EqualStore::new()))
    } else {
        WrappedStore::Store(Arc::new(Store::new()))
    };
    let thunk_store = out_store.clone();
    let out_thunk: AuxOutThunk = Arc::new(move || thunk_store.val());
    let mut wrapped = fun.wrap(gen_id, gen_name, gen_fn, gen_static_args, Some(out_store));
    if unk_names {
        wrapped = wrapped.with_unknown_names();
    }
    (wrapped, out_thunk)
}

/// Compatibility entrypoint for the legacy auxiliary-transform spelling.
///
/// The auxiliary value is retained in the wrapped store; callers that need a
/// thunk should use [`transformation_with_aux2`].
pub fn transformation_with_aux(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
) -> WrappedFun {
    transformation_with_aux2(
        gen_id,
        gen_name,
        gen_fn,
        fun,
        gen_static_args,
        false,
        false,
    )
    .0
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct WrappedCacheKey {
    transforms: Vec<(usize, String, Vec<RustTreeAuxValue>)>,
    params: Vec<(String, RustTreeAuxValue)>,
    in_type_ids: Option<Vec<usize>>,
    args: Vec<RustTreeAuxValue>,
    trace_context: RustTreeAuxValue,
}

type WrappedCacheEntry = (CoreIrValue, Vec<Option<WrappedStore>>);

/// Source `lu.cache` equivalent: per-function memoization keyed by
/// transforms, params, input types, static args, and trace context.
#[derive(Default)]
pub struct WrappedFunCache {
    caches: RwLock<HashMap<usize, HashMap<WrappedCacheKey, WrappedCacheEntry>>>,
}

impl WrappedFunCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn call_cached<F>(
        &self,
        fun: &WrappedFun,
        args: Vec<RustTreeAuxValue>,
        trace_context: RustTreeAuxValue,
        compute: F,
    ) -> Result<CoreIrValue, SourceError>
    where
        F: FnOnce(&WrappedFun) -> Result<CoreIrValue, SourceError>,
    {
        let key = WrappedCacheKey {
            transforms: fun.transforms.clone(),
            params: fun.params.clone(),
            in_type_ids: fun
                .in_type
                .as_ref()
                .map(|tys| tys.iter().map(AbstractValueRef::allocation_id).collect()),
            args,
            trace_context,
        };
        if let Some((cached_ans, cached_stores)) = {
            let guard = self.caches.read().expect("WrappedFunCache lock poisoned");
            guard
                .get(&fun.f_id)
                .and_then(|inner| inner.get(&key))
                .map(|(ans, stores)| (Arc::clone(ans), stores.clone()))
        } {
            fun.populate_stores(&cached_stores)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
            return Ok(cached_ans);
        }

        let ans = compute(fun)?;
        let old = {
            let mut guard = self.caches.write().expect("WrappedFunCache lock poisoned");
            guard
                .entry(fun.f_id)
                .or_default()
                .insert(key, (Arc::clone(&ans), fun.stores.clone()))
        };
        drop(old);
        Ok(ans)
    }

    pub fn evict_function(&self, f_id: usize) {
        let old = {
            let mut guard = self.caches.write().expect("WrappedFunCache lock poisoned");
            guard.remove(&f_id)
        };
        drop(old);
    }

    pub fn cache_clear(&self) {
        let old = {
            let mut guard = self.caches.write().expect("WrappedFunCache lock poisoned");
            std::mem::take(&mut *guard)
        };
        drop(old);
    }
}
