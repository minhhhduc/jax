//! Source-name metadata and the thread-local source-info context from
//! `jax._src.source_info_util`.
//!
//! Traceback capture stays provider-owned: the source asks the native traceback
//! boundary for a traceback in `current()` and walks `xla_client.Traceback`
//! frames in `user_frames`.  Those adapters are not ported, so `current()`
//! returns the recorded context unchanged and `summarize` takes the frames the
//! provider decoded.  Filename filtering is prefix-based here; the source uses
//! a regular expression built from the same registered paths (the same
//! representation difference `traceback_util` already documents).

use std::any::Any;
use std::cell::RefCell;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Add;
use std::sync::{Arc, LazyLock, Mutex};

use num_bigint::{BigInt, Sign};

use super::core::{CoreIrValue, SourceError, SourceErrorClass};
use super::deprecations::python_repr;
use super::util::{IndexProtocol, PyIndex};
pub use jax_macros::dataclass;

/// A source name-stack scope.
///
/// `Scope` and [`Transform`] are distinct source named-tuple subclasses, but
/// Python tuple equality and hashing compare their field values only.  The
/// cross-type implementations below preserve that detail.
#[derive(Clone, Eq)]
pub struct Scope {
    name: String,
}

impl Scope {
    /// Construct a scope with the supplied source name.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }

    /// Read the immutable source name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Apply this scope's source wrapping operation to a rendered stack.
    pub fn wrap(&self, stack: &mut Vec<String>) {
        stack.push(self.name.clone());
    }

    fn source_repr(&self) -> String {
        format!("Scope(name={})", python_repr(&self.name))
    }
}

impl PartialEq for Scope {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl PartialEq<Transform> for Scope {
    fn eq(&self, other: &Transform) -> bool {
        self.name == other.name
    }
}

impl Hash for Scope {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl fmt::Debug for Scope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

/// A source name-stack transform.
#[derive(Clone, Eq)]
pub struct Transform {
    name: String,
}

impl Transform {
    /// Construct a transform with the supplied source name.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }

    /// Read the immutable source name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Apply this transform's source wrapping operation to a rendered stack.
    pub fn wrap(&self, stack: &mut Vec<String>) {
        if let Some(last) = stack.last_mut() {
            *last = format!("{}({last})", self.name);
        } else {
            stack.push(format!("{}()", self.name));
        }
    }

    fn source_repr(&self) -> String {
        format!("Transform(name={})", python_repr(&self.name))
    }
}

impl PartialEq for Transform {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl PartialEq<Scope> for Transform {
    fn eq(&self, other: &Scope) -> bool {
        self.name == other.name
    }
}

impl Hash for Transform {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl fmt::Debug for Transform {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

impl fmt::Display for Transform {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

/// An immutable source frame adapted from the six-field Python `NamedTuple`.
///
/// Source line and column values use [`BigInt`] so the typed Rust boundary does
/// not narrow Python's arbitrary-precision integers.
#[derive(Clone, Eq, Hash, PartialEq)]
pub struct Frame {
    file_name: String,
    function_name: String,
    start_line: BigInt,
    start_column: BigInt,
    end_line: BigInt,
    end_column: BigInt,
}

impl Frame {
    /// Construct one immutable source frame.
    pub fn new<SL, SC, EL, EC>(
        file_name: impl Into<String>,
        function_name: impl Into<String>,
        start_line: SL,
        start_column: SC,
        end_line: EL,
        end_column: EC,
    ) -> Self
    where
        SL: Into<BigInt>,
        SC: Into<BigInt>,
        EL: Into<BigInt>,
        EC: Into<BigInt>,
    {
        Self {
            file_name: file_name.into(),
            function_name: function_name.into(),
            start_line: start_line.into(),
            start_column: start_column.into(),
            end_line: end_line.into(),
            end_column: end_column.into(),
        }
    }

    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    pub fn function_name(&self) -> &str {
        &self.function_name
    }

    pub fn start_line(&self) -> &BigInt {
        &self.start_line
    }

    pub fn start_column(&self) -> &BigInt {
        &self.start_column
    }

    pub fn end_line(&self) -> &BigInt {
        &self.end_line
    }

    pub fn end_column(&self) -> &BigInt {
        &self.end_column
    }

    fn source_repr(&self) -> String {
        format!(
            "Frame(file_name={}, function_name={}, start_line={}, start_column={}, end_line={}, end_column={})",
            python_repr(&self.file_name),
            python_repr(&self.function_name),
            self.start_line,
            self.start_column,
            self.end_line,
            self.end_column,
        )
    }
}

impl fmt::Debug for Frame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

/// Render one frame exactly as the source helper does.
pub fn _summarize_frame(frame: &Frame) -> String {
    if frame.start_column != BigInt::from(0_u8) {
        format!(
            "{}:{}:{} ({})",
            frame.file_name, frame.start_line, frame.start_column, frame.function_name
        )
    } else {
        format!(
            "{}:{} ({})",
            frame.file_name, frame.start_line, frame.function_name
        )
    }
}

/// One immutable entry in a [`NameStack`].
#[derive(Clone)]
pub enum NameStackEntry {
    /// A scope entry.
    Scope(Scope),
    /// A transform entry.
    Transform(Transform),
}

impl NameStackEntry {
    fn name(&self) -> &str {
        match self {
            Self::Scope(scope) => scope.name(),
            Self::Transform(transform) => transform.name(),
        }
    }

    fn source_repr(&self) -> String {
        match self {
            Self::Scope(scope) => scope.source_repr(),
            Self::Transform(transform) => transform.source_repr(),
        }
    }

    fn wrap(&self, stack: &mut Vec<String>) {
        match self {
            Self::Scope(scope) => scope.wrap(stack),
            Self::Transform(transform) => transform.wrap(stack),
        }
    }

    /// Returns the scope variant, if this entry is a scope.
    pub fn as_scope(&self) -> Option<&Scope> {
        match self {
            Self::Scope(scope) => Some(scope),
            Self::Transform(_) => None,
        }
    }

    /// Returns the transform variant, if this entry is a transform.
    pub fn as_transform(&self) -> Option<&Transform> {
        match self {
            Self::Scope(_) => None,
            Self::Transform(transform) => Some(transform),
        }
    }
}

impl PartialEq for NameStackEntry {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
    }
}

impl Eq for NameStackEntry {}

impl Hash for NameStackEntry {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name().hash(state);
    }
}

impl fmt::Debug for NameStackEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

/// An immutable stack of source scopes and transforms.
///
/// The private `Vec` is the Rust representation of the source immutable tuple;
/// all access is read-only and every operation returns a fresh stack.
#[derive(Clone)]
#[dataclass(frozen, slots, init = preserve, eq = preserve, hash = preserve, repr = preserve)]
pub struct NameStack {
    stack: Vec<NameStackEntry>,
}

impl NameStack {
    /// Construct the empty source name stack.
    pub fn new() -> Self {
        Self { stack: Vec::new() }
    }

    /// Construct a stack from immutable entries.
    pub fn from_entries(entries: impl IntoIterator<Item = NameStackEntry>) -> Self {
        Self {
            stack: entries.into_iter().collect(),
        }
    }

    /// Read the source tuple entries without exposing mutable storage.
    pub fn stack(&self) -> &[NameStackEntry] {
        &self.stack
    }

    /// Append a source scope.
    pub fn extend(&self, name: impl Into<String>) -> Self {
        let mut stack = self.stack.clone();
        stack.push(NameStackEntry::Scope(Scope::new(name)));
        Self { stack }
    }

    /// Append a source transform.
    pub fn transform(&self, transform_name: impl Into<String>) -> Self {
        let mut stack = self.stack.clone();
        stack.push(NameStackEntry::Transform(Transform::new(transform_name)));
        Self { stack }
    }

    /// Apply Python tuple slice semantics to the immutable entry tuple.
    ///
    /// `None` is represented by a missing bound.  Bounds use the established
    /// arbitrary-precision [`PyIndex`] protocol; no bound is narrowed before
    /// Python's negative/clamping rules are applied.  Rust does not provide a
    /// source-style integer `__getitem__` overload, so only slice adaptation
    /// is exposed here.
    pub fn slice(
        &self,
        start: Option<&dyn PyIndex>,
        stop: Option<&dyn PyIndex>,
        step: Option<&dyn PyIndex>,
    ) -> Result<Self, SourceError> {
        self.slice_values(
            start.map(PyIndex::to_bigint),
            stop.map(PyIndex::to_bigint),
            step.map(PyIndex::to_bigint),
        )
    }

    /// Apply slice semantics through the fallible source `__index__` protocol.
    ///
    /// Providers are queried in source order: step, then start, then stop.
    /// A provider error is returned unchanged, before any clamping or step
    /// validation occurs.
    pub fn slice_protocol(
        &self,
        start: Option<&dyn IndexProtocol>,
        stop: Option<&dyn IndexProtocol>,
        step: Option<&dyn IndexProtocol>,
    ) -> Result<Self, SourceError> {
        let step = step.map(IndexProtocol::source_index).transpose()?;
        if step
            .as_ref()
            .is_some_and(|value| value == &BigInt::from(0_u8))
        {
            return Err(slice_zero_step_error());
        }
        let start = start.map(IndexProtocol::source_index).transpose()?;
        let stop = stop.map(IndexProtocol::source_index).transpose()?;
        self.slice_values(start, stop, step)
    }

    fn slice_values(
        &self,
        start: Option<BigInt>,
        stop: Option<BigInt>,
        step: Option<BigInt>,
    ) -> Result<Self, SourceError> {
        let length = BigInt::from(self.stack.len());
        let step = step.unwrap_or_else(|| BigInt::from(1));
        if step == BigInt::from(0_u8) {
            return Err(slice_zero_step_error());
        }

        let (start, stop) = if step.sign() == Sign::Minus {
            (
                slice_start(start.as_ref(), &length, true),
                slice_stop(stop.as_ref(), &length, true),
            )
        } else {
            (
                slice_start(start.as_ref(), &length, false),
                slice_stop(stop.as_ref(), &length, false),
            )
        };

        let mut selected = Vec::new();
        let mut index = start;
        if step.sign() == Sign::Minus {
            while index > stop {
                selected.push(usize::try_from(&index).expect("clamped slice index fits usize"));
                index += &step;
            }
        } else {
            while index < stop {
                selected.push(usize::try_from(&index).expect("clamped slice index fits usize"));
                index += &step;
            }
        }

        Ok(Self {
            stack: selected
                .into_iter()
                .map(|index| self.stack[index].clone())
                .collect(),
        })
    }

    /// A convenience slice form accepting owned arbitrary-precision bounds.
    pub fn slice_bigints(
        &self,
        start: Option<BigInt>,
        stop: Option<BigInt>,
        step: Option<BigInt>,
    ) -> Result<Self, SourceError> {
        self.slice(
            start.as_ref().map(|value| value as &dyn PyIndex),
            stop.as_ref().map(|value| value as &dyn PyIndex),
            step.as_ref().map(|value| value as &dyn PyIndex),
        )
    }

    /// Number of entries in this stack.
    pub fn len(&self) -> usize {
        self.stack.len()
    }

    /// Whether this stack is empty.
    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Return the source `NameStack.__add__` result without mutating either input.
    pub fn add(&self, other: &Self) -> Self {
        let mut stack = self.stack.clone();
        stack.extend(other.stack.iter().cloned());
        Self { stack }
    }

    /// Rust spelling of the source `__radd__` delegation.
    pub fn radd(&self, other: &Self) -> Self {
        other.add(self)
    }

    fn source_repr(&self) -> String {
        if self.stack.is_empty() {
            return "NameStack(stack=())".to_owned();
        }
        let entries = self
            .stack
            .iter()
            .map(NameStackEntry::source_repr)
            .collect::<Vec<_>>()
            .join(", ");
        let tuple = if self.stack.len() == 1 {
            format!("({entries},)")
        } else {
            format!("({entries})")
        };
        format!("NameStack(stack={tuple})")
    }
}

impl Default for NameStack {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for NameStack {
    fn eq(&self, other: &Self) -> bool {
        self.stack == other.stack
    }
}

impl Eq for NameStack {}

impl Hash for NameStack {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.stack.hash(state);
    }
}

impl fmt::Debug for NameStack {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

impl fmt::Display for NameStack {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut rendered = Vec::new();
        for entry in self.stack.iter().rev() {
            entry.wrap(&mut rendered);
        }
        rendered.reverse();
        formatter.write_str(&rendered.join("/"))
    }
}

impl Add for NameStack {
    type Output = Self;

    fn add(self, other: Self) -> Self::Output {
        NameStack::add(&self, &other)
    }
}

impl<'b> Add<&'b NameStack> for &NameStack {
    type Output = NameStack;

    fn add(self, other: &'b NameStack) -> Self::Output {
        NameStack::add(self, other)
    }
}

fn slice_zero_step_error() -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, "slice step cannot be zero")
}

fn slice_start(bound: Option<&BigInt>, length: &BigInt, reverse: bool) -> BigInt {
    let default = if reverse {
        length - 1_u8
    } else {
        BigInt::from(0_u8)
    };
    let Some(bound) = bound else { return default };
    let bound = bound.clone();
    if reverse {
        if bound >= *length {
            length - 1_u8
        } else if bound < -length {
            BigInt::from(-1_i8)
        } else if bound.sign() == Sign::Minus {
            bound + length
        } else {
            bound
        }
    } else if bound < -length {
        BigInt::from(0_u8)
    } else if bound.sign() == Sign::Minus {
        bound + length
    } else if bound > *length {
        length.clone()
    } else {
        bound
    }
}

fn slice_stop(bound: Option<&BigInt>, length: &BigInt, reverse: bool) -> BigInt {
    let default = if reverse {
        BigInt::from(-1_i8)
    } else {
        length.clone()
    };
    let Some(bound) = bound else { return default };
    let bound = bound.clone();
    if reverse {
        if bound >= *length {
            length - 1_u8
        } else if bound < -length {
            BigInt::from(-1_i8)
        } else if bound.sign() == Sign::Minus {
            bound + length
        } else {
            bound
        }
    } else if bound < -length {
        BigInt::from(0_u8)
    } else if bound.sign() == Sign::Minus {
        bound + length
    } else if bound > *length {
        length.clone()
    } else {
        bound
    }
}

/// Construct an empty source name stack.
pub fn new_name_stack() -> NameStack {
    new_name_stack_impl(None)
}

/// Construct a source name stack with an optional initial scope name.
pub fn new_name_stack_with_name(name: impl Into<String>) -> NameStack {
    let name = name.into();
    new_name_stack_impl(Some(&name))
}

fn new_name_stack_impl(name: Option<&str>) -> NameStack {
    let Some(name) = name else {
        return NameStack::new();
    };
    if name.is_empty() {
        NameStack::new()
    } else {
        NameStack::new().extend(name.to_owned())
    }
}

/// Source `SourceInfo`: the traceback handle plus the name stack attached to a
/// Jaxpr equation.
///
/// The traceback itself is provider-owned: it comes from the traceback/stack
/// boundary, which this module does not implement yet, so it is held as an
/// opaque [`CoreIrValue`]. `replace` mirrors the source's keyword-only
/// behavior: an unspecified component keeps the current value.
#[derive(Clone)]
pub struct SourceInfo {
    traceback: Option<CoreIrValue>,
    name_stack: NameStack,
}

impl SourceInfo {
    /// Construct a source info from its two source fields.
    pub fn new(traceback: Option<CoreIrValue>, name_stack: NameStack) -> Self {
        Self {
            traceback,
            name_stack,
        }
    }

    /// The provider-owned traceback handle, if one was captured.
    pub fn traceback(&self) -> Option<&CoreIrValue> {
        self.traceback.as_ref()
    }

    /// The name stack relative to the enclosing Jaxpr.
    pub fn name_stack(&self) -> &NameStack {
        &self.name_stack
    }

    /// Source `replace`: unspecified fields keep their current value.
    pub fn replace(&self, traceback: Option<CoreIrValue>, name_stack: Option<NameStack>) -> Self {
        Self {
            traceback: traceback.or_else(|| self.traceback.clone()),
            name_stack: name_stack.unwrap_or_else(|| self.name_stack.clone()),
        }
    }
}

/// Source `new_source_info()`: no traceback, empty name stack.
pub fn new_source_info() -> SourceInfo {
    SourceInfo::new(None, NameStack::new())
}

// ---------------------------------------------------------------------------
// User-context exception
// ---------------------------------------------------------------------------

/// Source `JaxStackTraceBeforeTransformation`.
#[derive(Debug)]
pub struct JaxStackTraceBeforeTransformation {
    message: String,
}

impl JaxStackTraceBeforeTransformation {
    /// Source `_message`, prepended by the traceback boundary.
    pub const DEFAULT_MESSAGE: &'static str = "The preceding stack trace is the \
source of the JAX operation that, once transformed by JAX, triggered the \
following exception.\n\n--------------------";

    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for JaxStackTraceBeforeTransformation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for JaxStackTraceBeforeTransformation {}

/// Source `has_user_context`: whether the cause chain carries a
/// `JaxStackTraceBeforeTransformation`.
pub fn has_user_context(error: &(dyn Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(error) = current {
        if error
            .downcast_ref::<JaxStackTraceBeforeTransformation>()
            .is_some()
        {
            return true;
        }
        current = error.source();
    }
    false
}

/// Source `UserContextManager`.
///
/// The traceback handle is caller/provider-owned.  This manager only swaps
/// the represented source-info context; exception traceback rewriting remains
/// unavailable without the source traceback runtime.
pub struct UserContextManager {
    traceback: Option<CoreIrValue>,
    name_stack: Option<NameStack>,
    prev: Option<SourceInfo>,
}

impl UserContextManager {
    pub fn new(traceback: Option<CoreIrValue>, name_stack: Option<NameStack>) -> Self {
        Self {
            traceback,
            name_stack,
            prev: None,
        }
    }

    /// Source `__enter__`: install the supplied traceback and optional stack.
    pub fn enter(&mut self) {
        let prev = current();
        self.prev = Some(prev.clone());
        set_current(prev.replace(self.traceback.clone(), self.name_stack.clone()));
    }

    /// Source `__exit__`: restore the retained context.
    pub fn exit(&mut self) -> Result<(), SourceError> {
        let prev = self.prev.as_ref().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::AttributeError,
                "'UserContextManager' object has no attribute 'prev'",
            )
        })?;
        set_current(prev.clone());
        Ok(())
    }
}

/// Construct a source user-context manager.
pub fn user_context(
    traceback: Option<CoreIrValue>,
    name_stack: Option<NameStack>,
) -> UserContextManager {
    UserContextManager::new(traceback, name_stack)
}

// ---------------------------------------------------------------------------
// Thread-local source-info context
// ---------------------------------------------------------------------------

thread_local! {
    static SOURCE_INFO_CONTEXT: RefCell<SourceInfo> = RefCell::new(new_source_info());
}

/// Source `current()`.
///
/// The source fills a missing traceback from the native traceback boundary;
/// that adapter is unported, so the recorded context is returned unchanged.
pub fn current() -> SourceInfo {
    SOURCE_INFO_CONTEXT.with(|context| context.borrow().clone())
}

/// Replace the recorded context. Used by the context managers and by tests.
pub fn set_current(source_info: SourceInfo) {
    SOURCE_INFO_CONTEXT.with(|context| *context.borrow_mut() = source_info);
}

/// Source `current_name_stack`.
pub fn current_name_stack() -> NameStack {
    current().name_stack().clone()
}

struct ContextGuard {
    prev: Option<SourceInfo>,
}

impl ContextGuard {
    fn new() -> Self {
        Self {
            prev: Some(current()),
        }
    }
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            set_current(prev);
        }
    }
}

/// Source `ExtendNameStackContextManager`.
pub struct ExtendNameStack {
    name: String,
    prev: Option<SourceInfo>,
}

impl ExtendNameStack {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            prev: None,
        }
    }

    /// Source `__enter__`: push a transform scope and return the new stack.
    pub fn enter(&mut self) -> NameStack {
        let prev = current();
        let name_stack = prev.name_stack().extend(self.name.clone());
        self.prev = Some(prev.clone());
        set_current(prev.replace(None, Some(name_stack.clone())));
        name_stack
    }

    /// Source `__exit__`.
    pub fn exit(&mut self) -> Result<(), SourceError> {
        let prev = self.prev.as_ref().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::AttributeError,
                "'ExtendNameStackContextManager' object has no attribute 'prev'",
            )
        })?;
        set_current(prev.clone());
        Ok(())
    }

    /// Source `__call__`: run `f` under a fresh manager.
    pub fn call<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let _guard = ContextGuard::new();
        let mut manager = Self::new(self.name.clone());
        manager.enter();
        let result = f();
        manager
            .exit()
            .expect("entered ExtendNameStack manager must have previous context");
        result
    }
}

/// Construct an [`ExtendNameStack`] context manager.
///
/// This is the Rust function form of source `extend_name_stack`.
pub fn extend_name_stack(name: impl Into<String>) -> ExtendNameStack {
    ExtendNameStack::new(name)
}

/// Source `SetNameStackContextManager`.
pub struct SetNameStack {
    name_stack: NameStack,
    prev: Option<SourceInfo>,
}

impl SetNameStack {
    pub fn new(name_stack: NameStack) -> Self {
        Self {
            name_stack,
            prev: None,
        }
    }

    /// Source `__enter__`.
    pub fn enter(&mut self) {
        let prev = current();
        self.prev = Some(prev.clone());
        set_current(prev.replace(None, Some(self.name_stack.clone())));
    }

    /// Source `__exit__`.
    pub fn exit(&mut self) -> Result<(), SourceError> {
        let prev = self.prev.as_ref().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::AttributeError,
                "'SetNameStackContextManager' object has no attribute 'prev'",
            )
        })?;
        set_current(prev.clone());
        Ok(())
    }

    /// Source `__call__`.
    pub fn call<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let _guard = ContextGuard::new();
        let mut manager = Self::new(self.name_stack.clone());
        manager.enter();
        let result = f();
        manager
            .exit()
            .expect("entered SetNameStack manager must have previous context");
        result
    }
}

/// Construct a [`SetNameStack`] context manager.
///
/// This is the Rust function form of source `set_name_stack`.
pub fn set_name_stack(name_stack: NameStack) -> SetNameStack {
    SetNameStack::new(name_stack)
}

/// Source `reset_name_stack`: replace the stack with an empty one.
pub fn reset_name_stack() -> SetNameStack {
    SetNameStack::new(NameStack::new())
}

/// Source `TransformNameStackContextManager`.
pub struct TransformNameStack {
    name: String,
    prev: Option<SourceInfo>,
}

impl TransformNameStack {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            prev: None,
        }
    }

    /// Source `__enter__`: add a transform to the stack and return it.
    pub fn enter(&mut self) -> NameStack {
        let prev = current();
        let name_stack = prev.name_stack().transform(self.name.clone());
        self.prev = Some(prev.clone());
        set_current(prev.replace(None, Some(name_stack.clone())));
        name_stack
    }

    /// Source `__exit__`.
    pub fn exit(&mut self) -> Result<(), SourceError> {
        let prev = self.prev.as_ref().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::AttributeError,
                "'TransformNameStackContextManager' object has no attribute 'prev'",
            )
        })?;
        set_current(prev.clone());
        Ok(())
    }

    /// Source `__call__`.
    pub fn call<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let _guard = ContextGuard::new();
        let mut manager = Self::new(self.name.clone());
        manager.enter();
        let result = f();
        manager
            .exit()
            .expect("entered TransformNameStack manager must have previous context");
        result
    }
}

/// Construct a [`TransformNameStack`] context manager.
///
/// This is the Rust function form of source `transform_name_stack`.
pub fn transform_name_stack(name: impl Into<String>) -> TransformNameStack {
    TransformNameStack::new(name)
}

// ---------------------------------------------------------------------------
// User-filename heuristics
// ---------------------------------------------------------------------------

static EXCLUDED_PATHS: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static INCLUDED_PATHS: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// Source `register_exclusion`.
pub fn register_exclusion(path: impl Into<String>) {
    EXCLUDED_PATHS
        .lock()
        .expect("source-info exclusion lock poisoned")
        .push(path.into());
}

/// Source `register_inclusion`.
pub fn register_inclusion(path: impl Into<String>) {
    INCLUDED_PATHS
        .lock()
        .expect("source-info inclusion lock poisoned")
        .push(path.into());
}

/// Snapshot the registered exclusion prefixes.
pub fn excluded_paths() -> Vec<String> {
    EXCLUDED_PATHS
        .lock()
        .expect("source-info exclusion lock poisoned")
        .clone()
}

/// Snapshot the registered inclusion prefixes.
pub fn included_paths() -> Vec<String> {
    INCLUDED_PATHS
        .lock()
        .expect("source-info inclusion lock poisoned")
        .clone()
}

/// Source `is_user_filename`.
pub fn is_user_filename(filename: &str) -> bool {
    // The source inclusion regex always ends with a `_test.py$` alternative.
    let included = filename.ends_with("_test.py")
        || INCLUDED_PATHS
            .lock()
            .expect("source-info inclusion lock poisoned")
            .iter()
            .any(|prefix| filename.starts_with(prefix));
    if included {
        return true;
    }
    !EXCLUDED_PATHS
        .lock()
        .expect("source-info exclusion lock poisoned")
        .iter()
        .any(|prefix| filename.starts_with(prefix))
}

// ---------------------------------------------------------------------------
// Frame summaries
// ---------------------------------------------------------------------------

/// Rust-only frame rendering helper over provider-decoded frames.
pub fn summarize_frames(frames: &[Frame], num_frames: usize) -> String {
    let mut summaries: Vec<String> = frames
        .iter()
        .take(num_frames)
        .map(_summarize_frame)
        .collect();
    summaries.reverse();
    summaries.join("\n")
}

/// Source `summarize(source_info, num_frames=1)`.
pub fn summarize(source_info: &SourceInfo, num_frames: usize) -> String {
    summarize_frames(&user_frames(source_info.traceback()), num_frames)
}

// ---------------------------------------------------------------------------
// Traceback decoding
// ---------------------------------------------------------------------------

/// One decoded traceback frame.
///
/// The source reads `xla_client.Traceback` raw frames and decodes
/// `code_addr2location`; that native decoder is part of the unported runtime,
/// so the port's provider supplies the decoded location fields directly.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct TracebackFrame {
    pub file_name: String,
    pub function_name: String,
    pub start_line: BigInt,
    pub start_column: BigInt,
    pub end_line: BigInt,
    pub end_column: BigInt,
}

impl TracebackFrame {
    pub fn new(
        file_name: impl Into<String>,
        function_name: impl Into<String>,
        start_line: impl Into<BigInt>,
        start_column: impl Into<BigInt>,
        end_line: impl Into<BigInt>,
        end_column: impl Into<BigInt>,
    ) -> Self {
        Self {
            file_name: file_name.into(),
            function_name: function_name.into(),
            start_line: start_line.into(),
            start_column: start_column.into(),
            end_line: end_line.into(),
            end_column: end_column.into(),
        }
    }
}

/// A provider-owned traceback: decoded frames in innermost-first order.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Traceback {
    frames: Vec<TracebackFrame>,
}

impl Traceback {
    pub fn new(frames: Vec<TracebackFrame>) -> Self {
        Self { frames }
    }

    pub fn raw_frames(&self) -> &[TracebackFrame] {
        &self.frames
    }
}

/// Source `raw_frame_to_frame` with the location already decoded.
pub fn raw_frame_to_frame(frame: &TracebackFrame) -> Frame {
    Frame::new(
        frame.file_name.clone(),
        frame.function_name.clone(),
        frame.start_line.clone(),
        frame.start_column.clone(),
        frame.end_line.clone(),
        frame.end_column.clone(),
    )
}

fn traceback_from_handle(traceback: Option<&CoreIrValue>) -> Option<Traceback> {
    let traceback = traceback?;
    (&**traceback as &dyn Any)
        .downcast_ref::<Traceback>()
        .cloned()
}

/// Source `user_frames`: innermost-first frames outside the excluded paths.
pub fn user_frames(traceback: Option<&CoreIrValue>) -> Vec<Frame> {
    let Some(traceback) = traceback_from_handle(traceback) else {
        return Vec::new();
    };
    traceback
        .raw_frames()
        .iter()
        .filter(|frame| is_user_filename(&frame.file_name))
        .map(raw_frame_to_frame)
        .collect()
}

/// Source `user_frame`: the innermost user frame.
pub fn user_frame(traceback: Option<&CoreIrValue>) -> Option<Frame> {
    user_frames(traceback).into_iter().next()
}

/// Source `summarize` over a [`SourceInfo`] traceback.
pub fn summarize_source_info(source_info: &SourceInfo, num_frames: usize) -> String {
    summarize(source_info, num_frames)
}

/// Attach a decoded traceback to a source info handle.
pub fn traceback_handle(traceback: Traceback) -> CoreIrValue {
    Arc::new(traceback) as CoreIrValue
}
