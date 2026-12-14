//! Immutable source-name metadata from `jax._src.source_info_util`.
//!
//! This module contains the small, traceback-independent part of the upstream
//! source-info utility.  Tracebacks, filtering, and the thread-local source
//! context are intentionally separate translation work.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Add;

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
