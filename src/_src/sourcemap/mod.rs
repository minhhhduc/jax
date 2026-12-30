// Copyright 2024 The JAX Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Source maps following the TC39 mappings representation.

use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};

use crate::_src::core::{SharedList, SourceError, SourceErrorClass};
use crate::_src::deprecations::{python_float_repr, python_repr};
pub use jax_macros::dataclass;
use num_bigint::{BigInt, Sign};

/// A raw source-map segment. Source annotations do not validate its length.
pub type Segment = Vec<BigInt>;

/// A source sequence retaining Python list/tuple kind and list identity.
pub enum SourceSequence<T> {
    /// A mutable list whose element identities survive cloned sequence handles.
    List(SharedList<Arc<T>>),
    /// An immutable tuple-like sequence.
    Tuple(Arc<[T]>),
}

impl<T> Clone for SourceSequence<T> {
    fn clone(&self) -> Self {
        match self {
            Self::List(values) => Self::List(Arc::clone(values)),
            Self::Tuple(values) => Self::Tuple(Arc::clone(values)),
        }
    }
}

/// Mappings are nested source sequences of raw segments.
pub type Mappings = SourceSequence<SourceSequence<Segment>>;

/// A JSON string represented as UTF-16 units so lone surrogate escapes remain
/// observable without placing invalid Unicode in a Rust String.
#[derive(Clone, Eq, Hash, PartialEq)]
pub struct JsonString(Arc<[u16]>);

impl JsonString {
    fn from_str(value: &str) -> Self {
        Self(Arc::from(value.encode_utf16().collect::<Vec<_>>()))
    }

    fn from_units(value: Vec<u16>) -> Self {
        Self(Arc::from(value))
    }

    /// Creates a string from UTF-16 units, retaining lone surrogates.
    pub fn from_utf16_units(value: Vec<u16>) -> Self {
        Self::from_units(value)
    }

    fn units(&self) -> &[u16] {
        &self.0
    }

    /// Returns a lossy Rust string view for ordinary source-facing access.
    pub fn to_string_lossy(&self) -> String {
        String::from_utf16_lossy(self.units())
    }
}

impl fmt::Debug for JsonString {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.to_string_lossy())
    }
}

/// A narrow dynamic JSON value used only by SourceMap::from_json.
#[derive(Clone)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Integer(BigInt),
    Float(f64),
    String(JsonString),
    Array(SourceSequence<JsonValue>),
    Object(JsonObject),
}

type JsonObjectEntries = Vec<(JsonString, Arc<JsonValue>)>;

/// An insertion-ordered JSON object retaining duplicate-key replacement order.
#[derive(Clone)]
pub struct JsonObject(Arc<RwLock<JsonObjectEntries>>);

impl JsonObject {
    fn new(values: Vec<(JsonString, JsonValue)>) -> Self {
        Self(Arc::new(RwLock::new(
            values
                .into_iter()
                .map(|(key, value)| (key, Arc::new(value)))
                .collect(),
        )))
    }

    /// Returns a cloned value for a key after releasing the object lock.
    pub fn get_value(&self, key: &str) -> Option<JsonValue> {
        self.get_value_string(&JsonString::from_str(key))
    }

    /// Returns a cloned value for a UTF-16 key after releasing the object lock.
    pub fn get_value_string(&self, key: &JsonString) -> Option<JsonValue> {
        let handle = {
            let values = self.0.read().expect("source JSON object lock poisoned");
            values
                .iter()
                .find(|(candidate, _)| candidate == key)
                .map(|(_, value)| Arc::clone(value))
        }?;
        Some(handle.as_ref().clone())
    }

    /// Returns the current insertion-ordered object entries with exact UTF-16 keys.
    pub fn snapshot(&self) -> Vec<(JsonString, JsonValue)> {
        self.snapshot_strings()
    }

    fn snapshot_strings(&self) -> Vec<(JsonString, JsonValue)> {
        let handles = {
            let values = self.0.read().expect("source JSON object lock poisoned");
            values
                .iter()
                .map(|(key, value)| (key.clone(), Arc::clone(value)))
                .collect::<Vec<_>>()
        };
        handles
            .into_iter()
            .map(|(key, value)| (key, value.as_ref().clone()))
            .collect()
    }

    fn get(&self, key: &str) -> Option<JsonValue> {
        self.get_value(key)
    }
}

impl JsonValue {
    fn array(values: Vec<JsonValue>) -> Self {
        Self::Array(SourceSequence::list(values))
    }

    fn source_repr(&self) -> String {
        match self {
            Self::Null => "None".to_owned(),
            Self::Bool(value) => value.to_string(),
            Self::Integer(value) => value.to_string(),
            Self::Float(value) => format_python_float(*value),
            Self::String(value) => python_repr(&value.to_string_lossy()),
            Self::Array(values) => format_sequence(values, Self::source_repr),
            Self::Object(values) => {
                let rendered = values
                    .snapshot_strings()
                    .into_iter()
                    .map(|(key, value)| {
                        format!("{}: {}", python_repr_json_string(&key), value.source_repr())
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{{{rendered}}}")
            }
        }
    }

    fn json_text(&self) -> String {
        match self {
            Self::Null => "null".to_owned(),
            Self::Bool(value) => value.to_string(),
            Self::Integer(value) => value.to_string(),
            Self::Float(value) => format_python_float(*value),
            Self::String(value) => encode_json_string(value),
            Self::Array(values) => {
                let rendered = values
                    .snapshot()
                    .iter()
                    .map(Self::json_text)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{rendered}]")
            }
            Self::Object(values) => {
                let rendered = values
                    .snapshot_strings()
                    .into_iter()
                    .map(|(key, value)| {
                        format!("{}: {}", encode_json_string(&key), value.json_text())
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{{{rendered}}}")
            }
        }
    }
}

impl PartialEq for JsonValue {
    fn eq(&self, other: &Self) -> bool {
        if let (Some(left), Some(right)) = (json_numeric(self), json_numeric(other)) {
            return numeric_eq(left, right);
        }
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(left), Self::Bool(right)) => left == right,
            (Self::Integer(left), Self::Integer(right)) => left == right,
            (Self::Float(left), Self::Float(right)) => {
                left == right || (left.is_nan() && right.is_nan())
            }
            (Self::String(left), Self::String(right)) => left == right,
            (Self::Array(left), Self::Array(right)) => left == right,
            (Self::Object(left), Self::Object(right)) => {
                if Arc::ptr_eq(&left.0, &right.0) {
                    return true;
                }
                left.snapshot_strings() == right.snapshot_strings()
            }
            _ => false,
        }
    }
}

impl Eq for JsonValue {}

#[derive(Clone, Copy)]
enum NumericRef<'a> {
    Bool(bool),
    Integer(&'a BigInt),
    Float(f64),
}

fn json_numeric(value: &JsonValue) -> Option<NumericRef<'_>> {
    match value {
        JsonValue::Bool(value) => Some(NumericRef::Bool(*value)),
        JsonValue::Integer(value) => Some(NumericRef::Integer(value)),
        JsonValue::Float(value) => Some(NumericRef::Float(*value)),
        _ => None,
    }
}

fn source_numeric(value: &SourceMapValue) -> Option<NumericRef<'_>> {
    match value {
        SourceMapValue::Bool(value) => Some(NumericRef::Bool(*value)),
        SourceMapValue::Integer(value) => Some(NumericRef::Integer(value)),
        SourceMapValue::Float(value) => Some(NumericRef::Float(*value)),
        SourceMapValue::Json(value) => json_numeric(value),
        _ => None,
    }
}

fn numeric_eq(left: NumericRef<'_>, right: NumericRef<'_>) -> bool {
    match (left, right) {
        (NumericRef::Bool(left), NumericRef::Bool(right)) => left == right,
        (NumericRef::Integer(left), NumericRef::Integer(right)) => left == right,
        (NumericRef::Float(left), NumericRef::Float(right)) => {
            left == right || (left.is_nan() && right.is_nan())
        }
        (NumericRef::Bool(left), NumericRef::Integer(right))
        | (NumericRef::Integer(right), NumericRef::Bool(left)) => {
            right == &BigInt::from(left as u8)
        }
        (NumericRef::Integer(left), NumericRef::Float(right))
        | (NumericRef::Float(right), NumericRef::Integer(left)) => bigint_eq_float(left, right),
        (NumericRef::Bool(left), NumericRef::Float(right))
        | (NumericRef::Float(right), NumericRef::Bool(left)) => {
            bigint_eq_float(&BigInt::from(left as u8), right)
        }
    }
}

/// Compare a Python arbitrary-precision integer with an exact binary64 value.
fn bigint_eq_float(integer: &BigInt, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let exponent = (bits >> 52) & 0x7ff;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (significand, shift) = if exponent == 0 {
        (fraction, -1074_i32)
    } else {
        (fraction | (1_u64 << 52), exponent as i32 - 1023 - 52)
    };
    if significand == 0 {
        return integer == &BigInt::from(0_u8);
    }
    if (integer.sign() == Sign::Minus) != negative || integer == &BigInt::from(0_u8) {
        return false;
    }
    let magnitude = if integer.sign() == Sign::Minus {
        -integer
    } else {
        integer.clone()
    };
    let significand = BigInt::from(significand);
    if shift >= 0 {
        magnitude == (significand << shift as usize)
    } else {
        let divisor = BigInt::from(1_u8) << (-shift) as usize;
        magnitude * divisor == significand
    }
}

impl fmt::Debug for JsonValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

/// Uniform source-shaped field view. Typed constructor fields retain their
/// specialized live handles; JSON-created fields retain dynamic values.
#[derive(Clone, Debug)]
pub enum SourceMapValue {
    Null,
    Bool(bool),
    Integer(BigInt),
    Float(f64),
    String(JsonString),
    Strings(SourceSequence<String>),
    NullableStrings(SourceSequence<Option<String>>),
    Mappings(Mappings),
    Json(JsonValue),
}

impl PartialEq for SourceMapValue {
    fn eq(&self, other: &Self) -> bool {
        if let (Some(left), Some(right)) = (source_numeric(self), source_numeric(other)) {
            return numeric_eq(left, right);
        }
        match (self, other) {
            (Self::Null, Self::Null)
            | (Self::Bool(_), Self::Bool(_))
            | (Self::Integer(_), Self::Integer(_))
            | (Self::Float(_), Self::Float(_))
            | (Self::String(_), Self::String(_))
            | (Self::Strings(_), Self::Strings(_))
            | (Self::NullableStrings(_), Self::NullableStrings(_))
            | (Self::Mappings(_), Self::Mappings(_))
            | (Self::Json(_), Self::Json(_)) => match (self, other) {
                (Self::Null, Self::Null) => true,
                (Self::Bool(left), Self::Bool(right)) => left == right,
                (Self::Integer(left), Self::Integer(right)) => left == right,
                (Self::Float(left), Self::Float(right)) => left == right,
                (Self::String(left), Self::String(right)) => left == right,
                (Self::Strings(left), Self::Strings(right)) => left == right,
                (Self::NullableStrings(left), Self::NullableStrings(right)) => left == right,
                (Self::Mappings(left), Self::Mappings(right)) => left == right,
                (Self::Json(left), Self::Json(right)) => left == right,
                _ => unreachable!(),
            },
            (Self::Integer(left), Self::Json(JsonValue::Integer(right)))
            | (Self::Json(JsonValue::Integer(right)), Self::Integer(left)) => left == right,
            (Self::Integer(left), Self::Json(JsonValue::Bool(right)))
            | (Self::Json(JsonValue::Bool(right)), Self::Integer(left)) => {
                BigInt::from(*right as u8) == *left
            }
            (Self::String(left), Self::Json(JsonValue::String(right)))
            | (Self::Json(JsonValue::String(right)), Self::String(left)) => left == right,
            (Self::Strings(left), Self::NullableStrings(right))
            | (Self::NullableStrings(right), Self::Strings(left)) => {
                string_nullable_sequence_equal(left, right)
            }
            (Self::Strings(left), Self::Json(JsonValue::Array(right)))
            | (Self::Json(JsonValue::Array(right)), Self::Strings(left)) => {
                string_sequence_json_equal(left, right)
            }
            (Self::NullableStrings(left), Self::Json(JsonValue::Array(right)))
            | (Self::Json(JsonValue::Array(right)), Self::NullableStrings(left)) => {
                nullable_string_sequence_json_equal(left, right)
            }
            (Self::Mappings(left), Self::Json(JsonValue::Array(right)))
            | (Self::Json(JsonValue::Array(right)), Self::Mappings(left)) => {
                mappings_json_equal(left, right)
            }
            _ => false,
        }
    }
}

impl Eq for SourceMapValue {}

fn string_sequence_json_equal(
    left: &SourceSequence<String>,
    right: &SourceSequence<JsonValue>,
) -> bool {
    if left.is_list() != right.is_list() {
        return false;
    }
    let left = left.snapshot();
    let right = right.snapshot();
    left.len() == right.len()
        && left
            .into_iter()
            .zip(right)
            .all(|(left, right)| match right {
                JsonValue::String(right) => JsonString::from_str(&left) == right,
                _ => false,
            })
}

fn nullable_string_sequence_json_equal(
    left: &SourceSequence<Option<String>>,
    right: &SourceSequence<JsonValue>,
) -> bool {
    if left.is_list() != right.is_list() {
        return false;
    }
    let left = left.snapshot();
    let right = right.snapshot();
    left.len() == right.len()
        && left
            .into_iter()
            .zip(right)
            .all(|(left, right)| match (left, right) {
                (None, JsonValue::Null) => true,
                (Some(left), JsonValue::String(right)) => JsonString::from_str(&left) == right,
                _ => false,
            })
}

fn string_nullable_sequence_equal(
    left: &SourceSequence<String>,
    right: &SourceSequence<Option<String>>,
) -> bool {
    if left.is_list() != right.is_list() {
        return false;
    }
    let left = left.snapshot();
    let right = right.snapshot();
    left.len() == right.len()
        && left
            .into_iter()
            .zip(right)
            .all(|(left, right)| right.is_some_and(|right| left == right))
}

fn mappings_json_equal(left: &Mappings, right: &SourceSequence<JsonValue>) -> bool {
    if left.is_list() != right.is_list() {
        return false;
    }
    let left = left.snapshot();
    let right = right.snapshot();
    left.len() == right.len()
        && left
            .into_iter()
            .zip(right)
            .all(|(left, right)| mapping_line_json_equal(&left, &right))
}

fn mapping_line_json_equal(left: &SourceSequence<Segment>, right: &JsonValue) -> bool {
    let JsonValue::Array(right) = right else {
        return false;
    };
    if left.is_list() != right.is_list() {
        return false;
    }
    let left = left.snapshot();
    let right = right.snapshot();
    left.len() == right.len()
        && left
            .into_iter()
            .zip(right)
            .all(|(left, right)| match right {
                JsonValue::Array(right) => {
                    left.len() == right.len()
                        && left.iter().zip(right.snapshot()).all(|(left, right)| {
                            json_numeric(&right)
                                .is_some_and(|right| numeric_eq(NumericRef::Integer(left), right))
                        })
                }
                _ => false,
            })
}

/// Failure from mutating an immutable source tuple.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceSequenceError {
    /// Tuple-backed sequences cannot be mutated.
    ImmutableTuple,
}

impl fmt::Display for SourceSequenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImmutableTuple => formatter.write_str("cannot mutate a tuple-backed sequence"),
        }
    }
}

impl std::error::Error for SourceSequenceError {}

impl<T> SourceSequence<T> {
    /// Creates a mutable list-backed sequence.
    pub fn list(values: Vec<T>) -> Self {
        Self::List(Arc::new(RwLock::new(
            values.into_iter().map(Arc::new).collect(),
        )))
    }

    /// Retains an existing identity-bearing list handle.
    pub fn list_handle(values: SharedList<Arc<T>>) -> Self {
        Self::List(values)
    }

    /// Creates an immutable tuple-backed sequence.
    pub fn tuple(values: Vec<T>) -> Self {
        Self::Tuple(Arc::from(values))
    }

    /// Returns whether this sequence has list kind.
    pub fn is_list(&self) -> bool {
        matches!(self, Self::List(_))
    }

    /// Returns whether this sequence has tuple kind.
    pub fn is_tuple(&self) -> bool {
        matches!(self, Self::Tuple(_))
    }

    /// Returns the current length using a short read guard.
    pub fn len(&self) -> usize {
        match self {
            Self::List(values) => values.read().expect("source list lock poisoned").len(),
            Self::Tuple(values) => values.len(),
        }
    }

    /// Returns whether the current sequence is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends to a list-backed sequence without exposing a callback under its guard.
    pub fn push(&self, value: T) -> Result<(), SourceSequenceError> {
        match self {
            Self::List(values) => {
                values
                    .write()
                    .expect("source list lock poisoned")
                    .push(Arc::new(value));
                Ok(())
            }
            Self::Tuple(_) => Err(SourceSequenceError::ImmutableTuple),
        }
    }

    /// Copies list element handles while guarded, then clones values after unlock.
    pub fn snapshot(&self) -> Vec<T>
    where
        T: Clone,
    {
        match self {
            Self::List(values) => {
                let handles = {
                    let guard = values.read().expect("source list lock poisoned");
                    guard.iter().cloned().collect::<Vec<_>>()
                };
                handles.iter().map(|value| value.as_ref().clone()).collect()
            }
            Self::Tuple(values) => values.iter().cloned().collect(),
        }
    }
}

impl<T> PartialEq for SourceSequence<T>
where
    T: Clone + PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::List(_), Self::List(_)) | (Self::Tuple(_), Self::Tuple(_)) => {
                self.snapshot() == other.snapshot()
            }
            _ => false,
        }
    }
}

impl<T> Eq for SourceSequence<T> where T: Clone + Eq {}

impl<T> fmt::Debug for SourceSequence<T>
where
    T: Clone + fmt::Debug,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::List(_) => formatter.debug_list().entries(self.snapshot()).finish(),
            Self::Tuple(_) => formatter
                .debug_tuple("tuple")
                .field(&self.snapshot())
                .finish(),
        }
    }
}

/// A source map's JSON fields and decoded mappings.
#[derive(Clone)]
#[dataclass(frozen, slots, init = preserve, eq = preserve, hash = preserve, repr = preserve)]
pub struct SourceMap {
    version: SourceMapValue,
    sources: SourceMapValue,
    sources_content: SourceMapValue,
    names: SourceMapValue,
    mappings: SourceMapValue,
}

impl SourceMap {
    /// Creates a source map while retaining all supplied sequence handles.
    pub fn new(
        version: BigInt,
        sources: SourceSequence<String>,
        sources_content: SourceSequence<Option<String>>,
        names: SourceSequence<String>,
        mappings: Mappings,
    ) -> Self {
        Self {
            version: SourceMapValue::Integer(version),
            sources: SourceMapValue::Strings(sources),
            sources_content: SourceMapValue::NullableStrings(sources_content),
            names: SourceMapValue::Strings(names),
            mappings: SourceMapValue::Mappings(mappings),
        }
    }

    /// Returns the source-shaped version field.
    pub fn version(&self) -> SourceMapValue {
        self.version.clone()
    }

    /// Returns the source-shaped sources field.
    pub fn sources(&self) -> SourceMapValue {
        self.sources.clone()
    }

    /// Returns the source-shaped nullable source-content field.
    pub fn sources_content(&self) -> SourceMapValue {
        self.sources_content.clone()
    }

    /// Returns the source-shaped names field.
    pub fn names(&self) -> SourceMapValue {
        self.names.clone()
    }

    /// Returns the source-shaped nested mappings field.
    pub fn mappings(&self) -> SourceMapValue {
        self.mappings.clone()
    }

    /// Formats the source-shaped frozen dataclass representation.
    pub fn source_repr(&self) -> String {
        format!(
            "SourceMap(version={}, sources={}, sources_content={}, names={}, mappings={})",
            source_map_value_repr(&self.version),
            source_map_value_repr(&self.sources),
            source_map_value_repr(&self.sources_content),
            source_map_value_repr(&self.names),
            source_map_value_repr(&self.mappings),
        )
    }

    /// Computes a source-specific hash, rejecting every list-backed value.
    pub fn source_hash(&self) -> Result<u64, SourceError> {
        let mut hasher = DefaultHasher::new();
        hash_source_map_value(&self.version, &mut hasher)?;
        hash_source_map_value(&self.sources, &mut hasher)?;
        hash_source_map_value(&self.sources_content, &mut hasher)?;
        hash_source_map_value(&self.names, &mut hasher)?;
        hash_source_map_value(&self.mappings, &mut hasher)?;
        Ok(hasher.finish())
    }
}

impl PartialEq for SourceMap {
    fn eq(&self, other: &Self) -> bool {
        self.version == other.version
            && self.sources == other.sources
            && self.sources_content == other.sources_content
            && self.names == other.names
            && self.mappings == other.mappings
    }
}

impl Eq for SourceMap {}

impl fmt::Debug for SourceMap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.source_repr())
    }
}

fn source_map_value_repr(value: &SourceMapValue) -> String {
    match value {
        SourceMapValue::Null => "None".to_owned(),
        SourceMapValue::Bool(value) => value.to_string(),
        SourceMapValue::Integer(value) => value.to_string(),
        SourceMapValue::Float(value) => format_python_float(*value),
        SourceMapValue::String(value) => python_repr(&value.to_string_lossy()),
        SourceMapValue::Strings(value) => format_sequence(value, |item| python_repr(item)),
        SourceMapValue::NullableStrings(value) => format_sequence(value, format_optional_string),
        SourceMapValue::Mappings(value) => {
            format_sequence(value, |line| format_sequence(line, format_segment))
        }
        SourceMapValue::Json(value) => value.source_repr(),
    }
}

fn format_sequence<T, F>(sequence: &SourceSequence<T>, mut format_item: F) -> String
where
    T: Clone,
    F: FnMut(&T) -> String,
{
    let values = sequence.snapshot();
    let rendered = values
        .iter()
        .map(&mut format_item)
        .collect::<Vec<_>>()
        .join(", ");
    if sequence.is_list() {
        format!("[{rendered}]")
    } else {
        match values.len() {
            0 => "()".to_owned(),
            1 => format!("({},)", rendered),
            _ => format!("({rendered})"),
        }
    }
}

fn format_optional_string(value: &Option<String>) -> String {
    value
        .as_ref()
        .map_or_else(|| "None".to_owned(), |value| python_repr(value))
}

fn format_segment(segment: &Segment) -> String {
    let rendered = segment
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if segment.len() == 1 {
        format!("({rendered},)")
    } else {
        format!("({rendered})")
    }
}

fn unhashable_list() -> SourceError {
    SourceError::new(SourceErrorClass::TypeError, "unhashable type: 'list'")
}

fn hash_json_string(value: &JsonString, hasher: &mut DefaultHasher) {
    value.hash(hasher);
}

fn float_exact_integer(value: f64) -> Option<BigInt> {
    if !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let exponent = (bits >> 52) & 0x7ff;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (significand, shift) = if exponent == 0 {
        (fraction, -1074_i32)
    } else {
        (fraction | (1_u64 << 52), exponent as i32 - 1023 - 52)
    };
    if significand == 0 {
        return Some(BigInt::from(0_u8));
    }
    let magnitude = if shift >= 0 {
        BigInt::from(significand) << shift as usize
    } else {
        let divisor = BigInt::from(1_u8) << (-shift) as usize;
        let significand = BigInt::from(significand);
        if &significand % &divisor != BigInt::from(0_u8) {
            return None;
        }
        significand / divisor
    };
    Some(if negative { -magnitude } else { magnitude })
}

fn hash_numeric(value: NumericRef<'_>, hasher: &mut DefaultHasher) {
    match value {
        NumericRef::Bool(value) => BigInt::from(value as u8).hash(hasher),
        NumericRef::Integer(value) => value.hash(hasher),
        NumericRef::Float(value) => {
            if let Some(integer) = float_exact_integer(value) {
                integer.hash(hasher);
            } else if value.is_nan() {
                b"nan".hash(hasher);
            } else {
                b"float".hash(hasher);
                value.to_bits().hash(hasher);
            }
        }
    }
}

fn hash_source_map_value(
    value: &SourceMapValue,
    hasher: &mut DefaultHasher,
) -> Result<(), SourceError> {
    match value {
        SourceMapValue::Null => 0_u8.hash(hasher),
        SourceMapValue::Bool(value) => hash_numeric(NumericRef::Bool(*value), hasher),
        SourceMapValue::Integer(value) => hash_numeric(NumericRef::Integer(value), hasher),
        SourceMapValue::Float(value) => hash_numeric(NumericRef::Float(*value), hasher),
        SourceMapValue::String(value) => hash_json_string(value, hasher),
        SourceMapValue::Strings(value) => hash_string_sequence(value, hasher)?,
        SourceMapValue::NullableStrings(value) => hash_optional_string_sequence(value, hasher)?,
        SourceMapValue::Mappings(value) => hash_mappings(value, hasher)?,
        SourceMapValue::Json(value) => hash_json_value(value, hasher)?,
    }
    Ok(())
}

fn hash_json_value(value: &JsonValue, hasher: &mut DefaultHasher) -> Result<(), SourceError> {
    match value {
        JsonValue::Null => 0_u8.hash(hasher),
        JsonValue::Bool(value) => hash_numeric(NumericRef::Bool(*value), hasher),
        JsonValue::Integer(value) => hash_numeric(NumericRef::Integer(value), hasher),
        JsonValue::Float(value) => hash_numeric(NumericRef::Float(*value), hasher),
        JsonValue::String(value) => hash_json_string(value, hasher),
        JsonValue::Array(values) => {
            if values.is_list() {
                return Err(unhashable_list());
            }
            for item in values.snapshot() {
                hash_json_value(&item, hasher)?;
            }
        }
        JsonValue::Object(_) => {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "unhashable type: 'dict'",
            ));
        }
    }
    Ok(())
}

fn hash_string_sequence(
    sequence: &SourceSequence<String>,
    hasher: &mut DefaultHasher,
) -> Result<(), SourceError> {
    if sequence.is_list() {
        return Err(unhashable_list());
    }
    sequence
        .snapshot()
        .iter()
        .for_each(|value| hash_json_string(&JsonString::from_str(value), hasher));
    Ok(())
}

fn hash_optional_string_sequence(
    sequence: &SourceSequence<Option<String>>,
    hasher: &mut DefaultHasher,
) -> Result<(), SourceError> {
    if sequence.is_list() {
        return Err(unhashable_list());
    }
    sequence.snapshot().iter().for_each(|value| match value {
        None => 0_u8.hash(hasher),
        Some(value) => hash_json_string(&JsonString::from_str(value), hasher),
    });
    Ok(())
}

fn hash_segment_sequence(
    sequence: &SourceSequence<Segment>,
    hasher: &mut DefaultHasher,
) -> Result<(), SourceError> {
    if sequence.is_list() {
        return Err(unhashable_list());
    }
    for segment in sequence.snapshot() {
        for value in segment {
            hash_numeric(NumericRef::Integer(&value), hasher);
        }
    }
    Ok(())
}

fn hash_mappings(mappings: &Mappings, hasher: &mut DefaultHasher) -> Result<(), SourceError> {
    if mappings.is_list() {
        return Err(unhashable_list());
    }
    for line in mappings.snapshot() {
        hash_segment_sequence(&line, hasher)?;
    }
    Ok(())
}


mod json_io;

pub use self::json_io::*;
use self::json_io::{encode_json_string, format_python_float, python_repr_json_string};
