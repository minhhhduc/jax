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
use crate::_src::deprecations::python_repr;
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

/// Errors from VLQ, mapping, or source-map JSON operations.
#[derive(Debug)]
pub enum SourceMapError {
    /// A VLQ stream ended before a required quantum or field.
    TruncatedVlq,
    /// A byte is not in the source-map Base64 alphabet.
    InvalidVlqByte(u8),
    /// A mapping string contains non-ASCII data.
    NonAsciiMappings,
    /// A segment has an unsupported field count.
    InvalidSegmentLength(usize),
    /// A segment builder was used before `new_group`.
    MissingGroup,
    /// JSON parsing or serialization failed.
    Json(serde_json::Error),
    /// A required JSON field was missing or had an incompatible shape.
    InvalidJsonField(&'static str),
    /// A JSON version was not an exact arbitrary-precision integer.
    InvalidVersion,
    /// A source-facing protocol error from a builder operation.
    Source(SourceError),
}

impl PartialEq for SourceMapError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::TruncatedVlq, Self::TruncatedVlq)
            | (Self::NonAsciiMappings, Self::NonAsciiMappings)
            | (Self::MissingGroup, Self::MissingGroup)
            | (Self::InvalidVersion, Self::InvalidVersion) => true,
            (Self::InvalidVlqByte(left), Self::InvalidVlqByte(right)) => left == right,
            (Self::InvalidSegmentLength(left), Self::InvalidSegmentLength(right)) => left == right,
            (Self::InvalidJsonField(left), Self::InvalidJsonField(right)) => left == right,
            (Self::Json(left), Self::Json(right)) => left.to_string() == right.to_string(),
            (Self::Source(left), Self::Source(right)) => {
                left.class == right.class && left.message == right.message
            }
            _ => false,
        }
    }
}

impl Eq for SourceMapError {}

impl fmt::Display for SourceMapError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedVlq => formatter.write_str("truncated VLQ"),
            Self::InvalidVlqByte(byte) => write!(formatter, "invalid VLQ byte {byte}"),
            Self::NonAsciiMappings => formatter.write_str("mapping string is not ASCII"),
            Self::InvalidSegmentLength(length) => {
                write!(formatter, "invalid source-map segment length {length}")
            }
            Self::MissingGroup => {
                formatter.write_str("No current group. Forgot to call new_group()?")
            }
            Self::Json(error) => error.fmt(formatter),
            Self::InvalidJsonField(field) => write!(formatter, "invalid JSON field {field}"),
            Self::InvalidVersion => formatter.write_str("source-map version is not an integer"),
            Self::Source(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for SourceMapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SourceError> for SourceMapError {
    fn from(error: SourceError) -> Self {
        Self::Source(error)
    }
}

impl SourceMapError {
    /// Returns the source-facing error when this adapter carries one.
    pub fn source_error(&self) -> Option<&SourceError> {
        match self {
            Self::Source(error) => Some(error),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for SourceMapError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl SourceMap {
    /// Deserialize a source map from JSON.
    pub fn from_json(json_data: &str) -> Result<Self, SourceMapError> {
        let data = JsonParser::new(json_data).parse()?;
        let object = match data {
            JsonValue::Object(object) => object,
            JsonValue::Array(_) => {
                return Err(source_map_type_error(
                    "list indices must be integers or slices, not str",
                ));
            }
            JsonValue::Null => {
                return Err(source_map_type_error(
                    "'NoneType' object is not subscriptable",
                ));
            }
            JsonValue::Bool(_) => {
                return Err(source_map_type_error("'bool' object is not subscriptable"));
            }
            JsonValue::Integer(_) => {
                return Err(source_map_type_error("'int' object is not subscriptable"));
            }
            JsonValue::Float(_) => {
                return Err(source_map_type_error("'float' object is not subscriptable"));
            }
            JsonValue::String(_) => {
                return Err(source_map_type_error(
                    "string indices must be integers, not 'str'",
                ));
            }
        };

        let version = required_json_field(&object, "version")?;
        let sources = required_json_field(&object, "sources")?;
        let sources_content = required_json_field(&object, "sourcesContent")?;
        let names = required_json_field(&object, "names")?;
        let mappings = required_json_field(&object, "mappings")?;
        let mappings_text = match mappings {
            JsonValue::String(value) => ascii_mapping_string(&value)?,
            _ => {
                return Err(source_map_type_error("encoding without a string argument"));
            }
        };

        Ok(Self {
            version: SourceMapValue::Json(version),
            sources: SourceMapValue::Json(sources),
            sources_content: SourceMapValue::Json(sources_content),
            names: SourceMapValue::Json(names),
            mappings: SourceMapValue::Mappings(deserialize_mappings(&mappings_text)?),
        })
    }

    /// Serialize a source map to JSON.
    pub fn to_json(&self) -> Result<String, SourceMapError> {
        let fields = [
            ("version", source_map_value_json(&self.version)?),
            ("sources", source_map_value_json(&self.sources)?),
            (
                "sourcesContent",
                source_map_value_json(&self.sources_content)?,
            ),
            ("names", source_map_value_json(&self.names)?),
            ("mappings", source_map_value_json(&self.mappings)?),
        ];
        Ok(format!(
            "{{{}}}",
            fields
                .into_iter()
                .map(|(key, value)| {
                    format!(
                        "{}: {}",
                        encode_json_string(&JsonString::from_str(key)),
                        value
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

fn required_json_field(
    object: &JsonObject,
    field: &'static str,
) -> Result<JsonValue, SourceMapError> {
    object.get(field).ok_or_else(|| {
        SourceMapError::Source(SourceError::new(
            SourceErrorClass::KeyError,
            format!("'{field}'"),
        ))
    })
}

fn source_map_type_error(message: &'static str) -> SourceMapError {
    SourceMapError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn ascii_mapping_string(value: &JsonString) -> Result<String, SourceMapError> {
    if value.units().iter().any(|unit| *unit > 0x7f) {
        return Err(SourceMapError::NonAsciiMappings);
    }
    Ok(value
        .units()
        .iter()
        .map(|unit| char::from_u32(u32::from(*unit)).expect("ASCII unit"))
        .collect())
}

fn source_map_value_json(value: &SourceMapValue) -> Result<String, SourceMapError> {
    Ok(match value {
        SourceMapValue::Null => "null".to_owned(),
        SourceMapValue::Bool(value) => value.to_string(),
        SourceMapValue::Integer(value) => value.to_string(),
        SourceMapValue::Float(value) => format_python_float(*value),
        SourceMapValue::String(value) => encode_json_string(value),
        SourceMapValue::Strings(value) => {
            let values = value
                .snapshot()
                .iter()
                .map(|item| encode_json_string(&JsonString::from_str(item)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{values}]")
        }
        SourceMapValue::NullableStrings(value) => {
            let values = value
                .snapshot()
                .iter()
                .map(|item| {
                    item.as_ref().map_or_else(
                        || "null".to_owned(),
                        |item| encode_json_string(&JsonString::from_str(item)),
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{values}]")
        }
        SourceMapValue::Mappings(value) => {
            encode_json_string(&JsonString::from_str(&serialize_mappings(value)))
        }
        SourceMapValue::Json(value) => value.json_text(),
    })
}

fn encode_json_string(value: &JsonString) -> String {
    let mut output = String::from("\"");
    for unit in value.units() {
        match *unit {
            0x22 => output.push_str("\\\""),
            0x5c => output.push_str("\\\\"),
            0x08 => output.push_str("\\b"),
            0x0c => output.push_str("\\f"),
            0x0a => output.push_str("\\n"),
            0x0d => output.push_str("\\r"),
            0x09 => output.push_str("\\t"),
            0..=0x1f => output.push_str(&format!("\\u{unit:04x}")),
            0x20..=0x7e => output.push(char::from_u32(u32::from(*unit)).unwrap()),
            _ => output.push_str(&format!("\\u{unit:04x}")),
        }
    }
    output.push('"');
    output
}

fn python_repr_json_string(value: &JsonString) -> String {
    let mut characters = Vec::new();
    let mut index = 0;
    while index < value.units().len() {
        let unit = value.units()[index];
        if (0xd800..=0xdbff).contains(&unit)
            && value
                .units()
                .get(index + 1)
                .is_some_and(|next| (0xdc00..=0xdfff).contains(next))
        {
            let low = value.units()[index + 1];
            let codepoint =
                0x1_0000 + ((u32::from(unit) - 0xd800) << 10) + (u32::from(low) - 0xdc00);
            characters.push(Ok(char::from_u32(codepoint).expect("valid surrogate pair")));
            index += 2;
        } else if (0xd800..=0xdfff).contains(&unit) {
            characters.push(Err(unit));
            index += 1;
        } else {
            characters.push(Ok(
                char::from_u32(u32::from(unit)).expect("valid UTF-16 unit")
            ));
            index += 1;
        }
    }

    let has_single = characters
        .iter()
        .any(|character| matches!(character, Ok('\'')));
    let has_double = characters
        .iter()
        .any(|character| matches!(character, Ok('"')));
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut output = String::new();
    output.push(quote);
    for character in characters {
        match character {
            Err(unit) => output.push_str(&format!("\\u{unit:04x}")),
            Ok(character) => {
                let rendered = python_repr(&character.to_string());
                let inner = &rendered[1..rendered.len() - 1];
                if character == quote && !inner.starts_with('\\') {
                    output.push('\\');
                }
                output.push_str(inner);
            }
        }
    }
    output.push(quote);
    output
}

fn format_python_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value == f64::INFINITY {
        return "Infinity".to_owned();
    }
    if value == f64::NEG_INFINITY {
        return "-Infinity".to_owned();
    }
    let rendered = format!("{value:?}");
    let Some((mantissa, exponent)) = rendered.split_once('e') else {
        return rendered;
    };
    let exponent = exponent.parse::<i32>().expect("Rust float exponent");
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

struct JsonParser<'a> {
    input: &'a str,
    position: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            position: 0,
            depth: 0,
        }
    }

    fn parse(mut self) -> Result<JsonValue, SourceMapError> {
        self.skip_whitespace();
        let value = self.value()?;
        self.skip_whitespace();
        if self.position != self.input.len() {
            return Err(self.syntax("Extra data"));
        }
        Ok(value)
    }

    fn value(&mut self) -> Result<JsonValue, SourceMapError> {
        self.skip_whitespace();
        match self.peek_byte() {
            Some(b'n') => self.literal(b"null", JsonValue::Null),
            Some(b't') => self.literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b'[') => self.array(),
            Some(b'{') => self.object(),
            Some(b'-')
                if self.input.as_bytes().get(self.position..self.position + 9)
                    == Some(b"-Infinity") =>
            {
                self.literal(b"-Infinity", JsonValue::Float(f64::NEG_INFINITY))
            }
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            Some(b'N') => self.literal(b"NaN", JsonValue::Float(f64::NAN)),
            Some(b'I') => self.literal(b"Infinity", JsonValue::Float(f64::INFINITY)),
            _ => Err(self.syntax("Expecting value")),
        }
    }

    fn literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue, SourceMapError> {
        if self
            .input
            .as_bytes()
            .get(self.position..self.position + expected.len())
            == Some(expected)
        {
            self.position += expected.len();
            Ok(value)
        } else {
            Err(self.syntax("Expecting value"))
        }
    }

    fn array(&mut self) -> Result<JsonValue, SourceMapError> {
        self.enter()?;
        self.position += 1;
        self.skip_whitespace();
        let mut values = Vec::new();
        if self.take_byte(b']') {
            self.leave();
            return Ok(JsonValue::array(values));
        }
        loop {
            values.push(self.value()?);
            self.skip_whitespace();
            if self.take_byte(b']') {
                self.leave();
                return Ok(JsonValue::array(values));
            }
            if !self.take_byte(b',') {
                return Err(self.syntax("Expecting ',' delimiter"));
            }
            self.skip_whitespace();
        }
    }

    fn object(&mut self) -> Result<JsonValue, SourceMapError> {
        self.enter()?;
        self.position += 1;
        self.skip_whitespace();
        let mut values: Vec<(JsonString, JsonValue)> = Vec::new();
        if self.take_byte(b'}') {
            self.leave();
            return Ok(JsonValue::Object(JsonObject::new(values)));
        }
        loop {
            if self.peek_byte() != Some(b'"') {
                return Err(self.syntax("Expecting property name enclosed in double quotes"));
            }
            let key = self.string()?;
            self.skip_whitespace();
            if !self.take_byte(b':') {
                return Err(self.syntax("Expecting ':' delimiter"));
            }
            let value = self.value()?;
            if let Some((_, old)) = values.iter_mut().find(|(candidate, _)| candidate == &key) {
                *old = value;
            } else {
                values.push((key, value));
            }
            self.skip_whitespace();
            if self.take_byte(b'}') {
                self.leave();
                return Ok(JsonValue::Object(JsonObject::new(values)));
            }
            if !self.take_byte(b',') {
                return Err(self.syntax("Expecting ',' delimiter"));
            }
            self.skip_whitespace();
        }
    }

    fn string(&mut self) -> Result<JsonString, SourceMapError> {
        if !self.take_byte(b'"') {
            return Err(self.syntax("Expecting property name enclosed in double quotes"));
        }
        let mut units = Vec::new();
        loop {
            let Some(byte) = self.peek_byte() else {
                return Err(self.syntax("Unterminated string starting at"));
            };
            match byte {
                b'"' => {
                    self.position += 1;
                    return Ok(JsonString::from_units(units));
                }
                b'\\' => {
                    self.position += 1;
                    let escaped = self
                        .peek_byte()
                        .ok_or_else(|| self.syntax("Unterminated string starting at"))?;
                    self.position += 1;
                    match escaped {
                        b'"' | b'\\' | b'/' => units.push(u16::from(escaped)),
                        b'b' => units.push(0x08),
                        b'f' => units.push(0x0c),
                        b'n' => units.push(0x0a),
                        b'r' => units.push(0x0d),
                        b't' => units.push(0x09),
                        b'u' => {
                            let high = self.hex_escape()?;
                            if (0xd800..=0xdbff).contains(&high)
                                && self.input.as_bytes().get(self.position..self.position + 2)
                                    == Some(b"\\u")
                            {
                                self.position += 2;
                                let low = self.hex_escape()?;
                                units.push(high);
                                units.push(low);
                            } else {
                                units.push(high);
                            }
                        }
                        _ => return Err(self.syntax("Invalid \\escape")),
                    }
                }
                0..=0x1f => return Err(self.syntax("Invalid control character at")),
                _ => {
                    let character = self.input[self.position..]
                        .chars()
                        .next()
                        .ok_or_else(|| self.syntax("Unterminated string starting at"))?;
                    units.extend(character.encode_utf16(&mut [0; 2]).iter().copied());
                    self.position += character.len_utf8();
                }
            }
        }
    }

    fn hex_escape(&mut self) -> Result<u16, SourceMapError> {
        let end = self.position.saturating_add(4);
        let bytes = self
            .input
            .as_bytes()
            .get(self.position..end)
            .ok_or_else(|| self.syntax("Invalid \\uXXXX escape"))?;
        let text = std::str::from_utf8(bytes).map_err(|_| self.syntax("Invalid \\uXXXX escape"))?;
        let value =
            u16::from_str_radix(text, 16).map_err(|_| self.syntax("Invalid \\uXXXX escape"))?;
        self.position = end;
        Ok(value)
    }

    fn number(&mut self) -> Result<JsonValue, SourceMapError> {
        let start = self.position;
        self.take_byte(b'-');
        match self.peek_byte() {
            Some(b'0') => {
                self.position += 1;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            }
            _ => {
                self.position = start;
                return Err(self.syntax("Expecting value"));
            }
        }
        let mut floating = false;
        if self.take_byte(b'.') {
            if matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                floating = true;
                while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            } else {
                self.position -= 1;
            }
        }
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            let exponent_start = self.position;
            self.position += 1;
            self.take_byte(b'+');
            self.take_byte(b'-');
            if matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                floating = true;
                while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            } else {
                self.position = exponent_start;
            }
        }
        let token = &self.input[start..self.position];
        if floating {
            let value = token.parse::<f64>().unwrap_or_else(|_| {
                if token.starts_with('-') {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            });
            Ok(JsonValue::Float(value))
        } else {
            let digits = token.strip_prefix('-').unwrap_or(token).chars().count();
            if digits > 4300 {
                return Err(SourceMapError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Exceeds the limit (4300 digits) for integer string conversion: \
                         value has {digits} digits; use sys.set_int_max_str_digits() to \
                         increase the limit",
                    ),
                )));
            }
            BigInt::parse_bytes(token.as_bytes(), 10)
                .map(JsonValue::Integer)
                .ok_or_else(|| self.syntax("Invalid number"))
        }
    }

    fn enter(&mut self) -> Result<(), SourceMapError> {
        self.depth += 1;
        if self.depth > 1000 {
            return Err(SourceMapError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                "maximum recursion depth exceeded",
            )));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn syntax(&self, message: &str) -> SourceMapError {
        let prefix = &self.input[..self.position];
        let line = prefix
            .chars()
            .filter(|character| *character == '\n')
            .count()
            + 1;
        let line_start = self.input[..self.position]
            .rfind('\n')
            .map_or(0, |index| index + 1);
        let column = self.input[line_start..self.position].chars().count() + 1;
        let character = prefix.chars().count();
        SourceMapError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{message}: line {line} column {column} (char {character})",),
        ))
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek_byte(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.position += 1;
        }
    }

    fn peek_byte(&self) -> Option<u8> {
        self.input.as_bytes().get(self.position).copied()
    }

    fn take_byte(&mut self, expected: u8) -> bool {
        if self.peek_byte() == Some(expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }
}

const VLQ_MORE_MASK: u8 = 0x20;
const VLQ_VALUE_MASK: u8 = 0x1f;

fn vlq_digit(byte: u8) -> Result<u8, SourceMapError> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(SourceMapError::InvalidVlqByte(byte)),
    }
}

/// Decode a Base64-VLQ into an arbitrary-precision integer.
pub fn decode_vlq(enc: impl IntoIterator<Item = u8>) -> Result<BigInt, SourceMapError> {
    let mut enc_iter = enc.into_iter();
    let first = vlq_digit(enc_iter.next().ok_or(SourceMapError::TruncatedVlq)?)?;
    let negative = first & 1 != 0;
    let mut value = BigInt::from((first & VLQ_VALUE_MASK) >> 1);
    let mut shift = 4_u32;
    let mut digit = first;
    while digit & VLQ_MORE_MASK != 0 {
        digit = vlq_digit(enc_iter.next().ok_or(SourceMapError::TruncatedVlq)?)?;
        let quantum = BigInt::from(digit & VLQ_VALUE_MASK) << shift;
        value |= quantum;
        shift += 5;
    }
    if negative { Ok(-value) } else { Ok(value) }
}

/// Encode an arbitrary-precision integer as Base64-VLQ bytes.
pub fn encode_vlq(value: &BigInt) -> Vec<u8> {
    let mut value = if value.sign() == Sign::Minus {
        ((-value) << 1_u8) | BigInt::from(1_u8)
    } else {
        value << 1_u8
    };
    let mut encoded = Vec::new();
    loop {
        let bytes = value.to_bytes_le().1;
        let mut digit = bytes.first().copied().unwrap_or(0) & VLQ_VALUE_MASK;
        value >>= 5_u8;
        if value.sign() != Sign::NoSign {
            digit |= VLQ_MORE_MASK;
        }
        encoded.push(match digit {
            0..=25 => b'A' + digit,
            26..=51 => b'a' + (digit - 26),
            52..=61 => b'0' + (digit - 52),
            62 => b'+',
            63 => b'/',
            _ => unreachable!(),
        });
        if value.sign() == Sign::NoSign {
            break;
        }
    }
    encoded
}

/// Decode a sequence of VLQs into a source-map segment.
pub fn decode_segment(enc: impl IntoIterator<Item = u8>) -> Result<Segment, SourceMapError> {
    let mut bytes = enc.into_iter();
    let col = decode_vlq(&mut bytes)?;
    let source = match decode_vlq(&mut bytes) {
        Ok(source) => source,
        Err(SourceMapError::TruncatedVlq) => return Ok(vec![col]),
        Err(error) => return Err(error),
    };
    let source_line = decode_vlq(&mut bytes)?;
    let source_col = decode_vlq(&mut bytes)?;
    let mut segment = vec![col, source, source_line, source_col];
    match decode_vlq(&mut bytes) {
        Ok(name) => segment.push(name),
        Err(SourceMapError::TruncatedVlq) => {}
        Err(error) => return Err(error),
    }
    Ok(segment)
}

/// Encode a source-map segment into VLQ bytes.
pub fn encode_segment(segment: &[BigInt]) -> Vec<u8> {
    segment.iter().flat_map(encode_vlq).collect()
}

/// Decode TC39 mapping data into list-kind nested source sequences.
pub fn deserialize_mappings(mappings: &str) -> Result<Mappings, SourceMapError> {
    if !mappings.is_ascii() {
        return Err(SourceMapError::NonAsciiMappings);
    }
    let lines = mappings
        .split(';')
        .map(|line| {
            if line.is_empty() {
                return Ok(Vec::new());
            }
            let mut decoded = Vec::new();
            for segment in line.split(',') {
                match decode_segment(segment.bytes()) {
                    Ok(segment) => decoded.push(segment),
                    Err(SourceMapError::TruncatedVlq) => break,
                    Err(error) => return Err(error),
                }
            }
            Ok(decoded)
        })
        .collect::<Result<Vec<Vec<Segment>>, SourceMapError>>()?;
    Ok(SourceSequence::list(
        lines.into_iter().map(SourceSequence::list).collect(),
    ))
}

/// A source-map value that can be serialized as mapping lines.
pub trait MappingsInput {
    /// Copies current mapping contents without retaining a lock.
    fn snapshot_mappings(&self) -> Vec<Vec<Segment>>;
}

impl MappingsInput for Mappings {
    fn snapshot_mappings(&self) -> Vec<Vec<Segment>> {
        self.snapshot()
            .into_iter()
            .map(|line| line.snapshot())
            .collect()
    }
}

impl MappingsInput for [Vec<Segment>] {
    fn snapshot_mappings(&self) -> Vec<Vec<Segment>> {
        self.to_vec()
    }
}

impl MappingsInput for Vec<Vec<Segment>> {
    fn snapshot_mappings(&self) -> Vec<Vec<Segment>> {
        self.as_slice().to_vec()
    }
}

/// Encode lines of segments as TC39 mapping data.
pub fn serialize_mappings<M: MappingsInput + ?Sized>(mappings: &M) -> String {
    mappings
        .snapshot_mappings()
        .iter()
        .map(|line| {
            line.iter()
                .map(|segment| String::from_utf8(encode_segment(segment)).unwrap())
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// Builder that accepts absolute indices and emits relative mapping segments.
pub struct MappingsGenerator {
    last_col: Option<BigInt>,
    last_source: BigInt,
    last_source_line: BigInt,
    last_source_col: BigInt,
    last_name: BigInt,
    mappings: Mappings,
    current_group: Option<SourceSequence<Segment>>,
}

impl Default for MappingsGenerator {
    fn default() -> Self {
        Self::new()
    }
}

fn builder_source_error(class: SourceErrorClass, message: impl Into<String>) -> SourceMapError {
    SourceError::new(class, message).into()
}

impl MappingsGenerator {
    /// Creates an empty mapping builder.
    pub fn new() -> Self {
        Self {
            last_col: None,
            last_source: BigInt::from(0_u8),
            last_source_line: BigInt::from(0_u8),
            last_source_col: BigInt::from(0_u8),
            last_name: BigInt::from(0_u8),
            mappings: SourceSequence::list(Vec::new()),
            current_group: None,
        }
    }

    /// Starts a new generated-source line.
    pub fn new_group(&mut self) {
        self.last_col = Some(BigInt::from(0_u8));
        let group = SourceSequence::list(Vec::new());
        self.mappings
            .push(group.clone())
            .expect("generator mappings must remain list-backed");
        self.current_group = Some(group);
    }

    /// Adds an absolute raw segment, preserving source indexing and failure order.
    pub fn new_segment(&mut self, segment: &[BigInt]) -> Result<(), SourceMapError> {
        if segment.is_empty() {
            return Err(builder_source_error(SourceErrorClass::AssertionError, ""));
        }
        let group = self.current_group.clone().ok_or_else(|| {
            builder_source_error(
                SourceErrorClass::RuntimeError,
                "No current group. Forgot to call new_group()?",
            )
        })?;
        let last_col = self.last_col.clone().ok_or_else(|| {
            builder_source_error(
                SourceErrorClass::RuntimeError,
                "No current group. Forgot to call new_group()?",
            )
        })?;
        let mut relative = Vec::with_capacity(segment.len());
        relative.push(segment[0].clone() - last_col);
        self.last_col = Some(segment[0].clone());
        if segment.len() == 1 {
            group
                .push(relative)
                .expect("generator groups must remain list-backed");
            return Ok(());
        }

        let source_value = segment.get(1).ok_or_else(|| {
            builder_source_error(SourceErrorClass::IndexError, "tuple index out of range")
        })?;
        let source = source_value.clone() - &self.last_source;
        self.last_source = source_value.clone();
        let source_line_value = segment.get(2).ok_or_else(|| {
            builder_source_error(SourceErrorClass::IndexError, "tuple index out of range")
        })?;
        let source_line = source_line_value.clone() - &self.last_source_line;
        self.last_source_line = source_line_value.clone();
        let source_col_value = segment.get(3).ok_or_else(|| {
            builder_source_error(SourceErrorClass::IndexError, "tuple index out of range")
        })?;
        let source_col = source_col_value.clone() - &self.last_source_col;
        self.last_source_col = source_col_value.clone();
        relative.extend([source, source_line, source_col]);
        if segment.len() == 4 {
            group
                .push(relative)
                .expect("generator groups must remain list-backed");
            return Ok(());
        }
        let name_value = segment.get(4).ok_or_else(|| {
            builder_source_error(SourceErrorClass::IndexError, "tuple index out of range")
        })?;
        let name = name_value.clone() - &self.last_name;
        self.last_name = name_value.clone();
        relative.push(name);
        if segment.len() > 5 {
            return Err(builder_source_error(
                SourceErrorClass::AssertionError,
                "invalid segment",
            ));
        }
        group
            .push(relative)
            .expect("generator groups must remain list-backed");
        Ok(())
    }

    /// Returns the live generated-line mappings handle.
    pub fn mappings(&self) -> Mappings {
        self.mappings.clone()
    }
}

#[macro_export]
macro_rules! encode_vlq {
    ($value:expr $(,)?) => {{ $crate::_src::sourcemap::encode_vlq($value) }};
}

#[macro_export]
macro_rules! decode_vlq {
    ($encoded:expr $(,)?) => {{ $crate::_src::sourcemap::decode_vlq($encoded) }};
}

#[macro_export]
macro_rules! encode_segment {
    ($segment:expr $(,)?) => {{ $crate::_src::sourcemap::encode_segment($segment) }};
}

#[macro_export]
macro_rules! decode_segment {
    ($encoded:expr $(,)?) => {{ $crate::_src::sourcemap::decode_segment($encoded) }};
}

#[macro_export]
macro_rules! serialize_mappings {
    ($mappings:expr $(,)?) => {{ $crate::_src::sourcemap::serialize_mappings($mappings) }};
}

#[macro_export]
macro_rules! deserialize_mappings {
    ($mappings:expr $(,)?) => {{ $crate::_src::sourcemap::deserialize_mappings($mappings) }};
}

#[macro_export]
macro_rules! SourceMap {
    ($version:expr, $sources:expr, $sources_content:expr, $names:expr, $mappings:expr $(,)?) => {{
        let version = $version;
        let sources = $sources;
        let sources_content = $sources_content;
        let names = $names;
        let mappings = $mappings;
        $crate::_src::sourcemap::SourceMap::new(version, sources, sources_content, names, mappings)
    }};
}

#[macro_export]
macro_rules! source_map_from_json {
    ($json_data:expr $(,)?) => {{
        let json_data = $json_data;
        $crate::_src::sourcemap::SourceMap::from_json(json_data)
    }};
}

#[macro_export]
macro_rules! source_map_to_json {
    ($source_map:expr $(,)?) => {{
        let source_map = $source_map;
        $crate::_src::sourcemap::SourceMap::to_json(source_map)
    }};
}

pub use crate::SourceMap;

#[cfg(test)]
mod hash_contract_tests {
    use super::*;

    fn hash_value(value: &SourceMapValue) -> u64 {
        let mut hasher = DefaultHasher::new();
        hash_source_map_value(value, &mut hasher).expect("hashable source value");
        hasher.finish()
    }

    #[test]
    fn equal_numeric_views_have_equal_hashes() {
        let values = [
            SourceMapValue::Bool(true),
            SourceMapValue::Integer(BigInt::from(1_u8)),
            SourceMapValue::Float(1.0),
            SourceMapValue::Json(JsonValue::Bool(true)),
            SourceMapValue::Json(JsonValue::Integer(BigInt::from(1_u8))),
            SourceMapValue::Json(JsonValue::Float(1.0)),
        ];
        for value in &values[1..] {
            assert_eq!(values[0], *value);
            assert_eq!(hash_value(&values[0]), hash_value(value));
        }
        assert_eq!(
            hash_value(&SourceMapValue::Float(0.0)),
            hash_value(&SourceMapValue::Float(-0.0))
        );
        assert_eq!(
            hash_value(&SourceMapValue::Float(f64::NAN)),
            hash_value(&SourceMapValue::Json(JsonValue::Float(f64::NAN)))
        );
    }

    #[test]
    fn equal_string_and_sequence_views_have_equal_hashes() {
        let string = SourceMapValue::String(JsonString::from_utf16_units(vec![0xd800]));
        let json_string =
            SourceMapValue::Json(JsonValue::String(JsonString::from_utf16_units(vec![
                0xd800,
            ])));
        assert_eq!(string, json_string);
        assert_eq!(hash_value(&string), hash_value(&json_string));
        assert_ne!(
            SourceMapValue::String(JsonString::from_str("�")),
            json_string
        );

        let strings =
            SourceMapValue::Strings(SourceSequence::tuple(vec!["a".to_owned(), "b".to_owned()]));
        let nullable = SourceMapValue::NullableStrings(SourceSequence::tuple(vec![
            Some("a".to_owned()),
            Some("b".to_owned()),
        ]));
        let json = SourceMapValue::Json(JsonValue::Array(SourceSequence::tuple(vec![
            JsonValue::String(JsonString::from_str("a")),
            JsonValue::String(JsonString::from_str("b")),
        ])));
        for value in [&nullable, &json] {
            assert_eq!(strings, *value);
            assert_eq!(hash_value(&strings), hash_value(value));
        }
    }

    #[test]
    fn equal_mapping_views_have_equal_hashes() {
        let segment = vec![BigInt::from(1_i8), BigInt::from(-2_i8)];
        let mappings = SourceMapValue::Mappings(SourceSequence::tuple(vec![
            SourceSequence::tuple(vec![segment]),
        ]));
        let json = SourceMapValue::Json(JsonValue::Array(SourceSequence::tuple(vec![
            JsonValue::Array(SourceSequence::tuple(vec![JsonValue::Array(
                SourceSequence::tuple(vec![
                    JsonValue::Integer(BigInt::from(1_i8)),
                    JsonValue::Integer(BigInt::from(-2_i8)),
                ]),
            )])),
        ])));
        assert_eq!(mappings, json);
        assert_eq!(hash_value(&mappings), hash_value(&json));
    }

    #[test]
    fn source_hash_uses_quoted_unhashable_type_names() {
        let object = SourceMapValue::Json(JsonValue::Object(JsonObject::new(Vec::new())));
        let mut hasher = DefaultHasher::new();
        let error = hash_source_map_value(&object, &mut hasher).unwrap_err();
        assert_eq!(error.message(), "unhashable type: 'dict'");
    }
}
