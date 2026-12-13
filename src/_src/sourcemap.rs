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
    version: BigInt,
    sources: SourceSequence<String>,
    sources_content: SourceSequence<Option<String>>,
    names: SourceSequence<String>,
    mappings: Mappings,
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
            version,
            sources,
            sources_content,
            names,
            mappings,
        }
    }

    /// Returns the exact arbitrary-precision version value.
    pub fn version(&self) -> BigInt {
        self.version.clone()
    }

    /// Returns a cloned handle to the sources sequence.
    pub fn sources(&self) -> SourceSequence<String> {
        self.sources.clone()
    }

    /// Returns a cloned handle to the nullable source-content sequence.
    pub fn sources_content(&self) -> SourceSequence<Option<String>> {
        self.sources_content.clone()
    }

    /// Returns a cloned handle to the names sequence.
    pub fn names(&self) -> SourceSequence<String> {
        self.names.clone()
    }

    /// Returns a cloned handle to the nested mappings sequence.
    pub fn mappings(&self) -> Mappings {
        self.mappings.clone()
    }

    /// Formats the source-shaped frozen dataclass representation.
    pub fn source_repr(&self) -> String {
        format!(
            "SourceMap(version={}, sources={}, sources_content={}, names={}, mappings={})",
            self.version,
            format_sequence(&self.sources, |value| python_repr(value)),
            format_sequence(&self.sources_content, format_optional_string),
            format_sequence(&self.names, |value| python_repr(value)),
            format_sequence(&self.mappings, |line| format_sequence(line, format_segment)),
        )
    }

    /// Computes a source-specific hash, rejecting every list-backed value.
    pub fn source_hash(&self) -> Result<u64, SourceError> {
        let mut hasher = DefaultHasher::new();
        self.version.hash(&mut hasher);
        hash_string_sequence(&self.sources, &mut hasher)?;
        hash_optional_string_sequence(&self.sources_content, &mut hasher)?;
        hash_string_sequence(&self.names, &mut hasher)?;
        hash_mappings(&self.mappings, &mut hasher)?;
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
    SourceError::new(SourceErrorClass::TypeError, "unhashable type: list")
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
        .for_each(|value| value.hash(hasher));
    Ok(())
}

fn hash_optional_string_sequence(
    sequence: &SourceSequence<Option<String>>,
    hasher: &mut DefaultHasher,
) -> Result<(), SourceError> {
    if sequence.is_list() {
        return Err(unhashable_list());
    }
    sequence
        .snapshot()
        .iter()
        .for_each(|value| value.hash(hasher));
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
        segment.hash(hasher);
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
        let data: serde_json::Value = serde_json::from_str(json_data)?;
        let object = data
            .as_object()
            .ok_or(SourceMapError::InvalidJsonField("object"))?;
        let version_value = object
            .get("version")
            .ok_or(SourceMapError::InvalidJsonField("version"))?;
        let version_text = version_value
            .as_number()
            .map(ToString::to_string)
            .ok_or(SourceMapError::InvalidVersion)?;
        let version = BigInt::parse_bytes(version_text.as_bytes(), 10)
            .ok_or(SourceMapError::InvalidVersion)?;
        let sources = string_array(object, "sources")?;
        let sources_content = nullable_string_array(object, "sourcesContent")?;
        let names = string_array(object, "names")?;
        let mappings_text = object
            .get("mappings")
            .and_then(serde_json::Value::as_str)
            .ok_or(SourceMapError::InvalidJsonField("mappings"))?;

        Ok(Self::new(
            version,
            sources,
            sources_content,
            names,
            deserialize_mappings(mappings_text)?,
        ))
    }

    /// Serialize a source map to JSON.
    pub fn to_json(&self) -> Result<String, SourceMapError> {
        let version: serde_json::Value = serde_json::from_str(&self.version.to_string())?;
        let mut data = serde_json::Map::new();
        data.insert("version".to_owned(), version);
        data.insert(
            "sources".to_owned(),
            serde_json::to_value(self.sources.snapshot())?,
        );
        data.insert(
            "sourcesContent".to_owned(),
            serde_json::to_value(self.sources_content.snapshot())?,
        );
        data.insert(
            "names".to_owned(),
            serde_json::to_value(self.names.snapshot())?,
        );
        data.insert(
            "mappings".to_owned(),
            serde_json::Value::String(serialize_mappings(&self.mappings)),
        );
        Ok(serde_json::to_string(&serde_json::Value::Object(data))?)
    }
}

fn string_array(
    object: &serde_json::Map<String, serde_json::Value>,
    name: &'static str,
) -> Result<SourceSequence<String>, SourceMapError> {
    object
        .get(name)
        .and_then(serde_json::Value::as_array)
        .ok_or(SourceMapError::InvalidJsonField(name))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or(SourceMapError::InvalidJsonField(name))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(SourceSequence::list)
}

fn nullable_string_array(
    object: &serde_json::Map<String, serde_json::Value>,
    name: &'static str,
) -> Result<SourceSequence<Option<String>>, SourceMapError> {
    object
        .get(name)
        .and_then(serde_json::Value::as_array)
        .ok_or(SourceMapError::InvalidJsonField(name))?
        .iter()
        .map(|value| {
            if value.is_null() {
                Ok(None)
            } else {
                value
                    .as_str()
                    .map(|text| Some(text.to_owned()))
                    .ok_or(SourceMapError::InvalidJsonField(name))
            }
        })
        .collect::<Result<Vec<_>, _>>()
        .map(SourceSequence::list)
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
