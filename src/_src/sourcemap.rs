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

use std::fmt;

use num_bigint::{BigInt, Sign};

/// A source-map segment with one, four, or five VLQ fields.
pub type Segment = Vec<BigInt>;

/// Mappings are sequences of segments for each generated line.
pub type Mappings = Vec<Vec<Segment>>;

/// A source map's JSON fields and decoded mappings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceMap {
    /// Source-map format version.
    pub version: BigInt,
    /// Original source paths.
    pub sources: Vec<String>,
    /// Embedded source contents; JSON `null` is represented by `None`.
    pub sources_content: Vec<Option<String>>,
    /// Original symbol names.
    pub names: Vec<String>,
    /// Decoded generated-line mappings.
    pub mappings: Mappings,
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
        }
    }
}

impl std::error::Error for SourceMapError {}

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

        Ok(Self {
            version,
            sources,
            sources_content,
            names,
            mappings: deserialize_mappings(mappings_text)?,
        })
    }

    /// Serialize a source map to JSON.
    pub fn to_json(&self) -> Result<String, SourceMapError> {
        let version: serde_json::Value = serde_json::from_str(&self.version.to_string())?;
        let mut data = serde_json::Map::new();
        data.insert("version".to_owned(), version);
        data.insert("sources".to_owned(), serde_json::to_value(&self.sources)?);
        data.insert(
            "sourcesContent".to_owned(),
            serde_json::to_value(&self.sources_content)?,
        );
        data.insert("names".to_owned(), serde_json::to_value(&self.names)?);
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
) -> Result<Vec<String>, SourceMapError> {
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
        .collect()
}

fn nullable_string_array(
    object: &serde_json::Map<String, serde_json::Value>,
    name: &'static str,
) -> Result<Vec<Option<String>>, SourceMapError> {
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
        .collect()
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
    let source = match bytes.next() {
        Some(first) => decode_vlq(std::iter::once(first).chain(&mut bytes))?,
        None => return Ok(vec![col]),
    };
    let source_line = decode_vlq(&mut bytes)?;
    let source_col = decode_vlq(&mut bytes)?;
    let mut segment = vec![col, source, source_line, source_col];
    if let Some(name) = bytes.next() {
        segment.push(decode_vlq(std::iter::once(name).chain(&mut bytes))?);
    }
    Ok(segment)
}

/// Encode a source-map segment into VLQ bytes.
pub fn encode_segment(segment: &[BigInt]) -> Vec<u8> {
    segment.iter().flat_map(encode_vlq).collect()
}

/// Decode TC39 mapping data into lines of segments.
pub fn deserialize_mappings(mappings: &str) -> Result<Mappings, SourceMapError> {
    if !mappings.is_ascii() {
        return Err(SourceMapError::NonAsciiMappings);
    }
    mappings
        .split(';')
        .map(|line| {
            if line.is_empty() {
                return Ok(Vec::new());
            }
            line.split(',')
                .map(|segment| decode_segment(segment.bytes()))
                .collect()
        })
        .collect()
}

/// Encode lines of segments as TC39 mapping data.
pub fn serialize_mappings(mappings: &[Vec<Segment>]) -> String {
    mappings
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
    current_group: Option<usize>,
}

impl Default for MappingsGenerator {
    fn default() -> Self {
        Self::new()
    }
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
            mappings: Vec::new(),
            current_group: None,
        }
    }

    /// Starts a new generated-source line.
    pub fn new_group(&mut self) {
        self.last_col = Some(BigInt::from(0_u8));
        self.mappings.push(Vec::new());
        self.current_group = Some(self.mappings.len() - 1);
    }

    /// Adds an absolute one-, four-, or five-field segment.
    pub fn new_segment(&mut self, segment: &[BigInt]) -> Result<(), SourceMapError> {
        if !matches!(segment.len(), 1 | 4 | 5) {
            return Err(SourceMapError::InvalidSegmentLength(segment.len()));
        }
        let group_index = self.current_group.ok_or(SourceMapError::MissingGroup)?;
        let last_col = self.last_col.as_ref().ok_or(SourceMapError::MissingGroup)?;
        let mut relative = Vec::with_capacity(segment.len());
        relative.push(segment[0].clone() - last_col);
        self.last_col = Some(segment[0].clone());
        if segment.len() == 1 {
            self.mappings[group_index].push(relative);
            return Ok(());
        }

        let source = segment[1].clone() - &self.last_source;
        self.last_source = segment[1].clone();
        let source_line = segment[2].clone() - &self.last_source_line;
        self.last_source_line = segment[2].clone();
        let source_col = segment[3].clone() - &self.last_source_col;
        self.last_source_col = segment[3].clone();
        relative.extend([source, source_line, source_col]);
        if segment.len() == 5 {
            let name = segment[4].clone() - &self.last_name;
            self.last_name = segment[4].clone();
            relative.push(name);
        }
        self.mappings[group_index].push(relative);
        Ok(())
    }

    /// Returns a clone of the generated-line mappings.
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
