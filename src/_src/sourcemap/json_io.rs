use super::*;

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

pub(super) fn encode_json_string(value: &JsonString) -> String {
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

pub(super) fn python_repr_json_string(value: &JsonString) -> String {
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

pub(super) fn format_python_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value == f64::INFINITY {
        return "Infinity".to_owned();
    }
    if value == f64::NEG_INFINITY {
        return "-Infinity".to_owned();
    }
    python_float_repr(value)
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
