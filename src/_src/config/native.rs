//! Native configuration provider backed by the Python-free `jaxlib` ABI.
//!
//! The provider deliberately exposes only values with an explicit Rust source
//! protocol. Unknown `Any` payloads are rejected rather than given fabricated
//! truthiness or display text.

use std::any::Any;
use std::error::Error;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use jaxlib::config::{ConfigApiError, ConfigLibrary, ConfigValue, SnapshotKind};
use num_bigint::{BigInt, BigUint};

use crate::_src::core::CoreIrValue;
use crate::_src::tree_util::{RustTreeNone, RustTreeTuple};

use super::super::deprecations::{python_float_repr, python_repr};
use super::{
    ConfigMetadata, ConfigParseError, ExplicitX64Mode, LegacyPrngKeyState, NativeConfigProvider,
    NativeSlot, NumpyDtypePromotion, SourceEnum, SourceEnumInput, SourceEnumValue,
    SourceErrorClass, SourceNumericDiagnostic, SourceNumericInput, SourceNumericValue,
    SourceOptionalBoolValue, SourceOptionalStringStateValue, SourceStringInput,
    SourceStringStateValue, SourceStringValue, SourceTruthiness,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NativeNone;

fn source_int_repr(value: &BigInt) -> Result<String, ConfigParseError> {
    static INT_STRING_LIMIT: OnceLock<BigUint> = OnceLock::new();
    let limit = INT_STRING_LIMIT.get_or_init(|| BigUint::from(10_u8).pow(4300));
    if value.magnitude() >= limit {
        return Err(ConfigParseError::with_class(
            SourceErrorClass::ValueError,
            "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit",
        ));
    }
    Ok(value.to_string())
}

fn promotion_member_repr(value: NumpyDtypePromotion) -> String {
    let (name, text) = match value {
        NumpyDtypePromotion::Standard => ("STANDARD", "'standard'"),
        NumpyDtypePromotion::Strict => ("STRICT", "'strict'"),
    };
    format!("<NumpyDtypePromotion.{name}: {text}>")
}

fn legacy_member_repr(value: LegacyPrngKeyState) -> String {
    value.repr().to_owned()
}
fn tuple_element_repr(value: &CoreIrValue) -> Result<String, ConfigParseError> {
    let value = &**value as &dyn Any;
    if value.is::<NativeNone>() || value.is::<RustTreeNone>() || value.is::<()>() {
        return Ok("None".to_owned());
    }
    if let Some(value) = value.downcast_ref::<bool>() {
        return Ok(if *value { "True" } else { "False" }.to_owned());
    }
    if let Some(value) = value.downcast_ref::<BigInt>() {
        return source_int_repr(value);
    }
    if let Some(value) = value.downcast_ref::<f64>() {
        return Ok(python_float_repr(*value));
    }
    if let Some(value) = value.downcast_ref::<String>() {
        return Ok(python_repr(value));
    }
    if let Some(value) = value.downcast_ref::<ExplicitX64Mode>() {
        let (name, number) = match value {
            ExplicitX64Mode::Warn => ("WARN", "1"),
            ExplicitX64Mode::Error => ("ERROR", "2"),
            ExplicitX64Mode::Allow => ("ALLOW", "3"),
        };
        return Ok(format!("<ExplicitX64Mode.{name}: {number}>"));
    }
    if let Some(value) = value.downcast_ref::<NumpyDtypePromotion>() {
        let (name, text) = match value {
            NumpyDtypePromotion::Standard => ("STANDARD", "'standard'"),
            NumpyDtypePromotion::Strict => ("STRICT", "'strict'"),
        };
        return Ok(format!("<NumpyDtypePromotion.{name}: {text}>"));
    }
    if let Some(value) = value.downcast_ref::<RustTreeTuple>() {
        return tuple_repr(value);
    }
    Err(ConfigParseError::with_class(
        SourceErrorClass::NotImplementedError,
        "tuple element repr requires a supported Rust source protocol",
    ))
}

fn tuple_repr(tuple: &RustTreeTuple) -> Result<String, ConfigParseError> {
    if tuple.0.is_empty() {
        return Ok("()".to_owned());
    }
    let mut rendered = String::from("(");
    for (index, value) in tuple.0.iter().enumerate() {
        if index != 0 {
            rendered.push_str(", ");
        }
        rendered.push_str(&tuple_element_repr(value)?);
    }
    if tuple.0.len() == 1 {
        rendered.push(',');
    }
    rendered.push(')');
    Ok(rendered)
}

#[derive(Clone, Debug)]
enum ValueKind {
    None,
    Bool(bool),
    Integer(BigInt),
    Float(f64),
    EmptyTuple,
    Tuple(RustTreeTuple),
    String(String),
    Explicit(ExplicitX64Mode),
    Promotion(NumpyDtypePromotion),
    Legacy(LegacyPrngKeyState),
}

/// A native value with an explicit source protocol and stable ABI identity.
#[derive(Clone, Debug)]
pub struct NativeConfigValue {
    value: ConfigValue,
    kind: ValueKind,
}

impl NativeConfigValue {
    pub fn none() -> Self {
        static NONE: OnceLock<NativeConfigValue> = OnceLock::new();
        NONE.get_or_init(|| Self {
            value: ConfigValue::new(NativeNone),
            kind: ValueKind::None,
        })
        .clone()
    }

    pub fn string(value: impl Into<String>) -> Self {
        let value = value.into();
        Self {
            value: ConfigValue::new(value.clone()),
            kind: ValueKind::String(value),
        }
    }

    pub fn empty_tuple() -> Self {
        static EMPTY: OnceLock<NativeConfigValue> = OnceLock::new();
        EMPTY
            .get_or_init(|| Self {
                value: ConfigValue::new(RustTreeTuple::default()),
                kind: ValueKind::EmptyTuple,
            })
            .clone()
    }

    pub fn identity(&self) -> *const jaxlib::config::JaxConfigValue {
        self.value.identity()
    }

    fn infer(value: ConfigValue) -> Result<Self, NativeConfigError> {
        if value.payload::<NativeNone>().is_some() {
            return Ok(Self {
                value,
                kind: ValueKind::None,
            });
        }
        if let Some(&payload) = value.payload::<bool>() {
            return Ok(Self {
                value,
                kind: ValueKind::Bool(payload),
            });
        }
        let integer_payload = value.payload::<BigInt>().cloned();
        if let Some(payload) = integer_payload {
            return Ok(Self {
                value,
                kind: ValueKind::Integer(payload),
            });
        }
        if let Some(&payload) = value.payload::<f64>() {
            return Ok(Self {
                value,
                kind: ValueKind::Float(payload),
            });
        }
        if let Some(payload) = value.payload::<RustTreeTuple>().cloned() {
            if payload.0.is_empty() {
                return Ok(Self {
                    value,
                    kind: ValueKind::EmptyTuple,
                });
            }
            return Ok(Self {
                value,
                kind: ValueKind::Tuple(payload),
            });
        }
        let string_payload = value.payload::<String>().cloned();
        if let Some(payload) = string_payload {
            return Ok(Self {
                value,
                kind: ValueKind::String(payload),
            });
        }
        if let Some(&payload) = value.payload::<ExplicitX64Mode>() {
            return Ok(Self {
                value,
                kind: ValueKind::Explicit(payload),
            });
        }
        if let Some(&payload) = value.payload::<NumpyDtypePromotion>() {
            return Ok(Self {
                value,
                kind: ValueKind::Promotion(payload),
            });
        }
        if let Some(&payload) = value.payload::<LegacyPrngKeyState>() {
            return Ok(Self {
                value,
                kind: ValueKind::Legacy(payload),
            });
        }
        Err(NativeConfigError::UnsupportedValue)
    }

    fn raw(&self) -> &ConfigValue {
        &self.value
    }
}

impl From<String> for NativeConfigValue {
    fn from(value: String) -> Self {
        Self::string(value)
    }
}

impl From<bool> for NativeConfigValue {
    fn from(value: bool) -> Self {
        static TRUE: OnceLock<NativeConfigValue> = OnceLock::new();
        static FALSE: OnceLock<NativeConfigValue> = OnceLock::new();
        let slot = if value { &TRUE } else { &FALSE };
        slot.get_or_init(|| Self {
            value: ConfigValue::new(value),
            kind: ValueKind::Bool(value),
        })
        .clone()
    }
}

impl From<RustTreeTuple> for NativeConfigValue {
    fn from(value: RustTreeTuple) -> Self {
        if value.0.is_empty() {
            return Self::empty_tuple();
        }
        Self {
            value: ConfigValue::new(value.clone()),
            kind: ValueKind::Tuple(value),
        }
    }
}

impl From<BigInt> for NativeConfigValue {
    fn from(value: BigInt) -> Self {
        Self {
            value: ConfigValue::new(value.clone()),
            kind: ValueKind::Integer(value),
        }
    }
}

impl From<f64> for NativeConfigValue {
    fn from(value: f64) -> Self {
        Self {
            value: ConfigValue::new(value),
            kind: ValueKind::Float(value),
        }
    }
}

impl From<ExplicitX64Mode> for NativeConfigValue {
    fn from(value: ExplicitX64Mode) -> Self {
        static WARN: OnceLock<NativeConfigValue> = OnceLock::new();
        static ERROR: OnceLock<NativeConfigValue> = OnceLock::new();
        static ALLOW: OnceLock<NativeConfigValue> = OnceLock::new();
        let slot = match value {
            ExplicitX64Mode::Warn => &WARN,
            ExplicitX64Mode::Error => &ERROR,
            ExplicitX64Mode::Allow => &ALLOW,
        };
        slot.get_or_init(|| Self {
            value: ConfigValue::new(value),
            kind: ValueKind::Explicit(value),
        })
        .clone()
    }
}

impl From<NumpyDtypePromotion> for NativeConfigValue {
    fn from(value: NumpyDtypePromotion) -> Self {
        static STANDARD: OnceLock<NativeConfigValue> = OnceLock::new();
        static STRICT: OnceLock<NativeConfigValue> = OnceLock::new();
        let slot = match value {
            NumpyDtypePromotion::Standard => &STANDARD,
            NumpyDtypePromotion::Strict => &STRICT,
        };
        slot.get_or_init(|| Self {
            value: ConfigValue::new(value),
            kind: ValueKind::Promotion(value),
        })
        .clone()
    }
}

impl From<LegacyPrngKeyState> for NativeConfigValue {
    fn from(value: LegacyPrngKeyState) -> Self {
        static ALLOW: OnceLock<NativeConfigValue> = OnceLock::new();
        static WARN: OnceLock<NativeConfigValue> = OnceLock::new();
        static ERROR: OnceLock<NativeConfigValue> = OnceLock::new();
        let slot = match value {
            LegacyPrngKeyState::Allow => &ALLOW,
            LegacyPrngKeyState::Warn => &WARN,
            LegacyPrngKeyState::Error => &ERROR,
        };
        slot.get_or_init(|| Self {
            value: ConfigValue::new(value),
            kind: ValueKind::Legacy(value),
        })
        .clone()
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeValueCodecError(&'static str);

impl fmt::Display for NativeValueCodecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}
impl Error for NativeValueCodecError {}

impl TryFrom<NativeConfigValue> for bool {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        value
            .value
            .payload::<bool>()
            .copied()
            .ok_or(NativeValueCodecError("native config value is not bool"))
    }
}

impl TryFrom<NativeConfigValue> for BigInt {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        value
            .value
            .payload::<BigInt>()
            .cloned()
            .ok_or(NativeValueCodecError("native config value is not int"))
    }
}

impl TryFrom<NativeConfigValue> for f64 {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        value
            .value
            .payload::<f64>()
            .copied()
            .ok_or(NativeValueCodecError("native config value is not float"))
    }
}

impl TryFrom<NativeConfigValue> for String {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        match value.kind {
            ValueKind::String(value) => Ok(value),
            _ => Err(NativeValueCodecError("native config value is not string")),
        }
    }
}

impl TryFrom<NativeConfigValue> for RustTreeTuple {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        value
            .value
            .payload::<RustTreeTuple>()
            .cloned()
            .ok_or(NativeValueCodecError("native config value is not tuple"))
    }
}

impl TryFrom<NativeConfigValue> for ExplicitX64Mode {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        match value.kind {
            ValueKind::Explicit(value) => Ok(value),
            ValueKind::String(value) => ExplicitX64Mode::from_source_str(&value)
                .map_err(|_| NativeValueCodecError("invalid explicit x64 mode")),
            _ => Err(NativeValueCodecError(
                "native config value is not explicit x64 mode",
            )),
        }
    }
}

impl TryFrom<NativeConfigValue> for NumpyDtypePromotion {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, Self::Error> {
        match value.kind {
            ValueKind::Promotion(value) => Ok(value),
            ValueKind::String(value) => NumpyDtypePromotion::from_source_str(&value)
                .map_err(|_| NativeValueCodecError("invalid NumPy dtype promotion")),
            _ => Err(NativeValueCodecError(
                "native config value is not NumPy dtype promotion",
            )),
        }
    }
}

impl TryFrom<NativeConfigValue> for LegacyPrngKeyState {
    type Error = NativeValueCodecError;

    fn try_from(value: NativeConfigValue) -> Result<Self, NativeValueCodecError> {
        match value.kind {
            ValueKind::Legacy(value) => Ok(value),
            ValueKind::String(value) => LegacyPrngKeyState::from_source_str(&value)
                .map_err(|_| NativeValueCodecError("invalid legacy PRNG key state")),
            _ => Err(NativeValueCodecError(
                "native config value is not legacy PRNG key state",
            )),
        }
    }
}
impl SourceTruthiness for NativeConfigValue {
    fn source_truthy(&self) -> Result<bool, ConfigParseError> {
        match &self.kind {
            ValueKind::None => Ok(false),
            ValueKind::Bool(value) => Ok(*value),
            ValueKind::Integer(value) => Ok(value != &BigInt::from(0_u8)),
            ValueKind::Float(value) => Ok(*value != 0.0),
            ValueKind::EmptyTuple => Ok(false),
            ValueKind::Tuple(value) => Ok(!value.0.is_empty()),
            ValueKind::String(value) => Ok(!value.is_empty()),
            ValueKind::Explicit(_) | ValueKind::Promotion(_) | ValueKind::Legacy(_) => Ok(true),
        }
    }
}

impl SourceOptionalBoolValue for NativeConfigValue {
    fn source_optional_truthy(&self) -> Result<Option<bool>, ConfigParseError> {
        if matches!(self.kind, ValueKind::None) {
            Ok(None)
        } else {
            Ok(Some(self.source_truthy()?))
        }
    }

    fn source_none() -> Self {
        Self::none()
    }
}

impl SourceNumericValue for NativeConfigValue {
    fn source_numeric_input(&self) -> SourceNumericInput {
        match &self.kind {
            ValueKind::None => SourceNumericInput::None,
            ValueKind::Bool(_) | ValueKind::Integer(_) | ValueKind::Explicit(_) => {
                SourceNumericInput::Integer
            }
            ValueKind::Float(_) => SourceNumericInput::Float,
            ValueKind::EmptyTuple | ValueKind::Tuple(_) => SourceNumericInput::Other,
            ValueKind::String(_) | ValueKind::Promotion(_) | ValueKind::Legacy(_) => {
                SourceNumericInput::Other
            }
        }
    }

    fn source_numeric_diagnostic(&self) -> Result<SourceNumericDiagnostic, ConfigParseError> {
        match &self.kind {
            ValueKind::None => Ok(SourceNumericDiagnostic {
                repr: "None".to_owned(),
                type_name: "<class 'NoneType'>".to_owned(),
            }),
            ValueKind::Bool(value) => Ok(SourceNumericDiagnostic {
                repr: if *value { "True" } else { "False" }.to_owned(),
                type_name: "<class 'bool'>".to_owned(),
            }),
            ValueKind::Integer(value) => Ok(SourceNumericDiagnostic {
                repr: source_int_repr(value)?,
                type_name: "<class 'int'>".to_owned(),
            }),
            ValueKind::Float(value) => Ok(SourceNumericDiagnostic {
                repr: python_float_repr(*value),
                type_name: "<class 'float'>".to_owned(),
            }),
            ValueKind::EmptyTuple => Ok(SourceNumericDiagnostic {
                repr: "()".to_owned(),
                type_name: "<class 'tuple'>".to_owned(),
            }),
            ValueKind::Tuple(value) => Ok(SourceNumericDiagnostic {
                repr: tuple_repr(value)?,
                type_name: "<class 'tuple'>".to_owned(),
            }),
            ValueKind::String(value) => Ok(SourceNumericDiagnostic {
                repr: value.clone(),
                type_name: "<class 'str'>".to_owned(),
            }),
            ValueKind::Explicit(value) => Ok(SourceNumericDiagnostic {
                repr: match value {
                    ExplicitX64Mode::Warn => "1".to_owned(),
                    ExplicitX64Mode::Error => "2".to_owned(),
                    ExplicitX64Mode::Allow => "3".to_owned(),
                },
                type_name: "<enum 'ExplicitX64Mode'>".to_owned(),
            }),
            ValueKind::Promotion(value) => Ok(SourceNumericDiagnostic {
                repr: match value {
                    NumpyDtypePromotion::Standard => "standard".to_owned(),
                    NumpyDtypePromotion::Strict => "strict".to_owned(),
                },
                type_name: "<enum 'NumpyDtypePromotion'>".to_owned(),
            }),
            ValueKind::Legacy(value) => Ok(SourceNumericDiagnostic {
                repr: match value {
                    LegacyPrngKeyState::Allow => "allow".to_owned(),
                    LegacyPrngKeyState::Warn => "warn".to_owned(),
                    LegacyPrngKeyState::Error => "error".to_owned(),
                },
                type_name: "<enum 'LegacyPrngKeyState'>".to_owned(),
            }),
        }
    }
}

impl SourceStringValue for NativeConfigValue {
    fn source_string_input(&self) -> SourceStringInput<'_> {
        match &self.kind {
            ValueKind::None => SourceStringInput::None,
            ValueKind::String(value) => SourceStringInput::ExactString(value),
            ValueKind::Promotion(value) => SourceStringInput::StringSubclass(match value {
                NumpyDtypePromotion::Standard => "standard",
                NumpyDtypePromotion::Strict => "strict",
            }),
            ValueKind::Legacy(value) => SourceStringInput::StringSubclass(match value {
                LegacyPrngKeyState::Allow => "allow",
                LegacyPrngKeyState::Warn => "warn",
                LegacyPrngKeyState::Error => "error",
            }),
            ValueKind::Bool(_)
            | ValueKind::Integer(_)
            | ValueKind::Float(_)
            | ValueKind::EmptyTuple
            | ValueKind::Tuple(_)
            | ValueKind::Explicit(_) => SourceStringInput::Other,
        }
    }

    fn source_string_diagnostic(&self) -> Result<SourceNumericDiagnostic, ConfigParseError> {
        self.source_numeric_diagnostic()
    }
}

impl SourceStringStateValue for NativeConfigValue {
    fn from_source_string(value: String) -> Self {
        Self::string(value)
    }
}

impl SourceOptionalStringStateValue for NativeConfigValue {
    fn source_none() -> Self {
        Self::none()
    }
}

impl SourceEnumValue<ExplicitX64Mode> for NativeConfigValue {
    fn source_enum_input(&self) -> Result<SourceEnumInput<ExplicitX64Mode>, ConfigParseError> {
        Ok(match &self.kind {
            ValueKind::String(value) => SourceEnumInput::String(value.clone()),
            ValueKind::Explicit(value) => SourceEnumInput::Enum(*value),
            ValueKind::None => SourceEnumInput::Other {
                repr: "None".to_owned(),
                type_name: "<class 'NoneType'>".to_owned(),
            },
            ValueKind::Bool(value) => SourceEnumInput::Other {
                repr: value
                    .to_string()
                    .replace("true", "True")
                    .replace("false", "False"),
                type_name: "<class 'bool'>".to_owned(),
            },
            ValueKind::Integer(value) => SourceEnumInput::Other {
                repr: source_int_repr(value)?,
                type_name: "<class 'int'>".to_owned(),
            },
            ValueKind::Float(value) => SourceEnumInput::Other {
                repr: python_float_repr(*value),
                type_name: "<class 'float'>".to_owned(),
            },
            ValueKind::EmptyTuple => SourceEnumInput::Other {
                repr: "()".to_owned(),
                type_name: "<class 'tuple'>".to_owned(),
            },
            ValueKind::Tuple(value) => SourceEnumInput::Other {
                repr: tuple_repr(value)?,
                type_name: "<class 'tuple'>".to_owned(),
            },
            ValueKind::Promotion(value) => SourceEnumInput::StringSubclass {
                value: match value {
                    NumpyDtypePromotion::Standard => "standard".to_owned(),
                    NumpyDtypePromotion::Strict => "strict".to_owned(),
                },
                repr: promotion_member_repr(*value),
            },
            ValueKind::Legacy(value) => SourceEnumInput::StringSubclass {
                value: value.value().to_owned(),
                repr: legacy_member_repr(*value),
            },
        })
    }
}

impl SourceEnumValue<NumpyDtypePromotion> for NativeConfigValue {
    fn source_enum_input(&self) -> Result<SourceEnumInput<NumpyDtypePromotion>, ConfigParseError> {
        Ok(match &self.kind {
            ValueKind::String(value) => SourceEnumInput::String(value.clone()),
            ValueKind::Promotion(value) => SourceEnumInput::StringSubclass {
                value: match value {
                    NumpyDtypePromotion::Standard => "standard".to_owned(),
                    NumpyDtypePromotion::Strict => "strict".to_owned(),
                },
                repr: promotion_member_repr(*value),
            },
            ValueKind::Legacy(value) => SourceEnumInput::StringSubclass {
                value: value.value().to_owned(),
                repr: legacy_member_repr(*value),
            },
            ValueKind::None => SourceEnumInput::Other {
                repr: "None".to_owned(),
                type_name: "<class 'NoneType'>".to_owned(),
            },
            ValueKind::Bool(value) => SourceEnumInput::Other {
                repr: value
                    .to_string()
                    .replace("true", "True")
                    .replace("false", "False"),
                type_name: "<class 'bool'>".to_owned(),
            },
            ValueKind::Integer(value) => SourceEnumInput::Other {
                repr: source_int_repr(value)?,
                type_name: "<class 'int'>".to_owned(),
            },
            ValueKind::Float(value) => SourceEnumInput::Other {
                repr: python_float_repr(*value),
                type_name: "<class 'float'>".to_owned(),
            },
            ValueKind::EmptyTuple => SourceEnumInput::Other {
                repr: "()".to_owned(),
                type_name: "<class 'tuple'>".to_owned(),
            },
            ValueKind::Tuple(value) => SourceEnumInput::Other {
                repr: tuple_repr(value)?,
                type_name: "<class 'tuple'>".to_owned(),
            },
            ValueKind::Explicit(value) => SourceEnumInput::Other {
                repr: match value {
                    ExplicitX64Mode::Warn => "1".to_owned(),
                    ExplicitX64Mode::Error => "2".to_owned(),
                    ExplicitX64Mode::Allow => "3".to_owned(),
                },
                type_name: "<enum 'ExplicitX64Mode'>".to_owned(),
            },
        })
    }
}

impl SourceEnumValue<LegacyPrngKeyState> for NativeConfigValue {
    fn source_enum_input(&self) -> Result<SourceEnumInput<LegacyPrngKeyState>, ConfigParseError> {
        Ok(match &self.kind {
            ValueKind::String(value) => SourceEnumInput::String(value.clone()),
            ValueKind::Legacy(value) => SourceEnumInput::StringSubclass {
                value: value.value().to_owned(),
                repr: legacy_member_repr(*value),
            },
            ValueKind::None => SourceEnumInput::Other {
                repr: "None".to_owned(),
                type_name: "<class 'NoneType'>".to_owned(),
            },
            ValueKind::Bool(value) => SourceEnumInput::Other {
                repr: value
                    .to_string()
                    .replace("true", "True")
                    .replace("false", "False"),
                type_name: "<class 'bool'>".to_owned(),
            },
            ValueKind::Integer(value) => SourceEnumInput::Other {
                repr: source_int_repr(value)?,
                type_name: "<class 'int'>".to_owned(),
            },
            ValueKind::Float(value) => SourceEnumInput::Other {
                repr: python_float_repr(*value),
                type_name: "<class 'float'>".to_owned(),
            },
            ValueKind::EmptyTuple => SourceEnumInput::Other {
                repr: "()".to_owned(),
                type_name: "<class 'tuple'>".to_owned(),
            },
            ValueKind::Tuple(value) => SourceEnumInput::Other {
                repr: tuple_repr(value)?,
                type_name: "<class 'tuple'>".to_owned(),
            },
            ValueKind::Explicit(value) => SourceEnumInput::Other {
                repr: match value {
                    ExplicitX64Mode::Warn => "1".to_owned(),
                    ExplicitX64Mode::Error => "2".to_owned(),
                    ExplicitX64Mode::Allow => "3".to_owned(),
                },
                type_name: "<enum 'ExplicitX64Mode'>".to_owned(),
            },
            ValueKind::Promotion(value) => SourceEnumInput::StringSubclass {
                value: match value {
                    NumpyDtypePromotion::Standard => "standard".to_owned(),
                    NumpyDtypePromotion::Strict => "strict".to_owned(),
                },
                repr: promotion_member_repr(*value),
            },
        })
    }
}
#[derive(Debug)]
pub enum NativeConfigError {
    Api(ConfigApiError),
    UnsupportedValue,
}

impl fmt::Display for NativeConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(formatter),
            Self::UnsupportedValue => {
                formatter.write_str("native config value has no supported Rust source protocol")
            }
        }
    }
}
impl Error for NativeConfigError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::UnsupportedValue => None,
        }
    }
}
impl From<ConfigApiError> for NativeConfigError {
    fn from(error: ConfigApiError) -> Self {
        Self::Api(error)
    }
}

/// A `NativeConfigProvider` backed by the process-pinned config DLL.
pub struct ConfigNativeProvider {
    library: Arc<ConfigLibrary>,
}

impl ConfigNativeProvider {
    /// Opens the Python-free config library built with the `jaxlib` crate.
    pub fn open_bundled() -> Result<Self, NativeConfigError> {
        Self::open(ConfigLibrary::bundled_path())
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, NativeConfigError> {
        Ok(Self {
            library: Arc::new(ConfigLibrary::open(path.as_ref())?),
        })
    }

    fn api(&self) -> &jaxlib::config::ConfigApi {
        self.library.api()
    }

    /// Registers the source-defined context-manager defaults over the native
    /// ABI. The pinned checkout reports xla_client version 525, so the
    /// post-509 jaxpr-context slot is included for `compute_on_context_manager`.
    pub fn register_context_managers(&self) -> Result<(i32, i32, i32, i32), NativeConfigError> {
        let mesh = self.register(
            "mesh_context_manager",
            NativeConfigValue::empty_tuple(),
            ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..ConfigMetadata::default()
            },
        )?;
        let compute = self.register(
            "compute_on_context_manager",
            NativeConfigValue::none(),
            ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                include_in_jaxpr_eqn_ctx: true,
            },
        )?;
        let metadata = self.register(
            "xla_metadata_context_manager",
            NativeConfigValue::none(),
            ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..ConfigMetadata::default()
            },
        )?;
        let pallas = self.register(
            "pallas_tpu_interpret_mode_context_manager",
            NativeConfigValue::none(),
            ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..ConfigMetadata::default()
            },
        )?;
        Ok((mesh, compute, metadata, pallas))
    }

    fn snapshot(&self, kind: SnapshotKind) -> Result<Vec<NativeConfigValue>, NativeConfigError> {
        self.api()
            .snapshot(kind)?
            .into_iter()
            .map(NativeConfigValue::infer)
            .collect()
    }

    fn slots(values: &[NativeSlot<NativeConfigValue>]) -> Vec<Option<&ConfigValue>> {
        values
            .iter()
            .map(|value| match value {
                NativeSlot::Unset => None,
                NativeSlot::Value(value) => Some(value.raw()),
            })
            .collect()
    }

    fn slot(
        value: Option<ConfigValue>,
    ) -> Result<NativeSlot<NativeConfigValue>, NativeConfigError> {
        value
            .map(NativeConfigValue::infer)
            .transpose()
            .map(|value| value.map_or(NativeSlot::Unset, NativeSlot::Value))
    }
}

impl NativeConfigProvider for ConfigNativeProvider {
    type Value = NativeConfigValue;
    type Id = i32;
    type Error = NativeConfigError;

    fn register(
        &self,
        name: &str,
        default: Self::Value,
        metadata: ConfigMetadata,
    ) -> Result<Self::Id, Self::Error> {
        Ok(self.api().register(
            name,
            default.raw(),
            metadata.include_in_jit_key,
            metadata.include_in_trace_context,
            metadata.include_in_jaxpr_eqn_ctx,
        )?)
    }

    fn is_none(&self, value: &Self::Value) -> bool {
        matches!(value.kind, ValueKind::None)
    }

    fn get(&self, id: Self::Id) -> Result<Self::Value, Self::Error> {
        NativeConfigValue::infer(self.api().get(id)?)
    }

    fn get_global(&self, id: Self::Id) -> Result<Self::Value, Self::Error> {
        NativeConfigValue::infer(self.api().get_global(id)?)
    }

    fn get_local(&self, id: Self::Id) -> Result<NativeSlot<Self::Value>, Self::Error> {
        Self::slot(self.api().get_local(id)?)
    }

    fn set_global(&self, id: Self::Id, value: Self::Value) -> Result<(), Self::Error> {
        Ok(self.api().set_global(id, value.raw())?)
    }

    fn set_local(&self, id: Self::Id, value: NativeSlot<Self::Value>) -> Result<(), Self::Error> {
        let values = [value];
        let slots = Self::slots(&values);
        Ok(self.api().set_local(id, slots[0])?)
    }

    fn swap_local(
        &self,
        id: Self::Id,
        value: NativeSlot<Self::Value>,
    ) -> Result<NativeSlot<Self::Value>, Self::Error> {
        let values = [value];
        let slots = Self::slots(&values);
        Self::slot(self.api().swap_local(id, slots[0])?)
    }

    fn jit_configs(&self) -> Result<Vec<Self::Value>, Self::Error> {
        self.snapshot(SnapshotKind::Jit)
    }

    fn jit_config_names(&self) -> Result<Vec<String>, Self::Error> {
        Ok(self.api().snapshot_names(SnapshotKind::Jit)?)
    }

    fn trace_context(&self) -> Result<Vec<Self::Value>, Self::Error> {
        self.snapshot(SnapshotKind::Trace)
    }

    fn trace_context_names(&self) -> Result<Vec<String>, Self::Error> {
        Ok(self.api().snapshot_names(SnapshotKind::Trace)?)
    }

    fn jaxpr_eqn_ctx_vals(&self) -> Result<Vec<Self::Value>, Self::Error> {
        self.snapshot(SnapshotKind::JaxprEqnCtx)
    }

    fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, Self::Error> {
        Ok(self.api().snapshot_names(SnapshotKind::JaxprEqnCtx)?)
    }

    fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<Self::Value>],
    ) -> Result<Vec<NativeSlot<Self::Value>>, Self::Error> {
        self.api()
            .swap_local_jaxpr_eqn_ctx(&Self::slots(values))?
            .into_iter()
            .map(Self::slot)
            .collect()
    }

    fn set_local_jaxpr_eqn_ctx(
        &self,
        values: &[NativeSlot<Self::Value>],
    ) -> Result<(), Self::Error> {
        Ok(self.api().set_local_jaxpr_eqn_ctx(&Self::slots(values))?)
    }
}
