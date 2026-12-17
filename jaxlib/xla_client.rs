//! Python-free orchestration of the pinned JAX PJRT GPU option factory.
//!
//! This module translates only the environment/options layer from
//! jaxlib.xla_client.generate_pjrt_gpu_plugin_options. Native PJRT value
//! encoding and client construction remain separate operations.

use indexmap::IndexMap;
use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

/// The xla_client compatibility version from the pinned JAX source.
pub const XLA_CLIENT_VERSION: u32 = 525;

#[allow(non_upper_case_globals)]
pub const _version: u32 = XLA_CLIENT_VERSION;

/// Function-like forwarding macro for the source-shaped bang form.
#[macro_export]
macro_rules! generate_pjrt_gpu_plugin_options {
    () => {{ $crate::xla_client::generate_pjrt_gpu_plugin_options() }};
}

pub use crate::generate_pjrt_gpu_plugin_options;

/// A deferred GPU plugin option. Integers remain arbitrary precision until a
/// later native-boundary adapter explicitly chooses an ABI representation.
#[derive(Clone, Debug, PartialEq)]
pub enum PjrtGpuPluginOptionValue {
    String(String),
    Integer(BigInt),
    Float(f64),
    Bool(bool),
}

/// Ordered options produced by generate_pjrt_gpu_plugin_options.
pub type PjrtGpuPluginOptions = IndexMap<String, PjrtGpuPluginOptionValue>;

/// Failure while reading or parsing one GPU plugin environment option.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtGpuPluginOptionsError {
    EnvironmentNotUnicode {
        name: String,
        value: std::ffi::OsString,
    },
    ConflictingMemoryFraction,
    InvalidAllocator {
        value: String,
    },
    InvalidFloat {
        value: String,
    },
    InvalidInteger {
        value: String,
    },
    IntegerDigitLimit {
        digits: usize,
    },
}

impl std::fmt::Display for PjrtGpuPluginOptionsError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EnvironmentNotUnicode { name, value } => {
                write!(
                    formatter,
                    "environment variable {name} is not valid Unicode: {value:?}"
                )
            }
            Self::ConflictingMemoryFraction => formatter.write_str(
                "XLA_CLIENT_MEM_FRACTION is specified together with \
                 XLA_PYTHON_CLIENT_MEM_FRACTION. Remove the latter one, it is deprecated.",
            ),
            Self::InvalidAllocator { value } => write!(
                formatter,
                "XLA_PYTHON_CLIENT_ALLOCATOR env var must be one of \
                 \"default\", \"platform\", \"bfc\", \"cuda_async\", \"vmm\", \"address\", \
                 got \"{value}\""
            ),
            Self::InvalidFloat { value } => write!(
                formatter,
                "could not convert string to float: {}",
                python_quote(value)
            ),
            Self::InvalidInteger { value } => write!(
                formatter,
                "invalid literal for int() with base 10: {}",
                python_quote(value)
            ),
            Self::IntegerDigitLimit { digits } => write!(
                formatter,
                "Exceeds the limit (4300 digits) for integer string conversion: value has {digits} digits; use sys.set_int_max_str_digits() to increase the limit"
            ),
        }
    }
}

impl std::error::Error for PjrtGpuPluginOptionsError {}

/// Read the process environment and generate the ordered GPU plugin options.
pub fn generate_pjrt_gpu_plugin_options() -> Result<PjrtGpuPluginOptions, PjrtGpuPluginOptionsError>
{
    generate_pjrt_gpu_plugin_options_with(|name| match std::env::var_os(name) {
        None => Ok(None),
        Some(value) => value.clone().into_string().map(Some).map_err(|_| {
            PjrtGpuPluginOptionsError::EnvironmentNotUnicode {
                name: name.to_owned(),
                value,
            }
        }),
    })
}

fn generate_pjrt_gpu_plugin_options_with<L>(
    lookup: L,
) -> Result<PjrtGpuPluginOptions, PjrtGpuPluginOptionsError>
where
    L: Fn(&str) -> Result<Option<String>, PjrtGpuPluginOptionsError>,
{
    let mut options = IndexMap::new();
    options.insert(
        "platform_name".to_owned(),
        PjrtGpuPluginOptionValue::String("cuda".to_owned()),
    );

    let allocator = lookup("XLA_PYTHON_CLIENT_ALLOCATOR")?
        .unwrap_or_else(|| "default".to_owned())
        .to_lowercase();
    let mut memory_fraction = lookup("XLA_CLIENT_MEM_FRACTION")?.unwrap_or_default();
    let deprecated_memory_fraction = lookup("XLA_PYTHON_CLIENT_MEM_FRACTION")?.unwrap_or_default();
    if !deprecated_memory_fraction.is_empty() {
        if !memory_fraction.is_empty() {
            return Err(PjrtGpuPluginOptionsError::ConflictingMemoryFraction);
        }
        memory_fraction = deprecated_memory_fraction;
    }
    let preallocate = lookup("XLA_PYTHON_CLIENT_PREALLOCATE")?.unwrap_or_default();
    let collective_memory_size =
        lookup("XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB")?.unwrap_or_default();

    const ALLOWED_ALLOCATORS: [&str; 6] =
        ["default", "platform", "bfc", "cuda_async", "vmm", "address"];
    if !ALLOWED_ALLOCATORS.contains(&allocator.as_str()) {
        return Err(PjrtGpuPluginOptionsError::InvalidAllocator { value: allocator });
    }
    options.insert(
        "allocator".to_owned(),
        PjrtGpuPluginOptionValue::String(allocator),
    );

    if !memory_fraction.is_empty() {
        options.insert(
            "memory_fraction".to_owned(),
            PjrtGpuPluginOptionValue::Float(parse_python_float(&memory_fraction)?),
        );
    } else {
        options.insert(
            "memory_fraction_policy".to_owned(),
            PjrtGpuPluginOptionValue::String("0.75+".to_owned()),
        );
    }

    if !preallocate.is_empty() {
        options.insert(
            "preallocate".to_owned(),
            PjrtGpuPluginOptionValue::Bool(!matches!(
                preallocate.as_str(),
                "false" | "False" | "0"
            )),
        );
    }

    if !collective_memory_size.is_empty() {
        let value = parse_python_int(&collective_memory_size)?;
        options.insert(
            "collective_memory_size".to_owned(),
            PjrtGpuPluginOptionValue::Integer(value * (BigInt::from(1_u32) << 20)),
        );
    }

    let abort =
        lookup("XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE")?.unwrap_or_else(|| "0".to_owned());
    options.insert(
        "abort_collectives_on_failure".to_owned(),
        PjrtGpuPluginOptionValue::Bool(parse_python_int(&abort)? != BigInt::from(0_u8)),
    );

    let use_tfrt_gpu_client =
        lookup("XLA_PYTHON_CLIENT_USE_TFRT_GPU_CLIENT")?.unwrap_or_else(|| "0".to_owned());
    options.insert(
        "use_tfrt_gpu_client".to_owned(),
        PjrtGpuPluginOptionValue::Bool(
            parse_python_int(&use_tfrt_gpu_client)? != BigInt::from(0_u8),
        ),
    );

    Ok(options)
}

fn parse_python_int(value: &str) -> Result<BigInt, PjrtGpuPluginOptionsError> {
    let original = value.to_owned();
    let value = value.trim_matches(is_python_whitespace);
    let (negative, digits) = match value.as_bytes().first() {
        Some(b'+') => (false, &value[1..]),
        Some(b'-') => (true, &value[1..]),
        _ => (false, value),
    };
    if digits.is_empty() {
        return Err(PjrtGpuPluginOptionsError::InvalidInteger { value: original });
    }
    let mut normalized = String::with_capacity(digits.len());
    let mut previous_digit = false;
    for character in digits.chars() {
        if character == '_' {
            if !previous_digit {
                return Err(PjrtGpuPluginOptionsError::InvalidInteger { value: original });
            }
            previous_digit = false;
            continue;
        }
        let Some(digit) = unicode_decimal_digit(character) else {
            return Err(PjrtGpuPluginOptionsError::InvalidInteger { value: original });
        };
        normalized.push(char::from_digit(digit, 10).expect("decimal digit is below ten"));
        previous_digit = true;
    }
    if !previous_digit {
        return Err(PjrtGpuPluginOptionsError::InvalidInteger { value: original });
    }
    if normalized.chars().count() > 4300 {
        return Err(PjrtGpuPluginOptionsError::IntegerDigitLimit {
            digits: normalized.chars().count(),
        });
    }
    let mut result = BigInt::parse_bytes(normalized.as_bytes(), 10).ok_or_else(|| {
        PjrtGpuPluginOptionsError::InvalidInteger {
            value: original.clone(),
        }
    })?;
    if negative {
        result = -result;
    }
    Ok(result)
}

fn parse_python_float(value: &str) -> Result<f64, PjrtGpuPluginOptionsError> {
    let original = value.to_owned();
    let mut normalized = String::with_capacity(value.len());
    for character in value.trim_matches(is_python_whitespace).chars() {
        if character == '_' {
            normalized.push(character);
        } else if let Some(digit) = unicode_decimal_digit(character) {
            normalized.push(char::from_digit(digit, 10).expect("decimal digit is below ten"));
        } else {
            normalized.push(character);
        }
    }
    let (sign, body) = if normalized.starts_with('+') || normalized.starts_with('-') {
        (&normalized[..1], &normalized[1..])
    } else {
        ("", normalized.as_str())
    };
    if body.eq_ignore_ascii_case("inf") || body.eq_ignore_ascii_case("infinity") {
        return Ok(if sign == "-" {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if body.eq_ignore_ascii_case("nan") {
        return Ok(if sign == "-" { -f64::NAN } else { f64::NAN });
    }
    if !valid_float_literal(body) {
        return Err(PjrtGpuPluginOptionsError::InvalidFloat { value: original });
    }
    normalized
        .replace('_', "")
        .parse()
        .map_err(|_| PjrtGpuPluginOptionsError::InvalidFloat { value: original })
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

fn python_quote(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut rendered = String::with_capacity(value.len() + 2);
    rendered.push(quote);
    for character in value.chars() {
        match character {
            '\\' => rendered.push_str("\\\\"),
            '\n' => rendered.push_str("\\n"),
            '\r' => rendered.push_str("\\r"),
            '\t' => rendered.push_str("\\t"),
            '\0' => rendered.push_str("\\x00"),
            '\x07' => rendered.push_str("\\x07"),
            '\x08' => rendered.push_str("\\x08"),
            '\x0b' => rendered.push_str("\\x0b"),
            '\x0c' => rendered.push_str("\\x0c"),
            character if character == quote => {
                rendered.push('\\');
                rendered.push(character);
            }
            character if character.is_ascii_control() => {
                use std::fmt::Write;
                let _ = write!(rendered, "\\x{:02x}", character as u32);
            }
            character if !is_python_printable(character) => {
                use std::fmt::Write;
                let value = character as u32;
                if value <= 0xff {
                    let _ = write!(rendered, "\\x{:02x}", value);
                } else if value <= 0xffff {
                    let _ = write!(rendered, "\\u{:04x}", value);
                } else {
                    let _ = write!(rendered, "\\U{:08x}", value);
                }
            }
            character => rendered.push(character),
        }
    }
    rendered.push(quote);
    rendered
}

fn is_python_printable(character: char) -> bool {
    if character == ' ' {
        return true;
    }
    matches!(
        get_general_category(character),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
            | GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::MathSymbol
            | GeneralCategory::OtherSymbol
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(
        values: &'a [(&'a str, &'a str)],
    ) -> impl Fn(&str) -> Result<Option<String>, PjrtGpuPluginOptionsError> + 'a {
        move |name| {
            Ok(values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned()))
        }
    }

    #[test]
    fn source_options_preserve_order_precedence_and_numeric_values() {
        let values = [
            ("XLA_PYTHON_CLIENT_ALLOCATOR", "CUDA_ASYNC"),
            ("XLA_PYTHON_CLIENT_MEM_FRACTION", "2"),
            ("XLA_PYTHON_CLIENT_PREALLOCATE", "FALSE"),
            ("XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB", "١٠"),
            ("XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE", "-0"),
            ("XLA_PYTHON_CLIENT_USE_TFRT_GPU_CLIENT", "+2"),
        ];
        let options = generate_pjrt_gpu_plugin_options_with(lookup(&values)).unwrap();
        assert_eq!(
            options.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "platform_name",
                "allocator",
                "memory_fraction",
                "preallocate",
                "collective_memory_size",
                "abort_collectives_on_failure",
                "use_tfrt_gpu_client"
            ]
        );
        assert_eq!(
            options.get("allocator"),
            Some(&PjrtGpuPluginOptionValue::String("cuda_async".to_owned()))
        );
        assert_eq!(
            options.get("collective_memory_size"),
            Some(&PjrtGpuPluginOptionValue::Integer(BigInt::from(
                10_485_760_u32
            )))
        );
        assert_eq!(
            options.get("preallocate"),
            Some(&PjrtGpuPluginOptionValue::Bool(true))
        );
        assert_eq!(
            options.get("abort_collectives_on_failure"),
            Some(&PjrtGpuPluginOptionValue::Bool(false))
        );
        assert_eq!(
            options.get("use_tfrt_gpu_client"),
            Some(&PjrtGpuPluginOptionValue::Bool(true))
        );
    }

    #[test]
    fn source_options_default_policy_and_error_order() {
        let options = generate_pjrt_gpu_plugin_options_with(lookup(&[])).unwrap();
        assert_eq!(
            options.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "platform_name",
                "allocator",
                "memory_fraction_policy",
                "abort_collectives_on_failure",
                "use_tfrt_gpu_client"
            ]
        );
        assert_eq!(
            options.get("memory_fraction_policy"),
            Some(&PjrtGpuPluginOptionValue::String("0.75+".to_owned()))
        );

        let values = [
            ("XLA_CLIENT_MEM_FRACTION", "1"),
            ("XLA_PYTHON_CLIENT_MEM_FRACTION", "2"),
        ];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values)).unwrap_err(),
            PjrtGpuPluginOptionsError::ConflictingMemoryFraction
        );
        let values = [("XLA_PYTHON_CLIENT_ALLOCATOR", "invalid")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values))
                .unwrap_err()
                .to_string(),
            "XLA_PYTHON_CLIENT_ALLOCATOR env var must be one of \"default\", \"platform\", \"bfc\", \"cuda_async\", \"vmm\", \"address\", got \"invalid\""
        );
    }

    #[test]
    fn source_options_report_python_numeric_errors() {
        let values = [("XLA_CLIENT_MEM_FRACTION", "not-a-float")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values))
                .unwrap_err()
                .to_string(),
            "could not convert string to float: 'not-a-float'"
        );
        let values = [(
            "XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE",
            "not-an-int",
        )];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&values))
                .unwrap_err()
                .to_string(),
            "invalid literal for int() with base 10: 'not-an-int'"
        );
    }
    #[test]
    fn source_version_alias_and_bang_forwarding_compile() {
        assert_eq!(_version, 525);
        let _call: fn() -> Result<PjrtGpuPluginOptions, PjrtGpuPluginOptionsError> =
            || crate::xla_client::generate_pjrt_gpu_plugin_options!();
    }

    #[test]
    fn source_numeric_repr_and_digit_limit_match_helpers() {
        let quoted = [("XLA_CLIENT_MEM_FRACTION", "a'b")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&quoted))
                .unwrap_err()
                .to_string(),
            "could not convert string to float: \"a'b\""
        );
        let control = [("XLA_CLIENT_MEM_FRACTION", "\x01")];
        assert_eq!(
            generate_pjrt_gpu_plugin_options_with(lookup(&control))
                .unwrap_err()
                .to_string(),
            "could not convert string to float: '\\x01'"
        );

        let accepted = "1".repeat(4300);
        let result = generate_pjrt_gpu_plugin_options_with(|name| {
            Ok(
                if name == "XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE" {
                    Some(accepted.clone())
                } else {
                    None
                },
            )
        });
        assert!(result.is_ok());

        let rejected = "0".repeat(4301);
        let error = generate_pjrt_gpu_plugin_options_with(|name| {
            Ok(
                if name == "XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE" {
                    Some(rejected.clone())
                } else {
                    None
                },
            )
        })
        .unwrap_err();
        match error {
            PjrtGpuPluginOptionsError::IntegerDigitLimit { digits } => {
                assert_eq!(digits, 4301);
                assert_eq!(
                    error.to_string(),
                    "Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; use sys.set_int_max_str_digits() to increase the limit"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
