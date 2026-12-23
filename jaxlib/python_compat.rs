//! Small Python-compatible scalar formatting/parsing leaves shared by jaxlib
//! option adapters and the root configuration layer.

use std::fmt::Write as _;
use std::sync::OnceLock;

use num_bigint::{BigInt, BigUint};
use unicode_general_category::{GeneralCategory, get_general_category};

const INTEGER_STRING_LIMIT: usize = 4300;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntegerStringError {
    DigitLimit,
}

impl std::fmt::Display for IntegerStringError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(
            "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit",
        )
    }
}

impl std::error::Error for IntegerStringError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntegerParseError {
    Invalid { value: String },
    DigitLimit { digits: usize },
}

impl std::fmt::Display for IntegerParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid { value } => write!(
                formatter,
                "invalid literal for int() with base 10: {}",
                python_repr(value)
            ),
            Self::DigitLimit { digits } => write!(
                formatter,
                "Exceeds the limit (4300 digits) for integer string conversion: value has {digits} digits; use sys.set_int_max_str_digits() to increase the limit"
            ),
        }
    }
}

impl std::error::Error for IntegerParseError {}

/// Formats a BigInt as Python's `str(int)`, preserving its digit limit.
pub fn integer_to_string(value: &BigInt) -> Result<String, IntegerStringError> {
    static LIMIT: OnceLock<BigUint> = OnceLock::new();
    let limit = LIMIT.get_or_init(|| BigUint::from(10_u8).pow(INTEGER_STRING_LIMIT as u32));
    if value.magnitude() >= limit {
        return Err(IntegerStringError::DigitLimit);
    }
    Ok(value.to_string())
}

/// Parses the source decimal-integer grammar without narrowing the result.
pub fn parse_decimal_integer(value: &str) -> Result<BigInt, IntegerParseError> {
    let original = value.to_owned();
    let value = value.trim_matches(is_python_whitespace);
    let (negative, digits) = match value.as_bytes().first() {
        Some(b'+') => (false, &value[1..]),
        Some(b'-') => (true, &value[1..]),
        _ => (false, value),
    };
    if digits.is_empty() {
        return Err(IntegerParseError::Invalid { value: original });
    }
    let mut normalized = String::with_capacity(digits.len());
    let mut previous_digit = false;
    for character in digits.chars() {
        if character == '_' {
            if !previous_digit {
                return Err(IntegerParseError::Invalid { value: original });
            }
            previous_digit = false;
            continue;
        }
        let Some(digit) = unicode_decimal_digit(character) else {
            return Err(IntegerParseError::Invalid { value: original });
        };
        normalized.push(char::from_digit(digit, 10).expect("decimal digit is below ten"));
        previous_digit = true;
    }
    if !previous_digit {
        return Err(IntegerParseError::Invalid { value: original });
    }
    let digits = normalized.chars().count();
    if digits > INTEGER_STRING_LIMIT {
        return Err(IntegerParseError::DigitLimit { digits });
    }
    let mut result = BigInt::parse_bytes(normalized.as_bytes(), 10).ok_or_else(|| {
        IntegerParseError::Invalid {
            value: original.clone(),
        }
    })?;
    if negative {
        result = -result;
    }
    Ok(result)
}

/// Python-compatible repr for a standalone string value.
pub fn python_repr(value: &str) -> String {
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
                let _ = write!(rendered, "\\x{:02x}", character as u32);
            }
            character if !is_python_printable(character) => {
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
