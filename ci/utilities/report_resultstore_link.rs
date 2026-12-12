//! Report a ResultStore link to GitHub Actions.
//!
//! This is the Rust equivalent of JAX's
//! `ci/utilities/report_resultstore_link.py`.  The executable performs no
//! network access: it writes the same workflow command that the Python tool
//! writes to standard error.

use jax::_src::deprecations::python_repr;
use num_bigint::BigInt;
#[cfg(not(test))]
use std::env;
use std::io::{self, Write};
#[cfg(not(test))]
use std::path::Path;
use unicode_general_category::{GeneralCategory, get_general_category};

/// Parsed command-line arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arguments {
    pub description: String,
    pub invocation_id: String,
    pub bazel_exit_code: BigInt,
}

/// The two successful outcomes of argparse: help or parsed arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseResult {
    Help,
    Arguments(Arguments),
}

/// Return the decimal value of a Unicode `Nd` digit.
///
/// Python's `int(value)` accepts every Unicode decimal digit, rather than
/// only ASCII digits.  Unicode decimal digits are allocated in ten-character
/// blocks; this table covers Unicode 15.0, the version used by this crate's
/// `unicode-general-category` dependency.
fn decimal_digit(character: char) -> Option<u8> {
    let value = character as u32;
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    // A few mathematical `Nd` sets are adjacent, so finding the preceding
    // category boundary alone is not enough to identify a decimal block.
    const BLOCKS: &[(u32, u32)] = &[
        (0x0030, 0x0039),
        (0x0660, 0x0669),
        (0x06f0, 0x06f9),
        (0x07c0, 0x07c9),
        (0x0966, 0x096f),
        (0x09e6, 0x09ef),
        (0x0a66, 0x0a6f),
        (0x0ae6, 0x0aef),
        (0x0b66, 0x0b6f),
        (0x0be6, 0x0bef),
        (0x0c66, 0x0c6f),
        (0x0ce6, 0x0cef),
        (0x0d66, 0x0d6f),
        (0x0de6, 0x0def),
        (0x0e50, 0x0e59),
        (0x0ed0, 0x0ed9),
        (0x0f20, 0x0f29),
        (0x1040, 0x1049),
        (0x1090, 0x1099),
        (0x17e0, 0x17e9),
        (0x1810, 0x1819),
        (0x1946, 0x194f),
        (0x19d0, 0x19d9),
        (0x1a80, 0x1a89),
        (0x1a90, 0x1a99),
        (0x1b50, 0x1b59),
        (0x1bb0, 0x1bb9),
        (0x1c40, 0x1c49),
        (0x1c50, 0x1c59),
        (0xa620, 0xa629),
        (0xa8d0, 0xa8d9),
        (0xa900, 0xa909),
        (0xa9d0, 0xa9d9),
        (0xa9f0, 0xa9f9),
        (0xaa50, 0xaa59),
        (0xabf0, 0xabf9),
        (0xff10, 0xff19),
        (0x104a0, 0x104a9),
        (0x10d30, 0x10d39),
        (0x11066, 0x1106f),
        (0x110f0, 0x110f9),
        (0x11136, 0x1113f),
        (0x111d0, 0x111d9),
        (0x112f0, 0x112f9),
        (0x11450, 0x11459),
        (0x114d0, 0x114d9),
        (0x11650, 0x11659),
        (0x116c0, 0x116c9),
        (0x11730, 0x11739),
        (0x118e0, 0x118e9),
        (0x11950, 0x11959),
        (0x11c50, 0x11c59),
        (0x11d50, 0x11d59),
        (0x11da0, 0x11da9),
        (0x11fc0, 0x11fc9),
        (0x16a60, 0x16a69),
        (0x16ac0, 0x16ac9),
        (0x16b50, 0x16b59),
        (0x1d7ce, 0x1d7d7),
        (0x1d7d8, 0x1d7e1),
        (0x1d7e2, 0x1d7eb),
        (0x1d7ec, 0x1d7f5),
        (0x1d7f6, 0x1d7ff),
        (0x1e140, 0x1e149),
        (0x1e2f0, 0x1e2f9),
        (0x1e4f0, 0x1e4f9),
        (0x1e950, 0x1e959),
        (0x1fbf0, 0x1fbf9),
    ];
    BLOCKS.iter().find_map(|&(start, end)| {
        (start..=end)
            .contains(&value)
            .then_some((value - start) as u8)
    })
}

/// Parse a string using Python's base-10 `int()` spelling.
///
/// This intentionally accepts arbitrary precision, surrounding Unicode
/// whitespace, Unicode decimal digits, and a single underscore between each
/// pair of digits.  It does not narrow to a machine integer.
pub fn parse_python_int(value: &str) -> Option<BigInt> {
    let is_python_whitespace = |character: char| {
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
    };
    let value = value.trim_matches(is_python_whitespace);
    let (negative, digits) = if let Some(rest) = value.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = value.strip_prefix('+') {
        (false, rest)
    } else {
        (false, value)
    };
    if digits.is_empty() {
        return None;
    }

    let mut ascii = String::with_capacity(digits.len());
    let mut previous_was_digit = false;
    let mut saw_digit = false;
    for character in digits.chars() {
        if character == '_' {
            if !previous_was_digit {
                return None;
            }
            previous_was_digit = false;
            continue;
        }
        let digit = decimal_digit(character)?;
        ascii.push(char::from(b'0' + digit));
        previous_was_digit = true;
        saw_digit = true;
    }
    if !saw_digit || !previous_was_digit {
        return None;
    }
    let mut result = BigInt::parse_bytes(ascii.as_bytes(), 10)?;
    if negative {
        result = -result;
    }
    Some(result)
}

fn usage(program: &str) -> String {
    format!(
        "usage: {program} [-h] description invocation_id bazel_exit_code\n\nReports a ResultStore link to GitHub Actions.\n\npositional arguments:\n  description       Description of the Bazel invocation (e.g. 'CPU tests').\n  invocation_id    The Bazel invocation ID.\n  bazel_exit_code  The exit code of the Bazel command.\n\noptions:\n  -h, --help       show this help message and exit\n"
    )
}

fn usage_line(program: &str) -> String {
    format!("usage: {program} [-h] description invocation_id bazel_exit_code\n")
}

fn is_negative_number_option(value: &str) -> bool {
    let Some(rest) = value.strip_prefix('-') else {
        return false;
    };
    let is_digit = |character: char| decimal_digit(character).is_some();
    let (whole, fraction) = rest
        .split_once('.')
        .map_or((rest, None), |(w, f)| (w, Some(f)));
    match fraction {
        None => !whole.is_empty() && whole.chars().all(is_digit),
        Some(fraction) => {
            !fraction.is_empty() && fraction.chars().all(is_digit) && whole.chars().all(is_digit)
        }
    }
}

fn is_help_option(value: &str) -> bool {
    value.starts_with("--") && !value.contains('=') && "--help".starts_with(value)
}

fn help_explicit_argument(value: &str) -> Option<(&str, &str)> {
    if let Some(argument) = value.strip_prefix("-h")
        && !argument.is_empty()
    {
        return Some(("-h/--help", argument));
    }
    let (option, argument) = value.split_once('=')?;
    (option.starts_with("--") && "--help".starts_with(option)).then_some(("-h/--help", argument))
}

/// Parse the three positional arguments with argparse-compatible outcomes.
pub fn parse_args<I, S>(arguments: I, program: &str) -> Result<ParseResult, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let arguments: Vec<String> = arguments.into_iter().map(Into::into).collect();
    let mut positional = Vec::new();
    let mut extras = Vec::new();
    let mut options_ended = false;
    for argument in arguments {
        if !options_ended && argument == "--" {
            options_ended = true;
            continue;
        }
        if !options_ended {
            if argument == "-h" || is_help_option(&argument) {
                return Ok(ParseResult::Help);
            }
            if let Some((option, explicit)) = help_explicit_argument(&argument) {
                return Err(format!(
                    "{program}: error: argument {option}: ignored explicit argument {}\n",
                    python_repr(explicit)
                ));
            }
            if argument.len() > 1
                && argument.starts_with('-')
                && !is_negative_number_option(&argument)
            {
                extras.push(argument);
                continue;
            }
        }
        if positional.len() >= 3 {
            extras.push(argument);
            continue;
        }
        positional.push(argument);
        if positional.len() == 3 {
            if let Some(value) = parse_python_int(&positional[2]) {
                let _ = value;
            } else {
                return Err(format!(
                    "{program}: error: argument bazel_exit_code: invalid int value: {}\n",
                    python_repr(&positional[2])
                ));
            }
        }
    }
    let names = ["description", "invocation_id", "bazel_exit_code"];
    if positional.len() < 3 {
        let missing = names[positional.len()..].join(", ");
        return Err(format!(
            "{program}: error: the following arguments are required: {missing}\n"
        ));
    }
    if !extras.is_empty() {
        return Err(format!(
            "{program}: error: unrecognized arguments: {}\n",
            extras.join(" ")
        ));
    }
    let bazel_exit_code = parse_python_int(&positional[2]).expect("validated above");
    Ok(ParseResult::Arguments(Arguments {
        description: positional[0].clone(),
        invocation_id: positional[1].clone(),
        bazel_exit_code,
    }))
}

/// Construct the exact GitHub Actions workflow command emitted by the source.
pub fn resultstore_link_message(
    description: &str,
    invocation_id: &str,
    bazel_exit_code: &BigInt,
) -> String {
    let url = format!("https://source.cloud.google.com/results/invocations/{invocation_id}");
    let title = format!("ResultStore Link: {description}");
    if bazel_exit_code == &BigInt::from(0_u8) {
        format!(
            "::notice title={title}::{description} passed (ResultStore: {url} visible to Googlers only)\n"
        )
    } else {
        format!(
            "::error title={title}::{description} failed (ResultStore: {url} visible to Googlers only)%0A%0ATo view the Bazel output, expand the 'Bazel {description}' log group.\n"
        )
    }
}

/// Shared core for the function and function-like macro forms.
pub fn report_resultstore_link(
    description: &str,
    invocation_id: &str,
    bazel_exit_code: &BigInt,
) -> String {
    resultstore_link_message(description, invocation_id, bazel_exit_code)
}

/// Function-like equivalent of [`report_resultstore_link`].
#[macro_export]
macro_rules! report_resultstore_link {
    ($description:expr, $invocation_id:expr, $bazel_exit_code:expr $(,)?) => {{ $crate::report_resultstore_link($description, $invocation_id, $bazel_exit_code) }};
}

/// Run the CLI with injected streams, which keeps behavior tests independent
/// of process-global stdout/stderr.
pub fn run_with<I, S, W, E>(
    arguments: I,
    program: &str,
    output: &mut W,
    errors: &mut E,
) -> io::Result<i32>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
    W: Write,
    E: Write,
{
    match parse_args(arguments, program) {
        Ok(ParseResult::Help) => {
            write!(output, "{}", usage(program))?;
            Ok(0)
        }
        Ok(ParseResult::Arguments(arguments)) => {
            write!(
                errors,
                "{}",
                report_resultstore_link(
                    &arguments.description,
                    &arguments.invocation_id,
                    &arguments.bazel_exit_code,
                )
            )?;
            Ok(0)
        }
        Err(error) => {
            write!(errors, "{}{}", usage_line(program), error)?;
            Ok(2)
        }
    }
}

#[cfg(not(test))]
fn main() {
    let mut output = io::stdout().lock();
    let mut errors = io::stderr().lock();
    let program = env::args()
        .next()
        .map(|value| {
            Path::new(&value)
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or(&value)
                .to_owned()
        })
        .unwrap_or_else(|| "report_resultstore_link".to_owned());
    let result = run_with(env::args().skip(1), &program, &mut output, &mut errors);
    match result {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            let _ = writeln!(io::stderr(), "{error}");
            std::process::exit(1);
        }
    }
}
