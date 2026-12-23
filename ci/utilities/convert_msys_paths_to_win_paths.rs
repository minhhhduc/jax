// Copyright 2024 The JAX Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Convert selected MSYS-style environment paths with `cygpath`.
//!
//! This is the Rust equivalent of JAX's
//! `ci/utilities/convert_msys_paths_to_win_paths.py`. The executable keeps
//! the source tool's stdout-oriented diagnostics and emits shell assignments;
//! it does not mutate the process environment.

#[cfg(not(test))]
use std::env;
use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;

use jax::_src::deprecations::python_repr;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandResult {
    pub stdout: String,
    pub return_code: Option<u64>,
    pub signal: Option<String>,
}

impl CommandResult {
    pub fn success(stdout: impl Into<String>) -> Self {
        Self {
            stdout: stdout.into(),
            return_code: Some(0),
            signal: None,
        }
    }

    pub fn failure(return_code: u64) -> Self {
        Self {
            stdout: String::new(),
            return_code: Some(return_code),
            signal: None,
        }
    }

    pub fn signal(signal: impl Into<String>) -> Self {
        Self {
            stdout: String::new(),
            return_code: None,
            signal: Some(signal.into()),
        }
    }
}

#[derive(Debug)]
pub enum RunnerError {
    NotFound,
    Io(io::Error),
    OutputNotUtf8(std::string::FromUtf8Error),
    ShouldConvert(ShouldConvertError),
}

impl fmt::Display for RunnerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => formatter.write_str("cygpath was not found"),
            Self::Io(error) => error.fmt(formatter),
            Self::OutputNotUtf8(error) => error.fmt(formatter),
            Self::ShouldConvert(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for RunnerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotFound => None,
            Self::Io(error) => Some(error),
            Self::OutputNotUtf8(error) => Some(error),
            Self::ShouldConvert(error) => Some(error),
        }
    }
}

/// The source `TypeError` raised when membership is attempted on `None`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShouldConvertError;

impl fmt::Display for ShouldConvertError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("argument of type 'NoneType' is not iterable")
    }
}

impl std::error::Error for ShouldConvertError {}

pub trait CommandRunner {
    fn run(&self, msys_path: &str) -> Result<CommandResult, RunnerError>;
}

/// Production adapter. Arguments are passed directly to `Command`; no shell
/// command string is constructed.
#[derive(Clone, Copy, Debug, Default)]
pub struct CygpathCommand;

impl CommandRunner for CygpathCommand {
    fn run(&self, msys_path: &str) -> Result<CommandResult, RunnerError> {
        let output = Command::new("cygpath")
            .arg("-w")
            .arg(msys_path)
            .output()
            .map_err(|error| match error.kind() {
                io::ErrorKind::NotFound => RunnerError::NotFound,
                _ => RunnerError::Io(error),
            })?;
        let stdout = String::from_utf8(output.stdout).map_err(RunnerError::OutputNotUtf8)?;
        Ok(command_result_from_status(output.status, stdout))
    }
}

/// Preserve the platform's process status representation before formatting
/// Python's `CalledProcessError`. Windows exit codes are DWORDs and must not
/// pass through the signed `ExitStatus::code()` view.
pub fn command_result_from_status(
    status: std::process::ExitStatus,
    stdout: String,
) -> CommandResult {
    if status.success() {
        return CommandResult::success(stdout);
    }
    #[cfg(windows)]
    let return_code = status
        .code()
        // Windows exposes DWORD statuses through ExitStatus::code as a
        // signed i32 on this toolchain; the two casts preserve all 32 bits.
        .map(|value| (value as u32) as u64);
    #[cfg(not(windows))]
    let return_code = status.code().map(|value| value as u64);
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status).map(format_signal);
    #[cfg(not(unix))]
    let signal = None;
    CommandResult {
        stdout,
        return_code,
        signal,
    }
}

#[cfg(unix)]
pub fn format_signal(value: i32) -> String {
    let mut known = Vec::from([
        (libc::SIGHUP, "SIGHUP"),
        (libc::SIGINT, "SIGINT"),
        (libc::SIGQUIT, "SIGQUIT"),
        (libc::SIGILL, "SIGILL"),
        (libc::SIGTRAP, "SIGTRAP"),
        (libc::SIGABRT, "SIGABRT"),
        (libc::SIGBUS, "SIGBUS"),
        (libc::SIGFPE, "SIGFPE"),
        (libc::SIGKILL, "SIGKILL"),
        (libc::SIGUSR1, "SIGUSR1"),
        (libc::SIGSEGV, "SIGSEGV"),
        (libc::SIGUSR2, "SIGUSR2"),
        (libc::SIGPIPE, "SIGPIPE"),
        (libc::SIGALRM, "SIGALRM"),
        (libc::SIGTERM, "SIGTERM"),
        (libc::SIGCHLD, "SIGCHLD"),
        (libc::SIGCONT, "SIGCONT"),
        (libc::SIGSTOP, "SIGSTOP"),
        (libc::SIGTSTP, "SIGTSTP"),
        (libc::SIGTTIN, "SIGTTIN"),
        (libc::SIGTTOU, "SIGTTOU"),
        (libc::SIGURG, "SIGURG"),
        (libc::SIGXCPU, "SIGXCPU"),
        (libc::SIGXFSZ, "SIGXFSZ"),
        (libc::SIGVTALRM, "SIGVTALRM"),
        (libc::SIGPROF, "SIGPROF"),
        (libc::SIGWINCH, "SIGWINCH"),
        (libc::SIGIO, "SIGIO"),
        (libc::SIGSYS, "SIGSYS"),
    ]);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    known.extend([
        (libc::SIGSTKFLT, "SIGSTKFLT"),
        (libc::SIGPWR, "SIGPWR"),
        (libc::SIGRTMIN(), "SIGRTMIN"),
        (libc::SIGRTMAX(), "SIGRTMAX"),
    ]);
    #[cfg(target_os = "aix")]
    known.extend([
        (libc::SIGPWR, "SIGPWR"),
        (libc::SIGRTMIN, "SIGRTMIN"),
        (libc::SIGRTMAX, "SIGRTMAX"),
    ]);
    #[cfg(any(target_os = "solaris", target_os = "illumos"))]
    known.push((libc::SIGPWR, "SIGPWR"));
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos"
    ))]
    known.push((libc::SIGINFO, "SIGINFO"));
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "solaris",
        target_os = "illumos",
        target_os = "aix"
    ))]
    known.push((libc::SIGEMT, "SIGEMT"));

    match known.into_iter().find(|(number, _)| *number == value) {
        Some((_, name)) => format!("<Signals.{name}: {value}>"),
        None => format!("unknown signal {value}"),
    }
}

/// Python `str.strip()` includes U+001C..U+001F in addition to the Unicode
/// whitespace recognized by Rust.
fn trim_python_whitespace(value: &str) -> &str {
    let is_python_whitespace =
        |character: char| character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}');
    let start = value
        .char_indices()
        .find(|&(_, character)| !is_python_whitespace(character))
        .map_or(value.len(), |(index, _)| index);
    let end = value
        .char_indices()
        .rev()
        .find(|&(_, character)| !is_python_whitespace(character))
        .map_or(start, |(index, character)| index + character.len_utf8());
    &value[start..end]
}

fn called_process_error(path: &str, result: &CommandResult) -> String {
    let command = format!(
        "[{}, {}, {}]",
        python_repr("cygpath"),
        python_repr("-w"),
        python_repr(path)
    );
    if let Some(signal) = &result.signal {
        format!("Command {command} died with {signal}.")
    } else {
        format!(
            "Command {command} returned non-zero exit status {}.",
            result.return_code.unwrap_or(1)
        )
    }
}

pub fn msys_to_windows_path_with<R: CommandRunner, W: Write>(
    msys_path: &str,
    runner: &R,
    diagnostics: &mut W,
) -> Result<Option<String>, RunnerError> {
    match runner.run(msys_path) {
        Ok(result) if result.return_code == Some(0) && result.signal.is_none() => {
            Ok(Some(trim_python_whitespace(&result.stdout).to_owned()))
        }
        Ok(result) => {
            writeln!(
                diagnostics,
                "Error converting path: {}",
                called_process_error(msys_path, &result)
            )
            .map_err(RunnerError::Io)?;
            Ok(None)
        }
        Err(RunnerError::NotFound) => {
            writeln!(
                diagnostics,
                "Error: cygpath not found. Make sure it's in your PATH."
            )
            .map_err(RunnerError::Io)?;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

pub fn msys_to_windows_path(msys_path: &str) -> Option<String> {
    let mut stdout = io::stdout().lock();
    msys_to_windows_path_with(msys_path, &CygpathCommand, &mut stdout)
        .expect("cygpath invocation failed")
}

/// Python's `var in None` raises `TypeError`; the optional Rust representation
/// preserves that error instead of silently treating `None` as an empty list.
/// The CLI always supplies `Some`.
pub fn should_convert(var: &str, convert: Option<&[String]>) -> Result<bool, ShouldConvertError> {
    convert
        .ok_or(ShouldConvertError)
        .map(|values| values.iter().any(|value| value == var))
}

pub fn convert_environment<I, R, W>(
    environment: I,
    convert: &[String],
    runner: &R,
    output: &mut W,
) -> Result<(), RunnerError>
where
    I: IntoIterator<Item = (String, String)>,
    R: CommandRunner,
    W: Write,
{
    let mut converted_paths = Vec::new();
    for (variable, value) in environment {
        if value.is_empty()
            || !should_convert(&variable, Some(convert)).map_err(RunnerError::ShouldConvert)?
        {
            continue;
        }
        let converted = msys_to_windows_path_with(&value, runner, output)?;
        converted_paths.push((variable, converted));
    }
    for (index, (variable, converted)) in converted_paths.iter().enumerate() {
        if index != 0 {
            writeln!(output).map_err(RunnerError::Io)?;
        }
        let value = converted.as_deref().unwrap_or("None");
        write!(output, "export {variable}=\"{value}\"").map_err(RunnerError::Io)?;
    }
    writeln!(output).map_err(RunnerError::Io)?;
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arguments {
    pub convert: Vec<String>,
}

#[derive(Debug)]
pub enum ParseResult {
    Help,
    Arguments(Arguments),
}

fn usage(program: &str) -> String {
    format!(
        "usage: {program} [-h] --convert CONVERT [CONVERT ...]\n\nConvert MSYS paths in environment variables to Windows paths.\n\noptions:\n  -h, --help            show this help message and exit\n  --convert CONVERT [CONVERT ...]\n                        Space separated list of environment variables to\n                        convert. E.g: --convert env_var1 env_var2\n"
    )
}

fn usage_line(program: &str) -> String {
    format!("usage: {program} [-h] --convert CONVERT [CONVERT ...]\n")
}

pub fn argv0_basename(value: &str) -> String {
    Path::new(value)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(value)
        .to_owned()
}

pub fn parse_args<I, S>(arguments: I, program: &str) -> Result<ParseResult, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let arguments: Vec<String> = arguments.into_iter().map(Into::into).collect();
    let mut convert = None;
    let mut unknown = Vec::new();
    let mut options_enabled = true;
    let mut index = 0;
    while index < arguments.len() {
        let argument = &arguments[index];
        if options_enabled && argument == "--" {
            options_enabled = false;
            index += 1;
        } else if options_enabled && is_convert_option(argument) {
            let attached = argument.split_once('=').map(|(_, value)| value.to_owned());
            index += 1;
            let mut values = attached.into_iter().collect::<Vec<_>>();
            while index < arguments.len() {
                let next = &arguments[index];
                if next == "--" {
                    if values.is_empty() {
                        return Err(format!(
                            "{program}: error: argument --convert: expected at least one argument\n"
                        ));
                    }
                    options_enabled = false;
                    index += 1;
                    break;
                }
                if is_option_token(next) && !is_negative_number(next) {
                    break;
                }
                values.push(next.clone());
                index += 1;
            }
            if values.is_empty() {
                return Err(format!(
                    "{program}: error: argument --convert: expected at least one argument\n"
                ));
            }
            convert = Some(values);
        } else if options_enabled {
            if let Some(value) = help_option_value(argument) {
                return Err(format!(
                    "{program}: error: argument -h/--help: ignored explicit argument {}\n",
                    python_repr(&value)
                ));
            }
            if is_help_option(argument) {
                return Ok(ParseResult::Help);
            }
            unknown.push(argument.clone());
            index += 1;
        } else {
            unknown.push(argument.clone());
            index += 1;
        }
    }
    let Some(convert) = convert else {
        return Err(format!(
            "{program}: error: the following arguments are required: --convert\n"
        ));
    };
    if !unknown.is_empty() {
        return Err(format!(
            "{program}: error: unrecognized arguments: {}\n",
            unknown.join(" ")
        ));
    }
    Ok(ParseResult::Arguments(Arguments { convert }))
}

fn is_option_token(argument: &str) -> bool {
    argument.starts_with('-') && argument != "-"
}

fn is_negative_number(argument: &str) -> bool {
    let digits = |value: &str| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit());
    let Some(value) = argument.strip_prefix('-') else {
        return false;
    };
    if digits(value) {
        return true;
    }
    let Some((whole, fraction)) = value.split_once('.') else {
        return false;
    };
    (whole.is_empty() || digits(whole)) && digits(fraction)
}

fn is_convert_option(argument: &str) -> bool {
    let option = argument.split_once('=').map_or(argument, |(name, _)| name);
    option.starts_with("--") && "--convert".starts_with(option) && option.len() >= 3
}

fn is_help_option(argument: &str) -> bool {
    let option = argument.split_once('=').map_or(argument, |(name, _)| name);
    option == "-h"
        || (option.starts_with("--") && "--help".starts_with(option) && option.len() >= 3)
}

fn help_option_value(argument: &str) -> Option<String> {
    if argument.starts_with("-h") && argument != "-h" {
        return Some(argument[2..].to_owned());
    }
    let (option, value) = argument.split_once('=')?;
    if is_help_option(option) {
        Some(value.to_owned())
    } else {
        None
    }
}

pub fn run_with<I, R, W, E>(
    arguments: I,
    program: &str,
    environment: impl IntoIterator<Item = (String, String)>,
    runner: &R,
    output: &mut W,
    errors: &mut E,
) -> Result<i32, RunnerError>
where
    I: IntoIterator<Item = String>,
    R: CommandRunner,
    W: Write,
    E: Write,
{
    match parse_args(arguments, program) {
        Ok(ParseResult::Help) => {
            write!(output, "{}", usage(program)).map_err(RunnerError::Io)?;
            Ok(0)
        }
        Ok(ParseResult::Arguments(arguments)) => {
            convert_environment(environment, &arguments.convert, runner, output)?;
            Ok(0)
        }
        Err(error) => {
            write!(errors, "{}{}", usage_line(program), error).map_err(RunnerError::Io)?;
            Ok(2)
        }
    }
}

#[cfg(not(test))]
fn main() {
    let mut output = io::stdout().lock();
    let mut errors = io::stderr().lock();
    let program = argv0_basename(
        &env::args()
            .next()
            .unwrap_or_else(|| "convert_msys_paths_to_win_paths".to_owned()),
    );
    let result = run_with(
        env::args().skip(1),
        &program,
        env::vars(),
        &CygpathCommand,
        &mut output,
        &mut errors,
    );
    match result {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            let _ = writeln!(io::stderr(), "{error}");
            std::process::exit(1);
        }
    }
}
