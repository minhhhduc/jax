// Copyright 2023 The JAX Authors.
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

//! Rust host-logging equivalent of JAX's `logging_config` module.
//!
//! The logger registry, handler attachment, level filtering, debug-module
//! toggles, and formatter are implemented here without a Python runtime. The
//! C++/Abseil level setter remains an explicit provider boundary because the
//! upstream checkout exposes it only through the nanobind `jaxlib.utils`
//! extension; a native adapter can be installed with
//! [`set_cpp_min_log_level_provider`].

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Write};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Python logging levels used by JAX.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum LogLevel {
    NotSet = 0,
    Debug = 10,
    Info = 20,
    Warning = 30,
    Error = 40,
    Critical = 50,
}

impl LogLevel {
    /// Parses the exact names accepted by Python's `logging` module here.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "CRITICAL" => Self::Critical,
            "FATAL" => Self::Critical,
            "ERROR" => Self::Error,
            "WARN" | "WARNING" => Self::Warning,
            "INFO" => Self::Info,
            "DEBUG" => Self::Debug,
            "NOTSET" => Self::NotSet,
            _ => return None,
        })
    }

    /// Returns Python's canonical level name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Critical => "CRITICAL",
            Self::Error => "ERROR",
            Self::Warning => "WARNING",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
            Self::NotSet => "NOTSET",
        }
    }
}

/// A log record delivered to a configured handler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogRecord {
    pub level: LogLevel,
    pub logger_name: String,
    pub line: u32,
    pub message: String,
    pub timestamp: SystemTime,
}

/// Host handler callback. Handlers are deduplicated by callback identity, as
/// Python's `Logger.addHandler` is for the same handler object.
pub type LogHandler = Arc<dyn Fn(&LogRecord) + Send + Sync + 'static>;

/// Native provider for `utils.absl_set_min_log_level`.
pub type CppMinLogLevelProvider = Arc<dyn Fn(i32) -> Result<(), String> + Send + Sync + 'static>;

/// Configuration failures. `NativeProviderUnavailable` is intentionally
/// explicit: no Python bridge or fake native success is used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoggingConfigError {
    InvalidLevel(String),
    NativeProviderUnavailable { level: i32 },
    NativeProvider(String),
}

impl fmt::Display for LoggingConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLevel(level) => write!(
                formatter,
                "Attempting to set log level \"{level}\" which isn't one of the supported: ['CRITICAL', 'FATAL', 'ERROR', 'WARN', 'WARNING', 'INFO', 'DEBUG']."
            ),
            Self::NativeProviderUnavailable { level } => write!(
                formatter,
                "native C++ logging provider is unavailable for level {level}"
            ),
            Self::NativeProvider(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for LoggingConfigError {}

#[derive(Clone)]
struct HandlerEntry {
    handler: LogHandler,
    minimum_level: LogLevel,
    debug_filter: bool,
}

struct LoggerState {
    level: LogLevel,
    handlers: Vec<HandlerEntry>,
}

#[derive(Clone)]
struct DebugEntry {
    logger_name: String,
    previous_level: LogLevel,
}

struct Registry {
    loggers: HashMap<String, LoggerState>,
    logging_level_set: HashMap<String, LogLevel>,
    debug_enabled_loggers: Vec<DebugEntry>,
}

impl Registry {
    fn new() -> Self {
        Self {
            loggers: HashMap::new(),
            logging_level_set: HashMap::new(),
            debug_enabled_loggers: Vec::new(),
        }
    }

    fn logger_mut(&mut self, name: &str) -> &mut LoggerState {
        self.loggers
            .entry(name.to_owned())
            .or_insert_with(|| LoggerState {
                level: LogLevel::NotSet,
                handlers: Vec::new(),
            })
    }

    fn logger_level(&self, name: &str) -> LogLevel {
        self.loggers
            .get(name)
            .map_or(LogLevel::NotSet, |logger| logger.level)
    }
}

static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
static CPP_PROVIDER: OnceLock<Mutex<Option<CppMinLogLevelProvider>>> = OnceLock::new();
static OUTPUT_SINK: OnceLock<Mutex<Option<LogHandler>>> = OnceLock::new();
static DEFAULT_HANDLER: OnceLock<LogHandler> = OnceLock::new();
static DEBUG_HANDLER: OnceLock<LogHandler> = OnceLock::new();

fn registry() -> &'static Mutex<Registry> {
    REGISTRY.get_or_init(|| Mutex::new(Registry::new()))
}

fn cpp_provider() -> &'static Mutex<Option<CppMinLogLevelProvider>> {
    CPP_PROVIDER.get_or_init(|| Mutex::new(None))
}

fn output_sink() -> &'static Mutex<Option<LogHandler>> {
    OUTPUT_SINK.get_or_init(|| Mutex::new(None))
}

fn emit_stderr(record: &LogRecord) {
    let sink = output_sink()
        .lock()
        .expect("logging output sink poisoned")
        .clone();
    if let Some(sink) = sink {
        sink(record);
        return;
    }
    let mut stderr = io::stderr().lock();
    let _ = writeln!(stderr, "{}", format_record(record));
}

fn default_handler() -> LogHandler {
    DEFAULT_HANDLER
        .get_or_init(|| Arc::new(emit_stderr))
        .clone()
}

fn debug_handler() -> LogHandler {
    DEBUG_HANDLER.get_or_init(|| Arc::new(emit_stderr)).clone()
}

fn attach_handler(
    logger: &mut LoggerState,
    handler: LogHandler,
    minimum_level: LogLevel,
    debug_filter: bool,
) {
    if logger
        .handlers
        .iter()
        .any(|entry| Arc::ptr_eq(&entry.handler, &handler))
    {
        return;
    }
    logger.handlers.push(HandlerEntry {
        handler,
        minimum_level,
        debug_filter,
    });
}

fn remove_handler(logger: &mut LoggerState, handler: &LogHandler) {
    logger
        .handlers
        .retain(|entry| !Arc::ptr_eq(&entry.handler, handler));
}

fn effective_level(registry: &Registry, logger_name: &str) -> LogLevel {
    let mut name = logger_name;
    loop {
        if let Some(logger) = registry.loggers.get(name)
            && logger.level != LogLevel::NotSet
        {
            return logger.level;
        }
        let Some(separator) = name.rfind('.') else {
            return LogLevel::Warning;
        };
        name = &name[..separator];
    }
}

fn jax_logger_level(registry: &Registry) -> LogLevel {
    registry.logger_level("jax")
}

/// Installs or clears the native C++ logging provider.
pub fn set_cpp_min_log_level_provider(provider: Option<CppMinLogLevelProvider>) {
    *cpp_provider()
        .lock()
        .expect("native logging provider poisoned") = provider;
}

/// Replaces the stderr sink used by the built-in handlers.
///
/// This is an integration seam for a host logger and tests. Passing `None`
/// restores the source-compatible stderr delivery.
pub fn set_output_sink(sink: Option<LogHandler>) {
    *output_sink().lock().expect("logging output sink poisoned") = sink;
}

/// Applies the source's TensorFlow/Abseil minimum-level mapping.
pub fn _set_cpp_min_log_level(logging_level: Option<&str>) -> Result<(), LoggingConfigError> {
    let Some(logging_level) = logging_level else {
        return Ok(());
    };
    if logging_level == "NOTSET" {
        return Ok(());
    }
    let level = match logging_level {
        "CRITICAL" | "FATAL" => 3,
        "ERROR" => 2,
        "WARN" | "WARNING" => 1,
        "INFO" | "DEBUG" => 0,
        _ => return Err(LoggingConfigError::InvalidLevel(logging_level.to_owned())),
    };
    let provider = cpp_provider()
        .lock()
        .expect("native logging provider poisoned")
        .clone()
        .ok_or(LoggingConfigError::NativeProviderUnavailable { level })?;
    provider(level).map_err(LoggingConfigError::NativeProvider)
}

/// Updates the `jax` and `jaxlib` logger levels and shared stderr handler.
pub fn update_logging_level_global(logging_level: Option<&str>) -> Result<(), LoggingConfigError> {
    let mut state = registry().lock().expect("logging registry poisoned");
    let default = default_handler();
    let previous = std::mem::take(&mut state.logging_level_set);
    for (logger_name, level) in previous {
        let logger = state.logger_mut(&logger_name);
        remove_handler(logger, &default);
        logger.level = level;
    }
    drop(state);

    _set_cpp_min_log_level(logging_level)?;
    let Some(logging_level) = logging_level else {
        return Ok(());
    };
    let level = LogLevel::from_name(logging_level)
        .ok_or_else(|| LoggingConfigError::InvalidLevel(logging_level.to_owned()))?;

    let mut state = registry().lock().expect("logging registry poisoned");
    for logger_name in ["jax", "jaxlib"] {
        let logger = state.logger_mut(logger_name);
        logger.level = level;
        if level != LogLevel::NotSet {
            // Python's StreamHandler keeps NOTSET as its own threshold; the
            // logger level performs the normal filtering before propagation.
            attach_handler(logger, default.clone(), LogLevel::NotSet, false);
        }
        let stored_level = logger.level;
        state
            .logging_level_set
            .insert(logger_name.to_owned(), stored_level);
    }
    Ok(())
}

/// Enables debug output for one logger name.
pub fn enable_debug_logging(logger_name: &str) {
    let mut state = registry().lock().expect("logging registry poisoned");
    let previous_level = state.logger_level(logger_name);
    let logger = state.logger_mut(logger_name);
    attach_handler(logger, debug_handler(), LogLevel::Debug, true);
    logger.level = LogLevel::Debug;
    state.debug_enabled_loggers.push(DebugEntry {
        logger_name: logger_name.to_owned(),
        previous_level,
    });
}

/// Disables all logger-specific debug handlers and restores saved levels.
pub fn disable_all_debug_logging() {
    let entries = {
        let mut state = registry().lock().expect("logging registry poisoned");
        std::mem::take(&mut state.debug_enabled_loggers)
    };
    let debug = debug_handler();
    let mut state = registry().lock().expect("logging registry poisoned");
    for entry in entries {
        let logger = state.logger_mut(&entry.logger_name);
        remove_handler(logger, &debug);
        logger.level = entry.previous_level;
    }
}

/// Updates the comma-separated debug logger list.
pub fn update_debug_log_modules(module_names_str: Option<&str>) {
    disable_all_debug_logging();
    let Some(module_names_str) = module_names_str else {
        return;
    };
    if module_names_str.is_empty() {
        return;
    }
    for module_name in module_names_str.split(',') {
        enable_debug_logging(module_name);
    }
}

/// Emits a record through the logger hierarchy and returns handler deliveries.
pub fn emit_log(logger_name: &str, level: LogLevel, line: u32, message: &str) -> usize {
    let state = registry().lock().expect("logging registry poisoned");
    if level < effective_level(&state, logger_name) {
        return 0;
    }
    let record = LogRecord {
        level,
        logger_name: logger_name.to_owned(),
        line,
        message: message.to_owned(),
        timestamp: SystemTime::now(),
    };
    let root_level = jax_logger_level(&state);
    let mut handlers = Vec::new();
    let mut name = logger_name;
    loop {
        if let Some(logger) = state.loggers.get(name) {
            for entry in &logger.handlers {
                if level >= entry.minimum_level
                    && (!entry.debug_filter || root_level > LogLevel::Debug)
                {
                    handlers.push(entry.handler.clone());
                }
            }
        }
        let Some(separator) = name.rfind('.') else {
            break;
        };
        name = &name[..separator];
    }
    if handlers.is_empty() && level >= LogLevel::Warning {
        drop(state);
        // Python logging's lastResort handler keeps WARNING-and-above
        // diagnostics visible when no configured handler exists.
        emit_stderr(&record);
        return 1;
    }
    drop(state);
    for handler in &handlers {
        handler(&record);
    }
    handlers.len()
}

/// Formats a record with the upstream formatter's field order.
pub fn format_record(record: &LogRecord) -> String {
    let date = utc_date_time(record.timestamp);
    format!(
        "{}:{}:{}:{}: {}",
        record.level.name(),
        date,
        record.logger_name,
        record.line,
        record.message
    )
}

fn utc_date_time(timestamp: SystemTime) -> String {
    let duration = timestamp.duration_since(UNIX_EPOCH).unwrap_or_default();
    let seconds = duration.as_secs();
    let days = (seconds / 86_400) as i64;
    let day_seconds = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02},{millis:03}",
        hour = day_seconds / 3_600,
        minute = (day_seconds % 3_600) / 60,
        second = day_seconds % 60,
        millis = duration.subsec_millis(),
    )
}

fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
}

/// Returns the configured level of a logger, or `NOTSET` if it has not been
/// materialized yet.
pub fn logger_level(logger_name: &str) -> LogLevel {
    registry()
        .lock()
        .expect("logging registry poisoned")
        .logger_level(logger_name)
}

/// Returns the number of handlers attached directly to a logger.
pub fn logger_handler_count(logger_name: &str) -> usize {
    registry()
        .lock()
        .expect("logging registry poisoned")
        .loggers
        .get(logger_name)
        .map_or(0, |logger| logger.handlers.len())
}

/// Returns debug logger names in their source insertion order.
pub fn debug_log_modules() -> Vec<String> {
    registry()
        .lock()
        .expect("logging registry poisoned")
        .debug_enabled_loggers
        .iter()
        .map(|entry| entry.logger_name.clone())
        .collect()
}

#[macro_export]
macro_rules! update_logging_level_global {
    ($level:expr $(,)?) => {{ $crate::_src::logging_config::update_logging_level_global($level) }};
}

#[macro_export]
macro_rules! update_debug_log_modules {
    ($modules:expr $(,)?) => {{ $crate::_src::logging_config::update_debug_log_modules($modules) }};
}

#[macro_export]
macro_rules! emit_log {
    ($logger:expr, $level:expr, $line:expr, $message:expr $(,)?) => {{ $crate::_src::logging_config::emit_log($logger, $level, $line, $message) }};
}
