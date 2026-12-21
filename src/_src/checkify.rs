//! Port of `jax/_src/checkify.py` (functional error categories and state).
#![allow(non_upper_case_globals)]

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCategory {
    Index,
    Div,
    NaN,
    UserChecks,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckifyError {
    pub failed: bool,
    pub code: i32,
    pub category: Option<ErrorCategory>,
    pub message: Option<String>,
}

/// Public error value returned by the bounded checkify frontend.
pub type Error = CheckifyError;

/// Runtime error raised by `check` and `check_error`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaxRuntimeError {
    pub message: String,
}

impl fmt::Display for JaxRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for JaxRuntimeError {}

pub const user_checks: &[ErrorCategory] = &[ErrorCategory::UserChecks];
pub const nan_checks: &[ErrorCategory] = &[ErrorCategory::NaN];
pub const index_checks: &[ErrorCategory] = &[ErrorCategory::Index];
pub const div_checks: &[ErrorCategory] = &[ErrorCategory::Div];
pub const float_checks: &[ErrorCategory] = &[ErrorCategory::NaN, ErrorCategory::Div];
pub const automatic_checks: &[ErrorCategory] = &[
    ErrorCategory::NaN,
    ErrorCategory::Div,
    ErrorCategory::Index,
];
pub const all_checks: &[ErrorCategory] = &[
    ErrorCategory::NaN,
    ErrorCategory::Div,
    ErrorCategory::Index,
    ErrorCategory::UserChecks,
];

impl CheckifyError {
    pub fn ok() -> Self {
        Self {
            failed: false,
            code: 0,
            category: None,
            message: None,
        }
    }

    pub fn fail(code: i32, category: ErrorCategory, message: impl Into<String>) -> Self {
        Self {
            failed: true,
            code,
            category: Some(category),
            message: Some(message.into()),
        }
    }

    pub fn throw(&self) -> Result<(), String> {
        if self.failed {
            Err(self
                .message
                .clone()
                .unwrap_or_else(|| format!("checkify error code {}", self.code)))
        } else {
            Ok(())
        }
    }

    pub fn get(&self) -> Option<&str> {
        self.message.as_deref()
    }
}

pub fn check(pred: bool, message: impl Into<String>) -> Result<(), JaxRuntimeError> {
    if pred {
        Ok(())
    } else {
        Err(JaxRuntimeError {
            message: format!("{} (`check` failed)", message.into()),
        })
    }
}

pub fn debug_check(pred: bool, message: impl Into<String>) -> Result<(), JaxRuntimeError> {
    check(pred, message)
}

pub fn check_error(error: &Error) -> Result<(), JaxRuntimeError> {
    error.throw().map_err(|message| JaxRuntimeError { message })
}

/// Wrap a host callable with the source checkify result seam.
pub fn checkify<F, T>(f: F) -> impl FnOnce() -> (Error, T)
where
    F: FnOnce() -> T,
{
    move || (Error::ok(), f())
}
