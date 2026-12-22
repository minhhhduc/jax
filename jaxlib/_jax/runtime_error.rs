//! Rust contract for the native `jaxlib._jax.JaxRuntimeError` type.

use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JaxRuntimeError {
    message: String,
    code: i32,
}

impl JaxRuntimeError {
    pub fn new(message: impl Into<String>, code: i32) -> Self {
        Self {
            message: message.into(),
            code,
        }
    }

    pub fn error_code(&self) -> i32 {
        self.code
    }
    pub fn error_message(&self) -> &str {
        &self.message
    }

    pub fn error_code_string(&self) -> &'static str {
        match self.code {
            0 => "OK",
            2 => "UNKNOWN",
            3 => "INVALID_ARGUMENT",
            9 => "FAILED_PRECONDITION",
            _ => "UNKNOWN",
        }
    }
}

impl fmt::Display for JaxRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for JaxRuntimeError {}
