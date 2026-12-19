//! Port of `jax/_src/checkify.py` (functional error categories and state).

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
}
