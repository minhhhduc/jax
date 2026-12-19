//! Port of `jax/_src/error_check.py` (runtime error-code registry).

use std::sync::{LazyLock, Mutex};

/// Default error code meaning no error occurred (`u32::MAX`).
pub const NO_ERROR: u32 = u32::MAX;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaxValueError {
    pub code: u32,
    pub message: String,
    pub traceback: String,
}

static ERROR_LIST: LazyLock<Mutex<Vec<(String, String)>>> = LazyLock::new(|| Mutex::new(Vec::new()));

pub fn register_error(message: impl Into<String>, traceback: impl Into<String>) -> u32 {
    let mut guard = ERROR_LIST.lock().unwrap_or_else(|e| e.into_inner());
    let code = guard.len() as u32;
    guard.push((message.into(), traceback.into()));
    code
}

pub fn clear_error_list() {
    ERROR_LIST.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

pub fn check_error_code(code: u32) -> Result<(), JaxValueError> {
    if code == NO_ERROR {
        return Ok(());
    }
    let guard = ERROR_LIST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((msg, tb)) = guard.get(code as usize) {
        Err(JaxValueError {
            code,
            message: msg.clone(),
            traceback: tb.clone(),
        })
    } else {
        Err(JaxValueError {
            code,
            message: "An unknown error occurred during execution of an AOT-imported function."
                .to_owned(),
            traceback: "Traceback not available for corrupted error codes.".to_owned(),
        })
    }
}
