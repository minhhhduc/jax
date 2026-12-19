//! Port of `jax/_src/ffi.py` (XLA FFI call descriptors and target registry).

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfiCallOptions {
    pub target_name: String,
    pub has_side_effect: bool,
    pub vmap_method: Option<String>,
}

impl FfiCallOptions {
    pub fn new(target_name: impl Into<String>) -> Self {
        Self {
            target_name: target_name.into(),
            has_side_effect: false,
            vmap_method: None,
        }
    }
}

static REGISTERED_TARGETS: LazyLock<Mutex<HashMap<String, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn register_ffi_target(name: impl Into<String>, platform: impl Into<String>) {
    REGISTERED_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.into(), platform.into());
}

pub fn lookup_ffi_target(name: &str) -> Option<String> {
    REGISTERED_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)
        .cloned()
}
