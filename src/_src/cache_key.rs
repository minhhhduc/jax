//! Port of `jax/_src/cache_key.py` (compilation cache key flag prefixes and hashing).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex};

static EXTRA_FLAG_PREFIXES: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));

pub fn add_flag_prefixes<I, S>(prefixes: I)
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut guard = EXTRA_FLAG_PREFIXES.lock().unwrap_or_else(|e| e.into_inner());
    guard.extend(prefixes.into_iter().map(Into::into));
}

pub fn clear_flag_prefixes() {
    EXTRA_FLAG_PREFIXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

pub fn get_flag_prefixes() -> Vec<String> {
    EXTRA_FLAG_PREFIXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Deterministic hex cache key combining module text, target descriptor, and custom hook string.
pub fn compute_cache_key(module_text: &str, device_kind: &str, custom_hook: &str) -> String {
    let mut hasher = DefaultHasher::new();
    module_text.hash(&mut hasher);
    device_kind.hash(&mut hasher);
    custom_hook.hash(&mut hasher);
    for prefix in get_flag_prefixes() {
        prefix.hash(&mut hasher);
    }
    format!("{:016x}", hasher.finish())
}
