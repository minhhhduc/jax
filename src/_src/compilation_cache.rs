//! Port of `jax/_src/compilation_cache.py` (in-memory/filesystem cache state).

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::_src::compilation_cache_interface::CacheInterface;

/// Simple thread-safe in-memory [`CacheInterface`] implementation.
#[derive(Default)]
pub struct MemoryCache {
    entries: Mutex<HashMap<String, Vec<u8>>>,
}

impl MemoryCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl CacheInterface for MemoryCache {
    type Error = &'static str;

    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Self::Error> {
        Ok(self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned())
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<(), Self::Error> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.to_owned(), value.to_vec());
        Ok(())
    }
}

static CACHE_INITIALIZED: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));

pub fn is_initialized() -> bool {
    *CACHE_INITIALIZED.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn set_initialized(val: bool) {
    *CACHE_INITIALIZED.lock().unwrap_or_else(|e| e.into_inner()) = val;
}
