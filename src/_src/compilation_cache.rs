//! Port of `jax/_src/compilation_cache.py` (in-memory/filesystem cache state).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use crate::_src::compilation_cache_interface::CacheInterface;
use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const TIME_BYTES: usize = 4;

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
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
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
static CACHE_DIR: LazyLock<Mutex<Option<PathBuf>>> = LazyLock::new(|| Mutex::new(None));

pub fn is_initialized() -> bool {
    *CACHE_INITIALIZED.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn set_initialized(val: bool) {
    *CACHE_INITIALIZED.lock().unwrap_or_else(|e| e.into_inner()) = val;
}

/// Set the persistent compilation-cache directory used by later cache setup.
pub fn set_cache_dir(path: impl Into<PathBuf>) {
    *CACHE_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.into());
    set_initialized(false);
}

/// Return the configured persistent compilation-cache directory.
pub fn cache_dir() -> Option<PathBuf> {
    CACHE_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Reset runtime cache state without discarding the configured directory.
pub fn reset_cache() {
    set_initialized(false);
}

pub fn combine_executable_and_time(serialized_executable: &[u8], compile_time: u32) -> Vec<u8> {
    compile_time
        .to_be_bytes()
        .into_iter()
        .chain(serialized_executable.iter().copied())
        .collect()
}

pub fn extract_executable_and_time(
    executable_and_time: &[u8],
) -> Result<(Vec<u8>, u32), CoreIrError> {
    if executable_and_time.len() < TIME_BYTES {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("cache entry must contain at least {TIME_BYTES} bytes"),
        )));
    }
    let mut time = [0u8; TIME_BYTES];
    time.copy_from_slice(&executable_and_time[..TIME_BYTES]);
    Ok((executable_and_time[TIME_BYTES..].to_vec(), u32::from_be_bytes(time)))
}
