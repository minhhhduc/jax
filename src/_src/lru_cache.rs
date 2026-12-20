// Copyright 2024 The JAX Authors.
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

//! Local bounded compilation cache with source-compatible on-disk entries.
//!
//! The optional `etils[epath]` cloud provider is not represented by the
//! current Rust path slice, so non-local URI paths are rejected explicitly.
//! Local entries use `<key>-cache`, optional `<key>-atime`, and `.lockfile` in
//! the same directory as the upstream cache.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use num_bigint::{BigInt, Sign};

use super::compilation_cache_interface::CacheInterface;
use super::deprecations;
use super::logging_config;

/// Suffix used for cache payload files.
pub const CACHE_SUFFIX: &str = "-cache";
/// Suffix used for optional little-endian access-time files.
pub const ATIME_SUFFIX: &str = "-atime";

/// Warning callback for oversized values.
///
/// The source calls Python's warnings subsystem and continues successfully.
/// This callback is an adapter seam for the coordinator's shared warning
/// provider; no local stderr or second global warning policy is invented here.
pub type WarningSink = Arc<dyn Fn(&str) + Send + Sync + 'static>;

/// Errors returned by local cache operations.
#[derive(Debug, PartialEq, Eq)]
pub enum LruCacheError {
    /// A cache key was empty.
    EmptyKey,
    /// A nonlocal URI requires the untranslated cloud path provider.
    CloudPathUnsupported(String),
    /// A filesystem operation failed.
    Io(String),
    /// The lock could not be acquired before the configured deadline.
    LockTimeout {
        path: PathBuf,
        timeout_secs: Option<String>,
    },
    /// The system clock could not produce an 8-byte nanosecond timestamp.
    ClockUnavailable,
    /// The shared warning provider promoted a warning to an error.
    Warning(String),
}

impl fmt::Display for LruCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyKey => formatter.write_str("key cannot be empty"),
            Self::CloudPathUnsupported(path) => write!(
                formatter,
                "Please install the `etils[epath]` package to specify a cache directory on a non-local filesystem: {path}"
            ),
            Self::Io(message) => formatter.write_str(message),
            Self::LockTimeout { path, timeout_secs } => write!(
                formatter,
                "timed out acquiring cache lock {} after {} seconds",
                path.display(),
                timeout_secs.as_deref().unwrap_or("an unlimited timeout")
            ),
            Self::ClockUnavailable => formatter.write_str("cache clock unavailable"),
            Self::Warning(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for LruCacheError {}

impl From<io::Error> for LruCacheError {
    fn from(error: io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// Bounded cache with least-recently-used eviction.
pub struct LruCache {
    /// Local cache directory retained as the source `_path` metadata.
    pub path: PathBuf,
    /// Whether size-based eviction and access-time files are enabled.
    pub eviction_enabled: bool,
    /// Maximum payload bytes, or `-1` for an unbounded cache.
    pub max_size: BigInt,
    /// Lock acquisition timeout; `None` waits indefinitely.
    pub lock_timeout_secs: Option<f64>,
    lock_path: PathBuf,
    lock_file: Option<File>,
    warning_sink: Option<WarningSink>,
}

impl LruCache {
    /// Creates a local cache directory and, when bounded, its lock provider.
    pub fn new(
        path: impl AsRef<Path>,
        max_size: BigInt,
        lock_timeout_secs: Option<f64>,
    ) -> Result<Self, LruCacheError> {
        let requested = path.as_ref().to_string_lossy().into_owned();
        if !is_local_filesystem(&requested) {
            return Err(LruCacheError::CloudPathUnsupported(requested));
        }
        let path = normalize_local_path(path.as_ref());
        fs::create_dir_all(&path)?;
        let eviction_enabled = max_size != BigInt::from(-1_i8);
        let lock_path = path.join(".lockfile");
        let lock_file = if eviction_enabled {
            Some(
                File::options()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(&lock_path)?,
            )
        } else {
            None
        };
        Ok(Self {
            path,
            eviction_enabled,
            max_size,
            lock_timeout_secs,
            lock_path,
            lock_file,
            warning_sink: None,
        })
    }

    /// Installs the shared warning-provider adapter for this cache instance.
    pub fn with_warning_sink(mut self, warning_sink: WarningSink) -> Self {
        self.warning_sink = Some(warning_sink);
        self
    }

    /// Retrieves a value, updating its atime when eviction is enabled.
    pub fn get(&self, key: &str) -> Result<Option<Vec<u8>>, LruCacheError> {
        validate_key(key)?;
        self.with_lock(|| {
            let cache_path = self.cache_path(key);
            if !cache_path.exists() {
                emit_debug(format!(
                    "Cache miss for key: {}",
                    deprecations::python_repr(key)
                ));
                return Ok(None);
            }
            emit_debug(format!(
                "Cache hit for key: {}",
                deprecations::python_repr(key)
            ));
            let value = fs::read(cache_path)?;
            if self.eviction_enabled {
                self.write_atime(key)?;
            }
            Ok(Some(value))
        })
    }

    /// Adds a value unless the key already exists.
    pub fn put(&self, key: &str, value: &[u8]) -> Result<(), LruCacheError> {
        validate_key(key)?;
        let value_size = BigInt::from(value.len());
        if self.eviction_enabled && value_size > self.max_size {
            let message = format!(
                "Cache value for key {} of size {} bytes exceeds the maximum cache size of {} bytes",
                deprecations::python_repr(key),
                value.len(),
                self.max_size
            );
            if let Some(sink) = &self.warning_sink {
                sink(&message);
            } else {
                deprecations::warn_with_category(&message, "UserWarning", 1_i8)
                    .map_err(|error| LruCacheError::Warning(error.to_string()))?;
            }
            return Ok(());
        }

        self.with_lock(|| {
            let cache_path = self.cache_path(key);
            if cache_path.exists() {
                return Ok(());
            }
            self.evict_if_needed(&value_size)?;
            fs::write(cache_path, value)?;
            if self.eviction_enabled {
                self.write_atime(key)?;
            }
            Ok(())
        })
    }

    fn cache_path(&self, key: &str) -> PathBuf {
        self.path.join(format!("{key}{CACHE_SUFFIX}"))
    }

    fn atime_path(&self, key: &str) -> PathBuf {
        self.path.join(format!("{key}{ATIME_SUFFIX}"))
    }

    fn write_atime(&self, key: &str) -> Result<(), LruCacheError> {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| LruCacheError::ClockUnavailable)?
            .as_nanos();
        let timestamp = u64::try_from(timestamp).map_err(|_| LruCacheError::ClockUnavailable)?;
        fs::write(self.atime_path(key), timestamp.to_le_bytes())?;
        Ok(())
    }

    fn evict_if_needed(&self, additional_size: &BigInt) -> Result<(), LruCacheError> {
        if !self.eviction_enabled {
            return Ok(());
        }
        let mut heap = BinaryHeap::<Reverse<(BigInt, String, u64)>>::new();
        let mut directory_size = BigInt::from(0_u8);
        for entry in fs::read_dir(&self.path)? {
            let entry = entry?;
            let file_name = entry.file_name();
            let file_name = file_name.to_string_lossy();
            let Some(key) = file_name.strip_suffix(CACHE_SUFFIX) else {
                continue;
            };
            // Match Python's os.stat(cache_path): follow a cache-entry
            // symlink and account for its target bytes.
            let file_size = fs::metadata(entry.path())?.len();
            let atime_path = self.atime_path(key);
            let atime = if atime_path.exists() {
                let bytes = fs::read(atime_path)?;
                BigInt::from_bytes_le(Sign::Plus, &bytes)
            } else {
                BigInt::from(0_u8)
            };
            directory_size += BigInt::from(file_size);
            heap.push(Reverse((atime, key.to_owned(), file_size)));
        }

        let target_size = &self.max_size - additional_size;
        while directory_size > target_size {
            let Some(Reverse((_atime, key, file_size))) = heap.pop() else {
                break;
            };
            emit_debug(format!(
                "Evicting cache entry {}: file size {} bytes, target cache size {} bytes",
                deprecations::python_repr(&key),
                file_size,
                target_size
            ));
            fs::remove_file(self.cache_path(&key))?;
            let atime_path = self.atime_path(&key);
            if atime_path.exists() {
                fs::remove_file(atime_path)?;
            }
            directory_size -= BigInt::from(file_size);
        }
        Ok(())
    }

    fn acquire_lock(&self) -> Result<LockGuard<'_>, LruCacheError> {
        let Some(lock_file) = self.lock_file.as_ref() else {
            return Ok(LockGuard::unlocked());
        };
        let started = Instant::now();
        loop {
            match lock_file.try_lock() {
                Ok(()) => return Ok(LockGuard::locked(lock_file)),
                Err(std::fs::TryLockError::WouldBlock) => {
                    if lock_timed_out(self.lock_timeout_secs, started) {
                        return Err(LruCacheError::LockTimeout {
                            path: self.lock_path.clone(),
                            timeout_secs: self.lock_timeout_secs.map(|seconds| seconds.to_string()),
                        });
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
            }
        }
    }

    fn with_lock<T, F>(&self, operation: F) -> Result<T, LruCacheError>
    where
        F: FnOnce() -> Result<T, LruCacheError>,
    {
        let lock = self.acquire_lock()?;
        let result = operation();
        // Python's `finally: lock.release()` can replace a body exception with
        // a release exception. Preserve that precedence on normal returns;
        // `Drop` remains the panic/unwind fallback.
        let release = lock.release();
        match release {
            Err(error) => Err(error),
            Ok(()) => result,
        }
    }
}

fn emit_debug(message: impl std::fmt::Display) {
    let message = message.to_string();
    logging_config::emit_log(
        "jax._src.lru_cache",
        logging_config::LogLevel::Debug,
        line!(),
        &message,
    );
}

impl CacheInterface for LruCache {
    type Error = LruCacheError;

    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Self::Error> {
        LruCache::get(self, key)
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<(), Self::Error> {
        LruCache::put(self, key, value)
    }
}

struct LockGuard<'a> {
    file: Option<&'a File>,
}

impl<'a> LockGuard<'a> {
    fn locked(file: &'a File) -> Self {
        Self { file: Some(file) }
    }

    fn unlocked() -> Self {
        Self { file: None }
    }

    fn release(mut self) -> Result<(), LruCacheError> {
        let Some(file) = self.file.take() else {
            return Ok(());
        };
        file.unlock().map_err(Into::into)
    }
}

impl Drop for LockGuard<'_> {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            let _ = file.unlock();
        }
    }
}

fn lock_timed_out(timeout_secs: Option<f64>, started: Instant) -> bool {
    let Some(timeout_secs) = timeout_secs else {
        return false;
    };
    if !timeout_secs.is_finite() || timeout_secs < 0.0 {
        return false;
    }
    started.elapsed().as_secs_f64() >= timeout_secs
}

fn validate_key(key: &str) -> Result<(), LruCacheError> {
    if key.is_empty() {
        Err(LruCacheError::EmptyKey)
    } else {
        Ok(())
    }
}

fn is_local_filesystem(path: &str) -> bool {
    path.starts_with("file://") || !path.contains("://")
}

fn normalize_local_path(path: &Path) -> PathBuf {
    let path_string = path.to_string_lossy();
    let Some(local_path) = path_string.strip_prefix("file://") else {
        return path.to_owned();
    };
    #[cfg(windows)]
    let local_path = {
        let mut local_path = local_path;
        // Canonical file URIs use `file:///C:/...`; the extra slash is URI
        // syntax and must not become a root-relative `\C:` path. Accept the
        // source-compatible `file://C:/...` spelling as well.
        if local_path.starts_with('/') && local_path.as_bytes().get(2) == Some(&b':') {
            local_path = &local_path[1..];
        } else if let Some(unc) = local_path.strip_prefix("//") {
            return PathBuf::from(format!(r"\\{}", unc.replace('/', "\\")));
        }
        local_path
    };

    PathBuf::from(local_path)
}

#[macro_export]
macro_rules! lru_cache_get {
    ($cache:expr, $key:expr $(,)?) => {{ $crate::_src::compilation_cache_interface::get(&$cache, $key) }};
}

#[macro_export]
macro_rules! lru_cache_put {
    ($cache:expr, $key:expr, $value:expr $(,)?) => {{ $crate::_src::compilation_cache_interface::put(&$cache, $key, $value) }};
}
