//! Contract descriptors for `jaxlib.weakref_lru_cache`.
//!
//! Python callback invocation and weak-reference identity stay at the native
//! boundary. Rust owns the stable cache metadata/key contract used by the
//! frontend and leaves callback execution to the existing native engine.

use std::collections::VecDeque;
use std::fmt;

use crate::cache::CacheError;

#[derive(Clone, Debug, Eq, PartialEq)]
struct Entries {
    maxsize: i64,
    hits: i64,
    misses: i64,
    values: VecDeque<(Vec<u8>, Vec<u8>)>,
}

impl Entries {
    fn new(maxsize: Option<usize>) -> Self {
        Self {
            maxsize: maxsize.map_or(-1, |size| size as i64),
            hits: 0,
            misses: 0,
            values: VecDeque::new(),
        }
    }

    fn insert(&mut self, key: &[u8], value: &[u8]) {
        if let Some(index) = self.values.iter().position(|(stored, _)| stored == key) {
            self.values.remove(index);
        }
        self.values.push_front((key.to_vec(), value.to_vec()));
        if self.maxsize >= 0 {
            while self.values.len() > self.maxsize as usize {
                self.values.pop_back();
            }
        }
    }

    fn lookup(&mut self, key: &[u8]) -> Option<Vec<u8>> {
        let Some(index) = self.values.iter().position(|(stored, _)| stored == key) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        let entry = self.values.remove(index).unwrap();
        let value = entry.1.clone();
        self.values.push_front(entry);
        Some(value)
    }

    fn info(&self) -> CacheInfo {
        CacheInfo {
            hits: self.hits,
            misses: self.misses,
            maxsize: self.maxsize,
            currsize: self.values.len() as i64,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheInfo {
    pub hits: i64,
    pub misses: i64,
    pub maxsize: i64,
    pub currsize: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeakrefLRUCacheInfo(CacheInfo);

impl WeakrefLRUCacheInfo {
    pub const fn hits(self) -> i64 {
        self.0.hits
    }
    pub const fn misses(self) -> i64 {
        self.0.misses
    }
    pub const fn maxsize(self) -> i64 {
        self.0.maxsize
    }
    pub const fn currsize(self) -> i64 {
        self.0.currsize
    }
}

impl fmt::Display for WeakrefLRUCacheInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "WeakrefLRUCache(hits={}, misses={}, maxsize={}, currsize={})",
            self.0.hits, self.0.misses, self.0.maxsize, self.0.currsize
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeakrefLRUCache {
    entries: Entries,
}

impl WeakrefLRUCache {
    pub fn new(maxsize: Option<usize>) -> Result<Self, CacheError> {
        Ok(Self {
            entries: Entries::new(maxsize),
        })
    }

    pub fn call(&mut self, key: &[u8], value_on_miss: &[u8]) -> Vec<u8> {
        if let Some(value) = self.entries.lookup(key) {
            return value;
        }
        self.entries.insert(key, value_on_miss);
        value_on_miss.to_vec()
    }

    pub fn evict_weakref(&mut self, key: &[u8]) {
        self.entries.values.retain(|(stored, _)| stored != key);
    }
    pub fn cache_keys(&self) -> Vec<Vec<u8>> {
        self.entries
            .values
            .iter()
            .map(|(key, _)| key.clone())
            .collect()
    }
    pub fn cache_info(&self) -> WeakrefLRUCacheInfo {
        WeakrefLRUCacheInfo(self.entries.info())
    }
    pub fn cache_clear(&mut self) {
        self.entries.values.clear();
    }
}

pub fn weakref_lru_cache(maxsize: Option<usize>) -> Result<WeakrefLRUCache, CacheError> {
    WeakrefLRUCache::new(maxsize)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultiWeakrefLRUCache {
    inner: WeakrefLRUCache,
}

impl MultiWeakrefLRUCache {
    pub fn new(maxsize: Option<usize>) -> Result<Self, CacheError> {
        Ok(Self {
            inner: WeakrefLRUCache::new(maxsize)?,
        })
    }
    pub fn call(&mut self, key: &[u8], value_on_miss: &[u8]) -> Vec<u8> {
        self.inner.call(key, value_on_miss)
    }
    pub fn cache_keys(&self) -> Vec<Vec<u8>> {
        self.inner.cache_keys()
    }
    pub fn cache_info(&self) -> WeakrefLRUCacheInfo {
        self.inner.cache_info()
    }
    pub fn cache_clear(&mut self) {
        self.inner.cache_clear();
    }
}

pub fn multi_weakref_lru_cache(maxsize: Option<usize>) -> Result<MultiWeakrefLRUCache, CacheError> {
    MultiWeakrefLRUCache::new(maxsize)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StrongLRUCacheInfo(CacheInfo);

impl StrongLRUCacheInfo {
    pub const fn hits(self) -> i64 {
        self.0.hits
    }
    pub const fn misses(self) -> i64 {
        self.0.misses
    }
    pub const fn maxsize(self) -> i64 {
        self.0.maxsize
    }
    pub const fn currsize(self) -> i64 {
        self.0.currsize
    }
}

impl fmt::Display for StrongLRUCacheInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "StrongLRUCache(hits={}, misses={}, maxsize={}, currsize={})",
            self.0.hits, self.0.misses, self.0.maxsize, self.0.currsize
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StrongLRUCache {
    entries: Entries,
}

impl StrongLRUCache {
    pub fn new(maxsize: Option<usize>) -> Result<Self, CacheError> {
        Ok(Self {
            entries: Entries::new(maxsize),
        })
    }
    pub fn call(&mut self, key: &[u8], value_on_miss: &[u8]) -> Vec<u8> {
        if let Some(value) = self.entries.lookup(key) {
            return value;
        }
        self.entries.insert(key, value_on_miss);
        value_on_miss.to_vec()
    }
    pub fn cache_keys(&self) -> Vec<Vec<u8>> {
        self.entries
            .values
            .iter()
            .map(|(key, _)| key.clone())
            .collect()
    }
    pub fn cache_info(&self) -> StrongLRUCacheInfo {
        StrongLRUCacheInfo(self.entries.info())
    }
    pub fn cache_clear(&mut self) {
        self.entries.values.clear();
    }
    pub fn wrapped(&self) -> Option<&[u8]> {
        None
    }
}

pub fn strong_lru_cache(maxsize: Option<usize>) -> Result<StrongLRUCache, CacheError> {
    StrongLRUCache::new(maxsize)
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WeakKeyWeakValueCache {
    values: Vec<(Vec<u8>, Vec<u8>)>,
}

impl WeakKeyWeakValueCache {
    pub fn call(&mut self, key: &[u8], value: &[u8]) -> Vec<u8> {
        if let Some((_, stored)) = self.values.iter().find(|(stored, _)| stored == key) {
            return stored.clone();
        }
        self.values.push((key.to_vec(), value.to_vec()));
        value.to_vec()
    }
}

pub fn weak_key_weak_value_cache() -> WeakKeyWeakValueCache {
    WeakKeyWeakValueCache::default()
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WeakValueInterner {
    values: Vec<Vec<u8>>,
}

impl WeakValueInterner {
    pub fn call(&mut self, value: &[u8]) -> Vec<u8> {
        if let Some(stored) = self.values.iter().find(|stored| stored.as_slice() == value) {
            return stored.clone();
        }
        self.values.push(value.to_vec());
        value.to_vec()
    }
}

pub fn weak_value_interner() -> WeakValueInterner {
    WeakValueInterner::default()
}
