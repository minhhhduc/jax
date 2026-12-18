//! Exact translation of `jax/_src/xla_metadata_lib.py`.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

/// Immutable XLA metadata map with cached order-independent hash
/// (source `XlaMetadata`).
#[derive(Clone, Debug)]
pub struct XlaMetadata {
    val: BTreeMap<String, String>,
    cached_hash: u64,
}

impl XlaMetadata {
    /// Construct a new [`XlaMetadata`] caching the hash of its sorted entries.
    pub fn new(val: BTreeMap<String, String>) -> Self {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for (k, v) in &val {
            k.hash(&mut hasher);
            v.hash(&mut hasher);
        }
        Self {
            val,
            cached_hash: hasher.finish(),
        }
    }

    /// Return the underlying metadata map.
    pub fn val(&self) -> &BTreeMap<String, String> {
        &self.val
    }

    /// Return the cached hash value.
    pub fn cached_hash(&self) -> u64 {
        self.cached_hash
    }
}

impl PartialEq for XlaMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

impl Eq for XlaMetadata {}

impl Hash for XlaMetadata {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.cached_hash.hash(state);
    }
}

/// Filter out entries whose value is `None` (source `filter_nones`).
pub fn filter_nones(
    map: BTreeMap<String, Option<String>>,
) -> BTreeMap<String, String> {
    map.into_iter()
        .filter_map(|(k, v)| v.map(|value| (k, value)))
        .collect()
}

/// Merge `updates` onto an optional existing [`XlaMetadata`], removing keys
/// mapped to `None` (source `update_metadata`).
pub fn update_metadata(
    existing: Option<&XlaMetadata>,
    updates: BTreeMap<String, Option<String>>,
) -> Option<XlaMetadata> {
    if updates.is_empty() {
        return existing.cloned();
    }
    let mut merged: BTreeMap<String, Option<String>> = match existing {
        None => BTreeMap::new(),
        Some(meta) => meta
            .val
            .iter()
            .map(|(k, v)| (k.clone(), Some(v.clone())))
            .collect(),
    };
    for (k, v) in updates {
        merged.insert(k, v);
    }
    Some(XlaMetadata::new(filter_nones(merged)))
}
