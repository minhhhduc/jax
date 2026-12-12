// Copyright 2025 The JAX Authors.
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

//! An immutable, insertion-ordered mapping.
//!
//! This is the Rust counterpart of JAX's `FrozenDict`. Rust does not have a
//! single `Mapping` trait corresponding to Python's mapping protocol, so the
//! constructor accepts any iterator of owned key/value pairs. Keys are
//! compared with `Eq`; values are only required to implement the traits used
//! by the operation being requested.

use std::borrow::Borrow;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Index;

/// An immutable mapping that retains the first insertion position of a key.
///
/// If a key occurs more than once in the constructor input, the last value is
/// retained while the key remains at its original position. The owned entries
/// also ensure that later changes to a source collection cannot affect this
/// value.
///
/// `Debug` renders using Rust's formatter (for example,
/// `FrozenDict({"a": 1})`), so string keys use double quotes. `Display`
/// renders `FrozenDict({a: 1})` with the key/value `Display` implementations;
/// neither format is byte-for-byte equivalent to Python's
/// `FrozenDict({'a': 1})`. Formatting requires the corresponding Rust
/// `Debug`/`Display` bounds on `K` and `V`.
#[derive(Clone)]
pub struct FrozenDict<K, V> {
    // shortcut: linear storage keeps this dependency-free; lookup and
    // duplicate insertion are O(n), which is adequate for small metadata maps.
    entries: Vec<(K, V)>,
}

impl<K, V> FrozenDict<K, V>
where
    K: Eq,
{
    /// Creates a frozen mapping from owned key/value pairs.
    pub fn new<I>(items: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
    {
        let mut entries = Vec::new();
        for (key, value) in items {
            if let Some((_, existing_value)) = entries
                .iter_mut()
                .find(|(existing_key, _)| existing_key == &key)
            {
                *existing_value = value;
            } else {
                entries.push((key, value));
            }
        }
        Self { entries }
    }

    /// Creates an empty frozen mapping.
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the number of distinct keys.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether this mapping has no keys.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the value for `key`, if present.
    ///
    /// This is the recoverable alternative to indexing when a key may be
    /// absent.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.entries
            .iter()
            .find_map(|(existing_key, value)| (existing_key.borrow() == key).then_some(value))
    }

    /// Returns whether `key` is present.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Iterates over key/value pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }

    /// Iterates over keys in insertion order.
    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys {
            entries: self.entries.iter(),
        }
    }

    /// Iterates over values in insertion order.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, value)| value)
    }
}

/// Iterator over a frozen mapping's keys in insertion order.
pub struct Keys<'a, K, V> {
    entries: std::slice::Iter<'a, (K, V)>,
}

impl<'a, K, V> Iterator for Keys<'a, K, V> {
    type Item = &'a K;

    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next().map(|(key, _)| key)
    }
}

impl<'a, K, V> IntoIterator for &'a FrozenDict<K, V>
where
    K: Eq,
{
    type Item = &'a K;
    type IntoIter = Keys<'a, K, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.keys()
    }
}

impl<K, V> Default for FrozenDict<K, V>
where
    K: Eq,
{
    fn default() -> Self {
        Self::empty()
    }
}

impl<K, V> FromIterator<(K, V)> for FrozenDict<K, V>
where
    K: Eq,
{
    fn from_iter<I: IntoIterator<Item = (K, V)>>(items: I) -> Self {
        Self::new(items)
    }
}

impl<K, V, Q> Index<&Q> for FrozenDict<K, V>
where
    K: Eq + Borrow<Q>,
    Q: Eq + ?Sized,
{
    type Output = V;

    /// Returns the value for `key`, panicking if it is absent.
    ///
    /// Call [`FrozenDict::get`] when missing keys are expected or should be
    /// handled without a panic.
    fn index(&self, key: &Q) -> &Self::Output {
        self.get(key)
            .unwrap_or_else(|| panic!("FrozenDict key not found"))
    }
}

impl<K, V> PartialEq for FrozenDict<K, V>
where
    K: Eq,
    V: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self.entries.iter().all(|(key, value)| {
                other
                    .get(key)
                    .is_some_and(|other_value| other_value == value)
            })
    }
}

impl<K, V> Eq for FrozenDict<K, V>
where
    K: Eq,
    V: Eq,
{
}

impl<K, V> Hash for FrozenDict<K, V>
where
    K: Eq + Hash,
    V: Hash,
{
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Hash each pair independently and combine with a commutative
        // operation, matching Python's order-independent frozenset hash
        // contract without requiring keys to be sortable.
        let mut combined = 0_u64;
        for (key, value) in &self.entries {
            let mut pair_hasher = DefaultHasher::new();
            key.hash(&mut pair_hasher);
            value.hash(&mut pair_hasher);
            combined = combined.wrapping_add(pair_hasher.finish().rotate_left(17));
        }
        state.write_usize(self.len());
        state.write_u64(combined);
    }
}

struct DebugEntries<'a, K, V>(&'a [(K, V)]);

impl<K, V> fmt::Debug for DebugEntries<'_, K, V>
where
    K: fmt::Debug,
    V: fmt::Debug,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_map()
            .entries(self.0.iter().map(|(key, value)| (key, value)))
            .finish()
    }
}

impl<K, V> fmt::Debug for FrozenDict<K, V>
where
    K: Eq + fmt::Debug,
    V: fmt::Debug,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("FrozenDict")
            .field(&DebugEntries(&self.entries))
            .finish()
    }
}

impl<K, V> fmt::Display for FrozenDict<K, V>
where
    K: Eq + fmt::Display,
    V: fmt::Display,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("FrozenDict({")?;
        for (index, (key, value)) in self.entries.iter().enumerate() {
            if index != 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{key}: {value}")?;
        }
        formatter.write_str("})")
    }
}

/// Constructs a [`FrozenDict`] from comma-separated key/value expressions.
///
/// Each expression is evaluated once, in source order. The macro and
/// [`FrozenDict::new`] use the same duplicate-key and insertion-order logic.
#[macro_export]
macro_rules! frozen_dict {
    ($($key:expr => $value:expr),* $(,)?) => {
        $crate::_src::frozen_dict::FrozenDict::new([
            $(($key, $value)),*
        ])
    };
}
