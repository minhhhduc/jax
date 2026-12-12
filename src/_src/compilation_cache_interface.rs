// Copyright 2021 The JAX Authors.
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

//! The abstract interface used by JAX compilation caches.
//!
//! The upstream Python class inherits from `StrictABC`, annotates a `_path`
//! field, and leaves `get` and `put` abstract. Rust expresses that contract
//! with [`CacheInterface`] and an associated error type. The `_path`
//! annotation is storage metadata, not an abstract operation: a concrete Rust
//! cache can retain an equivalent path or other location metadata in its own
//! fields without implementing a required `path()` method.

/// The minimal contract for a compilation cache.
///
/// Implementations return `Ok(None)` when a key is absent. A present value is
/// returned as owned bytes so an implementation may release its storage
/// borrow before the caller uses the compiled artifact. No thread-safety or
/// filesystem requirements are imposed by this interface.
pub trait CacheInterface {
    /// The implementation-specific error produced by [`Self::get`] or
    /// [`Self::put`].
    type Error;

    /// Return the bytes stored for `key`, or `None` when the key is absent.
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Self::Error>;

    /// Store `value` under `key`.
    fn put(&self, key: &str, value: &[u8]) -> Result<(), Self::Error>;
}

// Macro calls borrow an owned cache expression so it is not moved. This
// delegated implementation also handles a variable already typed as `&T`:
// the macro's borrow becomes `&&T` and forwards to the original cache.
impl<T: CacheInterface + ?Sized> CacheInterface for &T {
    type Error = T::Error;

    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Self::Error> {
        (**self).get(key)
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<(), Self::Error> {
        (**self).put(key, value)
    }
}

/// Call [`CacheInterface::get`] through a generic direct function.
pub fn get<C: CacheInterface + ?Sized>(cache: &C, key: &str) -> Result<Option<Vec<u8>>, C::Error> {
    cache.get(key)
}

/// Call [`CacheInterface::put`] through a generic direct function.
pub fn put<C: CacheInterface + ?Sized>(cache: &C, key: &str, value: &[u8]) -> Result<(), C::Error> {
    cache.put(key, value)
}

/// Forward to [`CacheInterface::get`] while evaluating each argument once.
#[macro_export]
macro_rules! cache_get {
    ($cache:expr, $key:expr $(,)?) => {{ $crate::_src::compilation_cache_interface::get(&$cache, $key) }};
}

/// Forward to [`CacheInterface::put`] while evaluating each argument once.
#[macro_export]
macro_rules! cache_put {
    ($cache:expr, $key:expr, $value:expr $(,)?) => {{ $crate::_src::compilation_cache_interface::put(&$cache, $key, $value) }};
}
