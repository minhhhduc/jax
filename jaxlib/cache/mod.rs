//! Rust bindings for the extracted Python-free strong and weak LRU cache engine.
//!
//! Layout mirrors the concerns of the C ABI:
//! - [`errors`]: the error type and the thread-local callback error channel.
//! - [`abi`]: the C callback table, native API entry points and library loading.
//! - [`value`]: value cells, weak referents and the public value wrappers.
//! - [`protocol`]: key protocols and their `extern "C"` shims.
//! - [`keys`]: structured/weak keys and the native key views.
//! - [`strong`]/[`weak`]: the two cache flavours.

mod abi;
mod errors;
mod keys;
mod protocol;
mod strong;
mod value;
mod weak;

pub use abi::CacheInfo;
pub use errors::CacheError;
pub use keys::{CacheKey, StructuredCacheKey, WeakStructuredCacheKey};
pub use protocol::{BytesKeyProtocol, KeyProtocol, ObjectKeyInput};
pub use strong::StrongLruCache;
pub use value::{CacheObject, CacheValue};
pub use weak::{WeakLruCache, WeakRegistration};
