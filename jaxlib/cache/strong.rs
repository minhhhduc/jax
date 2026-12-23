//! The strong LRU cache over the native engine.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use super::abi::{CacheInfo, Callbacks, Loaded, error_from};
use super::errors::{CacheError, NOT_FOUND, OK};
use super::keys::{CacheKey, StructuredCacheKey};
use super::protocol::State;
use super::protocol::{
    BytesKeyProtocol, KeyProtocol, compute_cb, compute_key_cb, equal_cb, hash_cb, key_hash_cb,
    object_equal_cb, release_cb, retain_cb, weak_equal_cb, weak_hash_cb, weak_release_cb,
    weak_retain_cb,
};
use super::value::CacheValue;

pub struct StrongLruCache<P = BytesKeyProtocol> {
    library: Arc<Loaded>,
    raw: NonNull<c_void>,
    _state: Box<State<P>>,
}
unsafe impl<P: KeyProtocol> Send for StrongLruCache<P> {}
unsafe impl<P: KeyProtocol> Sync for StrongLruCache<P> {}
impl StrongLruCache<BytesKeyProtocol> {
    pub fn new(maxsize: i64) -> Result<Self, CacheError> {
        Self::with_protocol(BytesKeyProtocol, maxsize, 1)
    }
}
impl<P: KeyProtocol> StrongLruCache<P> {
    pub fn with_protocol(protocol: P, maxsize: i64, num_shards: u32) -> Result<Self, CacheError> {
        let library = Loaded::bundled()?;
        let mut state = Box::new(State { protocol });
        let callbacks = Callbacks {
            user: (&mut *state as *mut State<P>).cast(),
            hash: Some(hash_cb::<P>),
            equal: Some(equal_cb::<P>),
            value_retain: Some(retain_cb),
            value_release: Some(release_cb),
            compute: Some(compute_cb::<P>),
            key_hash: Some(key_hash_cb::<P>),
            weak_hash: Some(weak_hash_cb::<P>),
            weak_equal: Some(weak_equal_cb::<P>),
            weak_retain: Some(weak_retain_cb),
            weak_release: Some(weak_release_cb),
            object_equal: Some(object_equal_cb::<P>),
            object_retain: Some(retain_cb),
            object_release: Some(release_cb),
            compute_key: Some(compute_key_cb::<P>),
        };
        let mut raw = std::ptr::null_mut();
        let status =
            unsafe { (library.api.create_strong)(&callbacks, maxsize, num_shards, &mut raw) };
        if status != OK {
            return Err(StrongLruCache::<P>::error_from(&library.api));
        }
        let raw = NonNull::new(raw)
            .ok_or_else(|| CacheError::Native("native cache returned null".into()))?;
        Ok(Self {
            library,
            raw,
            _state: state,
        })
    }
    pub fn insert(&self, key: &CacheKey, value: &CacheValue) -> Result<(), CacheError> {
        let status = unsafe {
            (self.library.api.insert)(self.raw.as_ptr(), key.0.as_ptr(), key.0.len(), value.raw())
        };
        if status == OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }
    pub fn lookup(&self, key: &CacheKey) -> Result<Option<CacheValue>, CacheError> {
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            (self.library.api.lookup)(self.raw.as_ptr(), key.0.as_ptr(), key.0.len(), &mut raw)
        };
        match status {
            OK => Ok(Some(unsafe { CacheValue::from_raw(raw) })),
            NOT_FOUND => Ok(None),
            _ => Err(self.error()),
        }
    }
    pub fn call(&self, key: &CacheKey) -> Result<CacheValue, CacheError> {
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            (self.library.api.call)(self.raw.as_ptr(), key.0.as_ptr(), key.0.len(), &mut raw)
        };
        if status == OK {
            Ok(unsafe { CacheValue::from_raw(raw) })
        } else {
            Err(self.error())
        }
    }
    pub fn insert_structured(
        &self,
        key: &StructuredCacheKey,
        value: &CacheValue,
    ) -> Result<(), CacheError> {
        let parts = key.native_parts();
        let view = parts.view();
        let status =
            unsafe { (self.library.api.insert_key)(self.raw.as_ptr(), &view, value.raw()) };
        if status == OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }
    pub fn lookup_structured(
        &self,
        key: &StructuredCacheKey,
    ) -> Result<Option<CacheValue>, CacheError> {
        let parts = key.native_parts();
        let view = parts.view();
        let mut raw = std::ptr::null_mut();
        let status = unsafe { (self.library.api.lookup_key)(self.raw.as_ptr(), &view, &mut raw) };
        match status {
            OK => Ok(Some(unsafe { CacheValue::from_raw(raw) })),
            NOT_FOUND => Ok(None),
            _ => Err(self.error()),
        }
    }
    pub fn call_structured(&self, key: &StructuredCacheKey) -> Result<CacheValue, CacheError> {
        let parts = key.native_parts();
        let view = parts.view();
        let mut raw = std::ptr::null_mut();
        let status = unsafe { (self.library.api.call_key)(self.raw.as_ptr(), &view, &mut raw) };
        if status == OK {
            Ok(unsafe { CacheValue::from_raw(raw) })
        } else {
            Err(self.error())
        }
    }
    pub fn clear(&self) -> Result<(), CacheError> {
        let status = unsafe { (self.library.api.clear)(self.raw.as_ptr()) };
        if status == OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }
    pub fn info(&self) -> Result<CacheInfo, CacheError> {
        let mut info = CacheInfo::default();
        let status = unsafe { (self.library.api.info)(self.raw.as_ptr(), &mut info) };
        if status == OK {
            Ok(info)
        } else {
            Err(self.error())
        }
    }
    fn error(&self) -> CacheError {
        Self::error_from(&self.library.api)
    }
    pub(crate) fn error_from(api: &super::abi::Api) -> CacheError {
        error_from(api)
    }
}

impl<P> Drop for StrongLruCache<P> {
    fn drop(&mut self) {
        unsafe { (self.library.api.destroy)(self.raw.as_ptr()) };
    }
}
