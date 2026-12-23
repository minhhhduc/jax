//! The weak-reference LRU cache and its expiry watchers.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::abi::{Callbacks, Loaded, error_from};
use super::errors::{CacheError, NOT_FOUND, OK};
use super::keys::{NativeWeakParts, WeakStructuredCacheKey};
use super::protocol::State;
use super::protocol::{
    BytesKeyProtocol, KeyProtocol, compute_cb, compute_key_cb, equal_cb, hash_cb, key_hash_cb,
    object_equal_cb, release_cb, retain_cb, weak_equal_cb, weak_hash_cb, weak_release_cb,
    weak_retain_cb,
};
use super::value::{CacheObject, CacheValue, ValueCell, WeakRefHandle};

pub(crate) struct WeakCacheLife {
    pub(crate) library: Arc<Loaded>,
    pub(crate) raw: NonNull<c_void>,
    pub(crate) dead: AtomicBool,
}
unsafe impl Send for WeakCacheLife {}
unsafe impl Sync for WeakCacheLife {}
impl WeakCacheLife {
    pub(crate) fn expire(&self, token: usize) -> Result<(), CacheError> {
        if self.dead.load(Ordering::Acquire) {
            return Ok(());
        }
        let status =
            unsafe { (self.library.api.expire_weak)(self.raw.as_ptr(), token as *mut c_void) };
        if status == OK {
            Ok(())
        } else {
            Err(super::abi::error_from(&self.library.api))
        }
    }
}
impl Drop for WeakCacheLife {
    fn drop(&mut self) {
        if !self.dead.swap(true, Ordering::AcqRel) {
            unsafe { (self.library.api.destroy_weak)(self.raw.as_ptr()) };
        }
    }
}

pub struct WeakRegistration {
    source: usize,
    handle: Arc<WeakRefHandle>,
    cell: Weak<ValueCell>,
    id: usize,
}
impl WeakRegistration {
    fn cancel(&self) {
        if let Some(cell) = self.cell.upgrade() {
            cell.remove_watcher(self.id);
        }
    }
}
pub struct WeakLruCache<P = BytesKeyProtocol> {
    life: Arc<WeakCacheLife>,
    registrations: Mutex<Vec<WeakRegistration>>,
    _state: Box<State<P>>,
}
unsafe impl<P: KeyProtocol> Send for WeakLruCache<P> {}
unsafe impl<P: KeyProtocol> Sync for WeakLruCache<P> {}
impl<P: KeyProtocol> WeakLruCache<P> {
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
            unsafe { (library.api.create_weak)(&callbacks, maxsize, num_shards, &mut raw) };
        if status != OK {
            return Err(error_from(&library.api));
        }
        let raw = NonNull::new(raw)
            .ok_or_else(|| CacheError::Native("native weak cache returned null".into()))?;
        Ok(Self {
            life: Arc::new(WeakCacheLife {
                library,
                raw,
                dead: AtomicBool::new(false),
            }),
            registrations: Mutex::new(Vec::new()),
            _state: state,
        })
    }
    fn register_key(&self, key: &WeakStructuredCacheKey, parts: &NativeWeakParts) {
        let weak_life = Arc::downgrade(&self.life);
        let mut registrations = self.registrations.lock().unwrap();
        for (object, handle) in key.weak_keys.iter().zip(&parts.weak_handles) {
            let token = Arc::as_ptr(handle) as usize;
            let life = weak_life.clone();
            let callback = Arc::new(move || {
                if let Some(life) = life.upgrade() {
                    let _ = life.expire(token);
                }
            });
            let id = object.register_watcher(callback);
            registrations.push(WeakRegistration {
                source: object.raw() as usize,
                handle: Arc::clone(handle),
                cell: Arc::downgrade(&object.0),
                id,
            });
        }
    }
    pub fn insert_structured(
        &self,
        key: &WeakStructuredCacheKey,
        value: &CacheValue,
    ) -> Result<(), CacheError> {
        let parts = key.native_parts();
        let view = parts.strong.view();
        let mut inserted = 0;
        let status = unsafe {
            (self.life.library.api.insert_weak)(
                self.life.raw.as_ptr(),
                &view,
                parts.weak_slice(),
                parts.weak_keys.len(),
                value.raw(),
                &mut inserted,
            )
        };
        if status != OK {
            return Err(self.error());
        }
        if inserted != 0 {
            self.register_key(key, &parts);
        }
        Ok(())
    }
    pub fn lookup_structured(
        &self,
        key: &WeakStructuredCacheKey,
    ) -> Result<Option<CacheValue>, CacheError> {
        let parts = key.native_parts();
        let view = parts.strong.view();
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            (self.life.library.api.lookup_weak)(
                self.life.raw.as_ptr(),
                &view,
                parts.weak_slice(),
                parts.weak_keys.len(),
                &mut raw,
            )
        };
        match status {
            OK => Ok(Some(unsafe { CacheValue::from_raw(raw) })),
            NOT_FOUND => Ok(None),
            _ => Err(self.error()),
        }
    }
    pub fn call_structured(&self, key: &WeakStructuredCacheKey) -> Result<CacheValue, CacheError> {
        let parts = key.native_parts();
        let view = parts.strong.view();
        let mut raw = std::ptr::null_mut();
        let mut inserted = 0;
        let status = unsafe {
            (self.life.library.api.call_weak)(
                self.life.raw.as_ptr(),
                &view,
                parts.weak_slice(),
                parts.weak_keys.len(),
                &mut raw,
                &mut inserted,
            )
        };
        if status != OK {
            return Err(self.error());
        }
        if inserted != 0 {
            self.register_key(key, &parts);
        }
        Ok(unsafe { CacheValue::from_raw(raw) })
    }
    pub fn expire(&self, weak_key: &CacheObject) -> Result<(), CacheError> {
        let registrations = self.registrations.lock().unwrap();
        for registration in registrations
            .iter()
            .filter(|registration| registration.source == weak_key.raw() as usize)
        {
            self.life
                .expire(Arc::as_ptr(&registration.handle) as usize)?;
        }
        Ok(())
    }
    pub fn clear(&self) -> Result<(), CacheError> {
        let status = unsafe { (self.life.library.api.clear_weak)(self.life.raw.as_ptr()) };
        if status == OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }
    fn error(&self) -> CacheError {
        error_from(&self.life.library.api)
    }
}
impl<P> Drop for WeakLruCache<P> {
    fn drop(&mut self) {
        let registrations = std::mem::take(self.registrations.get_mut().unwrap());
        for registration in registrations {
            registration.cancel();
        }
        // Dropping life marks the native cache dead and destroys it after all
        // Rust owner-cell callbacks have been detached.
    }
}
