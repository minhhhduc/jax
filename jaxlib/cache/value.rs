//! Cached value cells, weak referents and the public value wrappers.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub(crate) struct ExpiryWatcher {
    id: usize,
    callback: Arc<dyn Fn() + Send + Sync>,
}
pub(crate) struct ValueCell {
    pub(crate) bytes: Vec<u8>,
    pub(crate) watchers: Mutex<Vec<ExpiryWatcher>>,
}
impl ValueCell {
    pub(crate) fn add_watcher(&self, callback: Arc<dyn Fn() + Send + Sync>) -> usize {
        static NEXT_WATCHER: AtomicUsize = AtomicUsize::new(1);
        let id = NEXT_WATCHER.fetch_add(1, Ordering::Relaxed);
        self.watchers
            .lock()
            .unwrap()
            .push(ExpiryWatcher { id, callback });
        id
    }
    pub(crate) fn remove_watcher(&self, id: usize) {
        self.watchers
            .lock()
            .unwrap()
            .retain(|watcher| watcher.id != id);
    }
}
impl Drop for ValueCell {
    fn drop(&mut self) {
        let watchers = std::mem::take(self.watchers.get_mut().unwrap());
        for watcher in watchers {
            (watcher.callback)();
        }
    }
}
pub(crate) unsafe fn object_bytes<'a>(object: *mut c_void) -> &'a [u8] {
    unsafe { &(*object.cast::<ValueCell>()).bytes }
}

pub(crate) struct WeakRefHandle {
    pub(crate) referent: Weak<ValueCell>,
}

pub(crate) fn weak_handle_bytes(object: *mut c_void) -> Option<Vec<u8>> {
    let handle = unsafe { &*object.cast::<WeakRefHandle>() };
    Some(handle.referent.upgrade()?.bytes.clone())
}

pub struct CacheValue(Arc<ValueCell>);
impl CacheValue {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(Arc::new(ValueCell {
            bytes: bytes.into(),
            watchers: Mutex::new(Vec::new()),
        }))
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.0.bytes
    }
    pub(crate) fn raw(&self) -> *mut c_void {
        Arc::as_ptr(&self.0).cast_mut().cast()
    }
    pub(crate) unsafe fn from_raw(value: *mut c_void) -> Self {
        Self(unsafe { Arc::from_raw(value.cast::<ValueCell>()) })
    }
}
impl Clone for CacheValue {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

pub struct CacheObject(pub(crate) Arc<ValueCell>);
impl CacheObject {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(Arc::new(ValueCell {
            bytes: bytes.into(),
            watchers: Mutex::new(Vec::new()),
        }))
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.0.bytes
    }
    pub(crate) fn raw(&self) -> *mut c_void {
        Arc::as_ptr(&self.0).cast_mut().cast()
    }
    pub(crate) fn register_watcher(&self, callback: Arc<dyn Fn() + Send + Sync>) -> usize {
        self.0.add_watcher(callback)
    }
    pub(crate) fn weak_handle(&self) -> Arc<WeakRefHandle> {
        Arc::new(WeakRefHandle {
            referent: Arc::downgrade(&self.0),
        })
    }
}
impl Clone for CacheObject {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}
