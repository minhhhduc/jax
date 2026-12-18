//! Structured/weak cache keys and their native views.

use std::ffi::{c_int, c_void};
use std::sync::Arc;

use super::abi::NativeKeyView;
use super::value::{CacheObject, WeakRefHandle};

pub struct StructuredCacheKey {
    context: CacheObject,
    kwnames: Vec<CacheObject>,
    args: Vec<CacheObject>,
    treedef: Option<CacheObject>,
}
impl StructuredCacheKey {
    pub fn new(
        context: CacheObject,
        kwnames: Vec<CacheObject>,
        args: Vec<CacheObject>,
        treedef: Option<CacheObject>,
    ) -> Self {
        Self {
            context,
            kwnames,
            args,
            treedef,
        }
    }
    pub(crate) fn native_parts(&self) -> NativeKeyParts {
        NativeKeyParts {
            context: self.context.raw(),
            kwnames: self.kwnames.iter().map(CacheObject::raw).collect(),
            args: self.args.iter().map(CacheObject::raw).collect(),
            treedef: self
                .treedef
                .as_ref()
                .map_or(std::ptr::null_mut(), CacheObject::raw),
        }
    }
}
pub(crate) struct NativeKeyParts {
    pub(crate) context: *mut c_void,
    pub(crate) kwnames: Vec<*mut c_void>,
    pub(crate) args: Vec<*mut c_void>,
    pub(crate) treedef: *mut c_void,
}
impl NativeKeyParts {
    pub(crate) fn view(&self) -> NativeKeyView {
        NativeKeyView {
            context: self.context,
            kwnames: self.kwnames.as_ptr().cast(),
            kwnames_len: self.kwnames.len(),
            args: self.args.as_ptr().cast(),
            args_len: self.args.len(),
            treedef: self.treedef,
            has_treedef: c_int::from(!self.treedef.is_null()),
        }
    }
}
pub struct WeakStructuredCacheKey {
    pub(crate) weak_keys: Vec<CacheObject>,
    pub(crate) strong: StructuredCacheKey,
}
impl WeakStructuredCacheKey {
    pub fn new(weak_keys: Vec<CacheObject>, strong: StructuredCacheKey) -> Self {
        Self { weak_keys, strong }
    }
    pub(crate) fn native_parts(&self) -> NativeWeakParts {
        let weak_handles = self
            .weak_keys
            .iter()
            .map(CacheObject::weak_handle)
            .collect::<Vec<_>>();
        let weak_keys = weak_handles
            .iter()
            .map(|handle| Arc::as_ptr(handle).cast_mut().cast())
            .collect();
        NativeWeakParts {
            strong: self.strong.native_parts(),
            weak_handles,
            weak_keys,
        }
    }
}
pub(crate) struct NativeWeakParts {
    pub(crate) strong: NativeKeyParts,
    pub(crate) weak_handles: Vec<Arc<WeakRefHandle>>,
    pub(crate) weak_keys: Vec<*mut c_void>,
}
impl NativeWeakParts {
    pub(crate) fn weak_slice(&self) -> *const *const c_void {
        self.weak_keys.as_ptr().cast()
    }
}
pub struct CacheKey(pub(crate) Vec<u8>);
impl CacheKey {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(bytes.into())
    }
}
