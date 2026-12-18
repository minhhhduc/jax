//! Key protocols and their C callback shims.

use std::ffi::{c_int, c_void};
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use super::abi::NativeKeyView;
use super::errors::{CALLBACK_ERROR, CacheError, OK, push_callback_error};

use super::value::{ValueCell, WeakRefHandle, object_bytes, weak_handle_bytes};

pub struct ObjectKeyInput<'a> {
    pub context: Option<&'a [u8]>,
    pub kwnames: &'a [&'a [u8]],
    pub args: &'a [&'a [u8]],
    pub treedef: Option<&'a [u8]>,
}

pub trait KeyProtocol: Send + Sync + 'static {
    fn hash(&self, key: &[u8]) -> Result<u64, CacheError>;
    fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError>;
    fn compute(&self, _key: &[u8]) -> Result<Vec<u8>, CacheError> {
        Err(CacheError::Native(
            "cache compute callback is not configured".into(),
        ))
    }
    fn weak_hash(&self, _keys: &[&[u8]]) -> Result<u64, CacheError> {
        Err(CacheError::Native(
            "weak cache key hash callback is not configured".into(),
        ))
    }
    fn weak_equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
        self.object_equal(left, right)
    }
    fn structured_hash(&self, _key: &ObjectKeyInput<'_>) -> Result<u64, CacheError> {
        Err(CacheError::Native(
            "structured cache hash callback is not configured".into(),
        ))
    }
    fn object_equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
        self.equal(left, right)
    }
    fn compute_key(&self, _key: &ObjectKeyInput<'_>) -> Result<Vec<u8>, CacheError> {
        Err(CacheError::Native(
            "structured cache compute callback is not configured".into(),
        ))
    }
}
#[derive(Clone, Copy, Default)]
pub struct BytesKeyProtocol;
impl KeyProtocol for BytesKeyProtocol {
    fn hash(&self, key: &[u8]) -> Result<u64, CacheError> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut hasher);
        Ok(hasher.finish())
    }
    fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError> {
        Ok(left == right)
    }
}

pub(crate) struct State<P> {
    pub(crate) protocol: P,
}
pub(crate) fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}
pub(crate) unsafe extern "C" fn hash_cb<P: KeyProtocol>(
    user: *mut c_void,
    data: *const u8,
    len: usize,
    out: *mut u64,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    match catch_unwind(AssertUnwindSafe(|| state.protocol.hash(bytes(data, len)))) {
        Ok(Ok(hash)) => {
            unsafe { *out = hash };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
pub(crate) unsafe extern "C" fn equal_cb<P: KeyProtocol>(
    user: *mut c_void,
    left: *const u8,
    left_len: usize,
    right: *const u8,
    right_len: usize,
    out: *mut c_int,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    match catch_unwind(AssertUnwindSafe(|| {
        state
            .protocol
            .equal(bytes(left, left_len), bytes(right, right_len))
    })) {
        Ok(Ok(equal)) => {
            unsafe { *out = i32::from(equal) };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
pub(crate) unsafe extern "C" fn compute_cb<P: KeyProtocol>(
    user: *mut c_void,
    data: *const u8,
    len: usize,
    out: *mut *mut c_void,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    match catch_unwind(AssertUnwindSafe(|| {
        state.protocol.compute(bytes(data, len))
    })) {
        Ok(Ok(result)) => {
            let cell = Arc::new(ValueCell {
                bytes: result,
                watchers: Mutex::new(Vec::new()),
            });
            unsafe { *out = Arc::into_raw(cell).cast_mut().cast() };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}

pub(crate) unsafe extern "C" fn key_hash_cb<P: KeyProtocol>(
    user: *mut c_void,
    key: *const NativeKeyView,
    out: *mut u64,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let key = unsafe { &*key };
        let kwnames = unsafe { std::slice::from_raw_parts(key.kwnames, key.kwnames_len) };
        let args = unsafe { std::slice::from_raw_parts(key.args, key.args_len) };
        let kw_bytes = kwnames
            .iter()
            .map(|object| unsafe { object_bytes((*object).cast_mut()) })
            .collect::<Vec<_>>();
        let arg_bytes = args
            .iter()
            .map(|object| unsafe { object_bytes((*object).cast_mut()) })
            .collect::<Vec<_>>();
        let input = ObjectKeyInput {
            context: (!key.context.is_null()).then(|| unsafe { object_bytes(key.context) }),
            kwnames: &kw_bytes,
            args: &arg_bytes,
            treedef: (!key.treedef.is_null()).then(|| unsafe { object_bytes(key.treedef) }),
        };
        state.protocol.structured_hash(&input)
    }));
    match result {
        Ok(Ok(hash)) => {
            unsafe { *out = hash };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
pub(crate) unsafe extern "C" fn weak_hash_cb<P: KeyProtocol>(
    user: *mut c_void,
    keys: *const *const c_void,
    len: usize,
    out: *mut u64,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let keys = unsafe { std::slice::from_raw_parts(keys, len) };
        let bytes = keys
            .iter()
            .map(|object| weak_handle_bytes((*object).cast_mut()))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| CacheError::Callback("weak cache referent expired".into()))?;
        let refs = bytes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        state.protocol.weak_hash(&refs)
    }));
    match result {
        Ok(Ok(hash)) => {
            unsafe { *out = hash };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
pub(crate) unsafe extern "C" fn weak_equal_cb<P: KeyProtocol>(
    user: *mut c_void,
    left: *mut c_void,
    right: *mut c_void,
    out: *mut c_int,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    let result = catch_unwind(AssertUnwindSafe(|| {
        match (weak_handle_bytes(left), weak_handle_bytes(right)) {
            (Some(left), Some(right)) => state.protocol.weak_equal(&left, &right),
            _ => Ok(false),
        }
    }));
    match result {
        Ok(Ok(equal)) => {
            unsafe { *out = i32::from(equal) };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
pub(crate) unsafe extern "C" fn object_equal_cb<P: KeyProtocol>(
    user: *mut c_void,
    left: *mut c_void,
    right: *mut c_void,
    out: *mut c_int,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    match catch_unwind(AssertUnwindSafe(|| {
        state
            .protocol
            .object_equal(unsafe { object_bytes(left) }, unsafe {
                object_bytes(right)
            })
    })) {
        Ok(Ok(equal)) => {
            unsafe { *out = i32::from(equal) };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}

pub(crate) unsafe extern "C" fn compute_key_cb<P: KeyProtocol>(
    user: *mut c_void,
    key: *const NativeKeyView,
    out: *mut *mut c_void,
) -> c_int {
    let state = unsafe { &*(user.cast::<State<P>>()) };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let key = unsafe { &*key };
        let kwnames = unsafe { std::slice::from_raw_parts(key.kwnames, key.kwnames_len) };
        let args = unsafe { std::slice::from_raw_parts(key.args, key.args_len) };
        let kw_bytes = kwnames
            .iter()
            .map(|object| unsafe { object_bytes((*object).cast_mut()) })
            .collect::<Vec<_>>();
        let arg_bytes = args
            .iter()
            .map(|object| unsafe { object_bytes((*object).cast_mut()) })
            .collect::<Vec<_>>();
        let input = ObjectKeyInput {
            context: (!key.context.is_null()).then(|| unsafe { object_bytes(key.context) }),
            kwnames: &kw_bytes,
            args: &arg_bytes,
            treedef: (!key.treedef.is_null()).then(|| unsafe { object_bytes(key.treedef) }),
        };
        state.protocol.compute_key(&input)
    }));
    match result {
        Ok(Ok(result)) => {
            let cell = Arc::new(ValueCell {
                bytes: result,
                watchers: Mutex::new(Vec::new()),
            });
            unsafe { *out = Arc::into_raw(cell).cast_mut().cast() };
            OK
        }
        Ok(Err(error)) => {
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
pub(crate) unsafe extern "C" fn retain_cb(_user: *mut c_void, value: *mut c_void) {
    unsafe { Arc::increment_strong_count(value.cast::<ValueCell>()) };
}
pub(crate) unsafe extern "C" fn weak_retain_cb(_user: *mut c_void, value: *mut c_void) {
    unsafe { Arc::increment_strong_count(value.cast::<WeakRefHandle>()) };
}
pub(crate) unsafe extern "C" fn weak_release_cb(_user: *mut c_void, value: *mut c_void) {
    unsafe { Arc::decrement_strong_count(value.cast::<WeakRefHandle>()) };
}
pub(crate) unsafe extern "C" fn release_cb(_user: *mut c_void, value: *mut c_void) {
    unsafe { drop(Arc::from_raw(value.cast::<ValueCell>())) };
}
