//! Python-free bindings for the nanobind-free native LRU cache core.
//!
//! Keys and values remain owned by Rust. The C++ core owns retained value and
//! weak-token references and invokes only the non-unwinding callbacks below.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock, Weak};

#[cfg(windows)]
use crate::pjrt_loader::{GetProcAddress, LoadLibraryW};
#[cfg(unix)]
use crate::pjrt_loader::{RTLD_LOCAL, RTLD_NOW, dlopen, dlsym};

const STATUS_OK: c_int = 0;
const STATUS_NOT_FOUND: c_int = 1;
const STATUS_CALLBACK_ERROR: c_int = -1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CacheCallbacks {
    user: *mut c_void,
    hash: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u64) -> c_int>,
    equal: Option<
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize, *mut c_int) -> c_int,
    >,
    weak_alive: Option<unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int>,
    weak_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    weak_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    value_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    value_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CacheKeyRaw {
    data: *const u8,
    len: usize,
    weak: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheInfo {
    pub hits: i64,
    pub misses: i64,
    pub maxsize: i64,
    pub currsize: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CacheApi {
    struct_size: usize,
    major: u32,
    minor: u32,
    create: unsafe extern "C" fn(*const CacheCallbacks, i64, u8, *mut *mut c_void) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void),
    lookup: unsafe extern "C" fn(*mut c_void, *const CacheKeyRaw, *mut *mut c_void) -> c_int,
    insert: unsafe extern "C" fn(*mut c_void, *const CacheKeyRaw, *mut c_void) -> c_int,
    clear: unsafe extern "C" fn(*mut c_void) -> c_int,
    info: unsafe extern "C" fn(*mut c_void, *mut CacheInfo) -> c_int,
    last_error: unsafe extern "C" fn() -> *const c_char,
}

type CacheApiEntry = unsafe extern "C" fn() -> *const CacheApi;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CacheError {
    Native(String),
    Callback(String),
    CallbackPanicked,
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(message) => write!(f, "native cache error: {message}"),
            Self::Callback(message) => write!(f, "cache callback error: {message}"),
            Self::CallbackPanicked => f.write_str("cache callback panicked"),
        }
    }
}
impl std::error::Error for CacheError {}

pub trait KeyProtocol: Send + Sync + 'static {
    fn hash(&self, key: &[u8]) -> Result<u64, CacheError>;
    fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError>;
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

struct CallbackState<P> {
    protocol: P,
    error: Mutex<Option<CacheError>>,
}

fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: the C++ core passes the exact borrowed key slice supplied by
        // the current Rust operation; the callback does not retain this view.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

unsafe extern "C" fn hash_callback<P: KeyProtocol>(
    user: *mut c_void,
    data: *const u8,
    len: usize,
    out: *mut u64,
) -> c_int {
    let state = unsafe { &*(user.cast::<CallbackState<P>>()) };
    let result = catch_unwind(AssertUnwindSafe(|| state.protocol.hash(bytes(data, len))));
    match result {
        Ok(Ok(hash)) => {
            // SAFETY: the native caller supplies a valid output pointer.
            unsafe { *out = hash };
            STATUS_OK
        }
        Ok(Err(error)) => {
            *state
                .error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = Some(error);
            STATUS_CALLBACK_ERROR
        }
        Err(_) => {
            *state
                .error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = Some(CacheError::CallbackPanicked);
            STATUS_CALLBACK_ERROR
        }
    }
}

unsafe extern "C" fn equal_callback<P: KeyProtocol>(
    user: *mut c_void,
    left: *const u8,
    left_len: usize,
    right: *const u8,
    right_len: usize,
    out: *mut c_int,
) -> c_int {
    let state = unsafe { &*(user.cast::<CallbackState<P>>()) };
    let result = catch_unwind(AssertUnwindSafe(|| {
        state
            .protocol
            .equal(bytes(left, left_len), bytes(right, right_len))
    }));
    match result {
        Ok(Ok(equal)) => {
            // SAFETY: the native caller supplies a valid output pointer.
            unsafe { *out = i32::from(equal) };
            STATUS_OK
        }
        Ok(Err(error)) => {
            *state
                .error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = Some(error);
            STATUS_CALLBACK_ERROR
        }
        Err(_) => {
            *state
                .error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = Some(CacheError::CallbackPanicked);
            STATUS_CALLBACK_ERROR
        }
    }
}

unsafe extern "C" fn weak_alive_callback(weak: *mut c_void, out: *mut c_int) -> c_int {
    if weak.is_null() {
        return STATUS_CALLBACK_ERROR;
    }
    let cell = unsafe { &*(weak.cast::<WeakCell>()) };
    // SAFETY: the native caller supplies a valid output pointer.
    unsafe { *out = i32::from(cell.live.upgrade().is_some()) };
    STATUS_OK
}

unsafe extern "C" fn weak_retain_callback(_user: *mut c_void, weak: *mut c_void) {
    // SAFETY: every weak pointer was created from Arc::into_raw and remains
    // retained by the cache until its matching release.
    unsafe { Arc::increment_strong_count(weak.cast::<WeakCell>()) };
}
unsafe extern "C" fn weak_release_callback(_user: *mut c_void, weak: *mut c_void) {
    // SAFETY: this balances weak_retain or the initial Arc ownership.
    unsafe { drop(Arc::from_raw(weak.cast::<WeakCell>())) };
}

struct ValueCell {
    bytes: Vec<u8>,
}

unsafe extern "C" fn value_retain_callback(_user: *mut c_void, value: *mut c_void) {
    // SAFETY: values crossing the ABI are Arc<ValueCell> raw pointers.
    unsafe { Arc::increment_strong_count(value.cast::<ValueCell>()) };
}
unsafe extern "C" fn value_release_callback(_user: *mut c_void, value: *mut c_void) {
    // SAFETY: balances the initial Arc ownership or a native retain.
    unsafe { drop(Arc::from_raw(value.cast::<ValueCell>())) };
}

pub struct CacheValue(Arc<ValueCell>);
impl CacheValue {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(Arc::new(ValueCell {
            bytes: bytes.into(),
        }))
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.0.bytes
    }
    fn raw(&self) -> *mut c_void {
        Arc::as_ptr(&self.0).cast_mut().cast()
    }
    unsafe fn from_raw(raw: *mut c_void) -> Self {
        // SAFETY: lookup returns one owned Arc reference from value_retain.
        Self(unsafe { Arc::from_raw(raw.cast::<ValueCell>()) })
    }
}
impl Clone for CacheValue {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

struct WeakCell {
    live: Weak<()>,
}

pub struct WeakTarget {
    _live: Arc<()>,
}
pub struct WeakToken(Arc<WeakCell>);
impl WeakToken {
    pub fn new() -> (Self, WeakTarget) {
        let live = Arc::new(());
        let cell = Arc::new(WeakCell {
            live: Arc::downgrade(&live),
        });
        (Self(cell), WeakTarget { _live: live })
    }
    fn raw(&self) -> *mut c_void {
        Arc::as_ptr(&self.0).cast_mut().cast()
    }
}
impl Clone for WeakToken {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

pub struct CacheKey {
    bytes: Vec<u8>,
    weak: Option<WeakToken>,
}
impl CacheKey {
    pub fn strong(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            bytes: bytes.into(),
            weak: None,
        }
    }
    pub fn weak(bytes: impl Into<Vec<u8>>, token: WeakToken) -> Self {
        Self {
            bytes: bytes.into(),
            weak: Some(token),
        }
    }
    fn raw(&self) -> CacheKeyRaw {
        CacheKeyRaw {
            data: self.bytes.as_ptr(),
            len: self.bytes.len(),
            weak: self
                .weak
                .as_ref()
                .map_or(std::ptr::null_mut(), WeakToken::raw),
        }
    }
}

struct RawLibrary(NonNull<c_void>);
unsafe impl Send for RawLibrary {}
unsafe impl Sync for RawLibrary {}
impl RawLibrary {
    fn open(path: &Path) -> Result<Self, CacheError> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);
            // SAFETY: wide is NUL-terminated and valid for this call.
            let raw = unsafe { LoadLibraryW(wide.as_ptr()) };
            return NonNull::new(raw.cast()).map(Self).ok_or_else(|| {
                CacheError::Native(format!(
                    "failed to load {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                ))
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let mut bytes = path.as_os_str().as_bytes().to_vec();
            bytes.push(0);
            // SAFETY: bytes is NUL-terminated and valid for this call.
            let raw = unsafe { dlopen(bytes.as_ptr().cast(), RTLD_NOW | RTLD_LOCAL) };
            return NonNull::new(raw)
                .map(Self)
                .ok_or_else(|| CacheError::Native(format!("failed to load {}", path.display())));
        }
        #[allow(unreachable_code)]
        Err(CacheError::Native(
            "dynamic loading unsupported on this target".to_owned(),
        ))
    }
    unsafe fn symbol<T: Copy>(&self, name: &[u8]) -> Result<T, CacheError> {
        // SAFETY: caller supplies a NUL-terminated symbol and exact T ABI.
        let raw = unsafe {
            #[cfg(windows)]
            {
                GetProcAddress(self.0.as_ptr(), name.as_ptr())
            }
            #[cfg(unix)]
            {
                dlsym(self.0.as_ptr(), name.as_ptr().cast())
            }
        };
        let raw = NonNull::new(raw)
            .ok_or_else(|| CacheError::Native("cache API symbol missing".to_owned()))?;
        // SAFETY: symbol address has the exact requested function-pointer type.
        Ok(unsafe { std::mem::transmute_copy(&raw.as_ptr()) })
    }
}
impl Drop for RawLibrary {
    fn drop(&mut self) {
        // The config ABI is process-pinned; this combined module follows the
        // same rule so callbacks cannot outlive an unmapped native table.
        let _ = std::mem::replace(&mut self.0, NonNull::dangling());
    }
}

struct CacheLibrary {
    _library: RawLibrary,
    api: CacheApi,
}
unsafe impl Send for CacheLibrary {}
unsafe impl Sync for CacheLibrary {}

impl CacheLibrary {
    fn bundled() -> Result<Arc<Self>, CacheError> {
        static LIBRARY: OnceLock<Result<Arc<CacheLibrary>, CacheError>> = OnceLock::new();
        LIBRARY
            .get_or_init(|| Self::open(Path::new(env!("JAXLIB_CONFIG_LIBRARY"))))
            .clone()
    }
    fn open(path: &Path) -> Result<Arc<Self>, CacheError> {
        let library = RawLibrary::open(path)?;
        // SAFETY: the loaded artifact is trusted and exports the documented ABI.
        let entry: CacheApiEntry = unsafe { library.symbol(b"jax_cache_api\0")? };
        // SAFETY: entry has the exact C ABI and returns a static table.
        let ptr = unsafe { entry() };
        let ptr = NonNull::new(ptr.cast_mut())
            .ok_or_else(|| CacheError::Native("null cache API".to_owned()))?;
        // SAFETY: table is static while library is pinned.
        let api = unsafe { *ptr.as_ref() };
        if api.major != 0 || api.minor > 1 || api.struct_size < std::mem::size_of::<CacheApi>() {
            return Err(CacheError::Native("unsupported cache ABI".to_owned()));
        }
        Ok(Arc::new(Self {
            _library: library,
            api,
        }))
    }
}

pub struct NativeCache<P = BytesKeyProtocol> {
    library: Arc<CacheLibrary>,
    raw: NonNull<c_void>,
    state: Box<CallbackState<P>>,
    _weak: bool,
}
unsafe impl<P: KeyProtocol> Send for NativeCache<P> {}
unsafe impl<P: KeyProtocol> Sync for NativeCache<P> {}

impl NativeCache<BytesKeyProtocol> {
    pub fn strong(maxsize: i64) -> Result<Self, CacheError> {
        Self::new(BytesKeyProtocol, maxsize, false)
    }
    pub fn weak(maxsize: i64) -> Result<Self, CacheError> {
        Self::new(BytesKeyProtocol, maxsize, true)
    }
}
impl<P: KeyProtocol> NativeCache<P> {
    pub fn new(protocol: P, maxsize: i64, weak: bool) -> Result<Self, CacheError> {
        let library = CacheLibrary::bundled()?;
        let mut state = Box::new(CallbackState {
            protocol,
            error: Mutex::new(None),
        });
        let callbacks = CacheCallbacks {
            user: (&mut *state as *mut CallbackState<P>).cast(),
            hash: Some(hash_callback::<P>),
            equal: Some(equal_callback::<P>),
            weak_alive: Some(weak_alive_callback),
            weak_retain: Some(weak_retain_callback),
            weak_release: Some(weak_release_callback),
            value_retain: Some(value_retain_callback),
            value_release: Some(value_release_callback),
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: callback table and output pointer are valid for this call.
        let status = unsafe { (library.api.create)(&callbacks, maxsize, u8::from(weak), &mut raw) };
        if status != STATUS_OK {
            return Err(Self::error_from(&library.api, &state));
        }
        let raw = NonNull::new(raw)
            .ok_or_else(|| CacheError::Native("native cache returned null".to_owned()))?;
        Ok(Self {
            library,
            raw,
            state,
            _weak: weak,
        })
    }

    pub fn lookup(&self, key: &CacheKey) -> Result<Option<CacheValue>, CacheError> {
        let mut value = std::ptr::null_mut();
        let raw_key = key.raw();
        // SAFETY: native core borrows the key only for this call and returns an
        // owned value reference when successful.
        let status = unsafe { (self.library.api.lookup)(self.raw.as_ptr(), &raw_key, &mut value) };
        match status {
            STATUS_OK => Ok(Some(unsafe { CacheValue::from_raw(value) })),
            STATUS_NOT_FOUND => Ok(None),
            _ => Err(self.error()),
        }
    }

    pub fn insert(&self, key: &CacheKey, value: &CacheValue) -> Result<(), CacheError> {
        let raw_key = key.raw();
        // SAFETY: the native core retains the value before this call returns.
        let status = unsafe { (self.library.api.insert)(self.raw.as_ptr(), &raw_key, value.raw()) };
        if status == STATUS_OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }

    pub fn clear(&self) -> Result<(), CacheError> {
        // SAFETY: raw is owned until Drop and the API is pinned by library.
        let status = unsafe { (self.library.api.clear)(self.raw.as_ptr()) };
        if status == STATUS_OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }

    pub fn info(&self) -> Result<CacheInfo, CacheError> {
        let mut info = CacheInfo::default();
        // SAFETY: output points to initialized writable storage.
        let status = unsafe { (self.library.api.info)(self.raw.as_ptr(), &mut info) };
        if status == STATUS_OK {
            Ok(info)
        } else {
            Err(self.error())
        }
    }

    fn error(&self) -> CacheError {
        Self::error_from(&self.library.api, &self.state)
    }
    fn error_from(api: &CacheApi, state: &CallbackState<P>) -> CacheError {
        if let Some(error) = state
            .error
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take()
        {
            return error;
        }
        // SAFETY: last_error is a thread-local NUL-terminated native string.
        let message = unsafe { (api.last_error)() };
        let message = if message.is_null() {
            "unknown native cache error".to_owned()
        } else {
            unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned()
        };
        CacheError::Native(message)
    }
}

impl<P> Drop for NativeCache<P> {
    fn drop(&mut self) {
        // SAFETY: raw belongs to this cache and the library is kept alive.
        unsafe { (self.library.api.destroy)(self.raw.as_ptr()) };
    }
}

pub type StrongLruCache = NativeCache<BytesKeyProtocol>;
pub type WeakrefLruCache = NativeCache<BytesKeyProtocol>;
