//! Rust bindings for the extracted Python-free strong LRU cache engine.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(windows)]
use crate::pjrt_loader::{GetProcAddress, LoadLibraryW};
#[cfg(unix)]
use crate::pjrt_loader::{RTLD_LOCAL, RTLD_NOW, dlopen, dlsym};

const OK: c_int = 0;
const NOT_FOUND: c_int = 1;
const CALLBACK_ERROR: c_int = -1;

#[repr(C)]
#[derive(Clone, Copy)]
struct Callbacks {
    user: *mut c_void,
    hash: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u64) -> c_int>,
    equal: Option<
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize, *mut c_int) -> c_int,
    >,
    value_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    value_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    compute: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void) -> c_int>,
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
struct Api {
    struct_size: usize,
    major: u32,
    minor: u32,
    create_strong: unsafe extern "C" fn(*const Callbacks, i64, u32, *mut *mut c_void) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void),
    lookup: unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void) -> c_int,
    insert: unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut c_void) -> c_int,
    call: unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void) -> c_int,
    clear: unsafe extern "C" fn(*mut c_void) -> c_int,
    info: unsafe extern "C" fn(*mut c_void, *mut CacheInfo) -> c_int,
    last_error: unsafe extern "C" fn() -> *const c_char,
}
type ApiEntry = unsafe extern "C" fn() -> *const Api;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CacheError {
    Native(String),
    Callback(String),
    CallbackPanicked,
}
impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(s) => write!(f, "native cache error: {s}"),
            Self::Callback(s) => write!(f, "cache callback error: {s}"),
            Self::CallbackPanicked => f.write_str("cache callback panicked"),
        }
    }
}
impl std::error::Error for CacheError {}

pub trait KeyProtocol: Send + Sync + 'static {
    fn hash(&self, key: &[u8]) -> Result<u64, CacheError>;
    fn equal(&self, left: &[u8], right: &[u8]) -> Result<bool, CacheError>;
    fn compute(&self, _key: &[u8]) -> Result<Vec<u8>, CacheError> {
        Err(CacheError::Native(
            "cache compute callback is not configured".into(),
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

struct State<P> {
    protocol: P,
    error: Mutex<Option<CacheError>>,
}
fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}
unsafe extern "C" fn hash_cb<P: KeyProtocol>(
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
            *state.error.lock().unwrap_or_else(|p| p.into_inner()) = Some(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            *state.error.lock().unwrap_or_else(|p| p.into_inner()) =
                Some(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
unsafe extern "C" fn equal_cb<P: KeyProtocol>(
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
            *state.error.lock().unwrap_or_else(|p| p.into_inner()) = Some(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            *state.error.lock().unwrap_or_else(|p| p.into_inner()) =
                Some(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}
unsafe extern "C" fn compute_cb<P: KeyProtocol>(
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
            let cell = Arc::new(ValueCell { bytes: result });
            unsafe { *out = Arc::into_raw(cell).cast_mut().cast() };
            OK
        }
        Ok(Err(error)) => {
            *state.error.lock().unwrap_or_else(|p| p.into_inner()) = Some(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            *state.error.lock().unwrap_or_else(|p| p.into_inner()) =
                Some(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}

struct ValueCell {
    bytes: Vec<u8>,
}
unsafe extern "C" fn retain_cb(_user: *mut c_void, value: *mut c_void) {
    unsafe { Arc::increment_strong_count(value.cast::<ValueCell>()) };
}
unsafe extern "C" fn release_cb(_user: *mut c_void, value: *mut c_void) {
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
    unsafe fn from_raw(value: *mut c_void) -> Self {
        Self(unsafe { Arc::from_raw(value.cast::<ValueCell>()) })
    }
}
impl Clone for CacheValue {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

pub struct CacheKey(Vec<u8>);
impl CacheKey {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(bytes.into())
    }
}

struct Library(NonNull<c_void>);
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Library {
    fn open(path: &Path) -> Result<Self, CacheError> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let mut name: Vec<u16> = path.as_os_str().encode_wide().collect();
            name.push(0);
            let raw = unsafe { LoadLibraryW(name.as_ptr()) };
            return NonNull::new(raw.cast())
                .map(Self)
                .ok_or_else(|| CacheError::Native(format!("failed to load {}", path.display())));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let mut name = path.as_os_str().as_bytes().to_vec();
            name.push(0);
            let raw = unsafe { dlopen(name.as_ptr().cast(), RTLD_NOW | RTLD_LOCAL) };
            return NonNull::new(raw)
                .map(Self)
                .ok_or_else(|| CacheError::Native(format!("failed to load {}", path.display())));
        }
        #[allow(unreachable_code)]
        Err(CacheError::Native("dynamic loading unsupported".into()))
    }
    unsafe fn symbol<T: Copy>(&self, name: &[u8]) -> Result<T, CacheError> {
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
            .ok_or_else(|| CacheError::Native("cache API symbol missing".into()))?;
        Ok(unsafe { std::mem::transmute_copy(&raw.as_ptr()) })
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        let _ = std::mem::replace(&mut self.0, NonNull::dangling());
    }
}
struct Loaded {
    _library: Library,
    api: Api,
}
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}
impl Loaded {
    fn bundled() -> Result<Arc<Self>, CacheError> {
        static LIB: OnceLock<Result<Arc<Loaded>, CacheError>> = OnceLock::new();
        LIB.get_or_init(|| Self::open(Path::new(env!("JAXLIB_CONFIG_LIBRARY"))))
            .clone()
    }
    fn open(path: &Path) -> Result<Arc<Self>, CacheError> {
        let library = Library::open(path)?;
        let entry: ApiEntry = unsafe { library.symbol(b"jax_cache_api\0")? };
        let ptr = NonNull::new(unsafe { entry() }.cast_mut())
            .ok_or_else(|| CacheError::Native("null cache API".into()))?;
        let api = unsafe { *ptr.as_ref() };
        if api.major != 0 || api.minor < 2 || api.struct_size < std::mem::size_of::<Api>() {
            return Err(CacheError::Native("unsupported cache ABI".into()));
        }
        Ok(Arc::new(Self {
            _library: library,
            api,
        }))
    }
}

pub struct StrongLruCache<P = BytesKeyProtocol> {
    library: Arc<Loaded>,
    raw: NonNull<c_void>,
    state: Box<State<P>>,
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
        let mut state = Box::new(State {
            protocol,
            error: Mutex::new(None),
        });
        let callbacks = Callbacks {
            user: (&mut *state as *mut State<P>).cast(),
            hash: Some(hash_cb::<P>),
            equal: Some(equal_cb::<P>),
            value_retain: Some(retain_cb),
            value_release: Some(release_cb),
            compute: Some(compute_cb::<P>),
        };
        let mut raw = std::ptr::null_mut();
        let status =
            unsafe { (library.api.create_strong)(&callbacks, maxsize, num_shards, &mut raw) };
        if status != OK {
            return Err(Self::error_from(&library.api, &state));
        }
        let raw = NonNull::new(raw)
            .ok_or_else(|| CacheError::Native("native cache returned null".into()))?;
        Ok(Self {
            library,
            raw,
            state,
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
        Self::error_from(&self.library.api, &self.state)
    }
    fn error_from(api: &Api, state: &State<P>) -> CacheError {
        if let Some(error) = state.error.lock().unwrap_or_else(|p| p.into_inner()).take() {
            return error;
        }
        let ptr = unsafe { (api.last_error)() };
        if ptr.is_null() {
            CacheError::Native("unknown native cache error".into())
        } else {
            CacheError::Native(
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned(),
            )
        }
    }
}
impl<P> Drop for StrongLruCache<P> {
    fn drop(&mut self) {
        unsafe { (self.library.api.destroy)(self.raw.as_ptr()) };
    }
}
