//! Rust bindings for the extracted Python-free strong LRU cache engine.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

#[cfg(windows)]
use crate::pjrt_loader::{GetProcAddress, LoadLibraryW};
#[cfg(unix)]
use crate::pjrt_loader::{RTLD_LOCAL, RTLD_NOW, dlopen, dlsym};

const OK: c_int = 0;
const NOT_FOUND: c_int = 1;
const CALLBACK_ERROR: c_int = -1;
thread_local! { static CALLBACK_ERRORS: RefCell<Vec<CacheError>> = const { RefCell::new(Vec::new()) }; }
fn push_callback_error(error: CacheError) {
    CALLBACK_ERRORS.with(|errors| errors.borrow_mut().push(error));
}
fn take_callback_error() -> Option<CacheError> {
    CALLBACK_ERRORS.with(|errors| errors.borrow_mut().pop())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeKeyView {
    context: *mut c_void,
    kwnames: *const *const c_void,
    kwnames_len: usize,
    args: *const *const c_void,
    args_len: usize,
    treedef: *mut c_void,
    has_treedef: c_int,
}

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
    key_hash: Option<unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut u64) -> c_int>,
    weak_hash:
        Option<unsafe extern "C" fn(*mut c_void, *const *const c_void, usize, *mut u64) -> c_int>,
    object_equal:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_int) -> c_int>,
    object_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    object_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    compute_key:
        Option<unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut *mut c_void) -> c_int>,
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
    lookup_key: unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut *mut c_void) -> c_int,
    insert_key: unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut c_void) -> c_int,
    call_key: unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut *mut c_void) -> c_int,
    create_weak: unsafe extern "C" fn(*const Callbacks, i64, u32, *mut *mut c_void) -> c_int,
    destroy_weak: unsafe extern "C" fn(*mut c_void),
    lookup_weak: unsafe extern "C" fn(
        *mut c_void,
        *const NativeKeyView,
        *const *const c_void,
        usize,
        *mut *mut c_void,
    ) -> c_int,
    insert_weak: unsafe extern "C" fn(
        *mut c_void,
        *const NativeKeyView,
        *const *const c_void,
        usize,
        *mut c_void,
    ) -> c_int,
    call_weak: unsafe extern "C" fn(
        *mut c_void,
        *const NativeKeyView,
        *const *const c_void,
        usize,
        *mut *mut c_void,
    ) -> c_int,
    expire_weak: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,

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

struct State<P> {
    protocol: P,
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
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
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
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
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
            push_callback_error(error);
            CALLBACK_ERROR
        }
        Err(_) => {
            push_callback_error(CacheError::CallbackPanicked);
            CALLBACK_ERROR
        }
    }
}

struct ValueCell {
    bytes: Vec<u8>,
}
unsafe fn object_bytes<'a>(object: *mut c_void) -> &'a [u8] {
    unsafe { &(*object.cast::<ValueCell>()).bytes }
}

unsafe extern "C" fn key_hash_cb<P: KeyProtocol>(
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
unsafe extern "C" fn weak_hash_cb<P: KeyProtocol>(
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
            .map(|object| unsafe { object_bytes((*object).cast_mut()) })
            .collect::<Vec<_>>();
        state.protocol.weak_hash(&bytes)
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
unsafe extern "C" fn object_equal_cb<P: KeyProtocol>(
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

unsafe extern "C" fn compute_key_cb<P: KeyProtocol>(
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
            let cell = Arc::new(ValueCell { bytes: result });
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

pub struct CacheObject(Arc<ValueCell>);
impl CacheObject {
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
}
impl Clone for CacheObject {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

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
    fn native_parts(&self) -> NativeKeyParts {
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
struct NativeKeyParts {
    context: *mut c_void,
    kwnames: Vec<*mut c_void>,
    args: Vec<*mut c_void>,
    treedef: *mut c_void,
}
impl NativeKeyParts {
    fn view(&self) -> NativeKeyView {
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
    weak_keys: Vec<CacheObject>,
    strong: StructuredCacheKey,
}
impl WeakStructuredCacheKey {
    pub fn new(weak_keys: Vec<CacheObject>, strong: StructuredCacheKey) -> Self {
        Self { weak_keys, strong }
    }
    fn native_parts(&self) -> NativeWeakParts {
        NativeWeakParts {
            strong: self.strong.native_parts(),
            weak_keys: self.weak_keys.iter().map(CacheObject::raw).collect(),
        }
    }
}
struct NativeWeakParts {
    strong: NativeKeyParts,
    weak_keys: Vec<*mut c_void>,
}
impl NativeWeakParts {
    fn weak_slice(&self) -> *const *const c_void {
        self.weak_keys.as_ptr().cast()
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
        if api.major != 0 || api.minor < 4 || api.struct_size < std::mem::size_of::<Api>() {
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
    fn error_from(api: &Api) -> CacheError {
        if let Some(error) = take_callback_error() {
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
pub struct WeakLruCache<P = BytesKeyProtocol> {
    library: Arc<Loaded>,
    raw: NonNull<c_void>,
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
            object_equal: Some(object_equal_cb::<P>),
            object_retain: Some(retain_cb),
            object_release: Some(release_cb),
            compute_key: Some(compute_key_cb::<P>),
        };
        let mut raw = std::ptr::null_mut();
        let status =
            unsafe { (library.api.create_weak)(&callbacks, maxsize, num_shards, &mut raw) };
        if status != OK {
            return Err(StrongLruCache::<P>::error_from(&library.api));
        }
        let raw = NonNull::new(raw)
            .ok_or_else(|| CacheError::Native("native weak cache returned null".into()))?;
        Ok(Self {
            library,
            raw,
            _state: state,
        })
    }
    pub fn insert_structured(
        &self,
        key: &WeakStructuredCacheKey,
        value: &CacheValue,
    ) -> Result<(), CacheError> {
        let parts = key.native_parts();
        let view = parts.strong.view();
        let status = unsafe {
            (self.library.api.insert_weak)(
                self.raw.as_ptr(),
                &view,
                parts.weak_slice(),
                parts.weak_keys.len(),
                value.raw(),
            )
        };
        if status == OK {
            Ok(())
        } else {
            Err(self.error())
        }
    }
    pub fn lookup_structured(
        &self,
        key: &WeakStructuredCacheKey,
    ) -> Result<Option<CacheValue>, CacheError> {
        let parts = key.native_parts();
        let view = parts.strong.view();
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            (self.library.api.lookup_weak)(
                self.raw.as_ptr(),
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
        let status = unsafe {
            (self.library.api.call_weak)(
                self.raw.as_ptr(),
                &view,
                parts.weak_slice(),
                parts.weak_keys.len(),
                &mut raw,
            )
        };
        if status == OK {
            Ok(unsafe { CacheValue::from_raw(raw) })
        } else {
            Err(self.error())
        }
    }
    pub fn expire(&self, weak_key: &CacheObject) -> Result<(), CacheError> {
        let status = unsafe { (self.library.api.expire_weak)(self.raw.as_ptr(), weak_key.raw()) };
        if status == OK {
            Ok(())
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
    fn error(&self) -> CacheError {
        StrongLruCache::<P>::error_from(&self.library.api)
    }
}
impl<P> Drop for WeakLruCache<P> {
    fn drop(&mut self) {
        unsafe { (self.library.api.destroy_weak)(self.raw.as_ptr()) };
    }
}
impl<P> Drop for StrongLruCache<P> {
    fn drop(&mut self) {
        unsafe { (self.library.api.destroy)(self.raw.as_ptr()) };
    }
}
