//! The native cache C ABI: callback table, entries, library loading.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

#[cfg(windows)]
use crate::pjrt_loader::{GetProcAddress, LoadLibraryW};
#[cfg(unix)]
use crate::pjrt_loader::{RTLD_LOCAL, RTLD_NOW, dlopen, dlsym};

use super::errors::{CacheError, take_callback_error};

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NativeKeyView {
    pub(crate) context: *mut c_void,
    pub(crate) kwnames: *const *const c_void,
    pub(crate) kwnames_len: usize,
    pub(crate) args: *const *const c_void,
    pub(crate) args_len: usize,
    pub(crate) treedef: *mut c_void,
    pub(crate) has_treedef: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Callbacks {
    pub(crate) user: *mut c_void,
    pub(crate) hash: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u64) -> c_int>,
    pub(crate) equal: Option<
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize, *mut c_int) -> c_int,
    >,
    pub(crate) value_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) value_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) compute:
        Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void) -> c_int>,
    pub(crate) key_hash:
        Option<unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut u64) -> c_int>,
    pub(crate) weak_hash:
        Option<unsafe extern "C" fn(*mut c_void, *const *const c_void, usize, *mut u64) -> c_int>,
    pub(crate) weak_equal:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_int) -> c_int>,
    pub(crate) weak_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) weak_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) object_equal:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_int) -> c_int>,
    pub(crate) object_retain: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) object_release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) compute_key:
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
pub(crate) struct Api {
    pub(crate) struct_size: usize,
    pub(crate) major: u32,
    pub(crate) minor: u32,
    pub(crate) create_strong:
        unsafe extern "C" fn(*const Callbacks, i64, u32, *mut *mut c_void) -> c_int,
    pub(crate) destroy: unsafe extern "C" fn(*mut c_void),
    pub(crate) lookup:
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void) -> c_int,
    pub(crate) insert: unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut c_void) -> c_int,
    pub(crate) call: unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void) -> c_int,
    pub(crate) lookup_key:
        unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut *mut c_void) -> c_int,
    pub(crate) insert_key:
        unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut c_void) -> c_int,
    pub(crate) call_key:
        unsafe extern "C" fn(*mut c_void, *const NativeKeyView, *mut *mut c_void) -> c_int,
    pub(crate) create_weak:
        unsafe extern "C" fn(*const Callbacks, i64, u32, *mut *mut c_void) -> c_int,
    pub(crate) destroy_weak: unsafe extern "C" fn(*mut c_void),
    pub(crate) lookup_weak: unsafe extern "C" fn(
        *mut c_void,
        *const NativeKeyView,
        *const *const c_void,
        usize,
        *mut *mut c_void,
    ) -> c_int,
    pub(crate) insert_weak: unsafe extern "C" fn(
        *mut c_void,
        *const NativeKeyView,
        *const *const c_void,
        usize,
        *mut c_void,
        *mut c_int,
    ) -> c_int,
    pub(crate) call_weak: unsafe extern "C" fn(
        *mut c_void,
        *const NativeKeyView,
        *const *const c_void,
        usize,
        *mut *mut c_void,
        *mut c_int,
    ) -> c_int,
    pub(crate) expire_weak: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,

    pub(crate) clear_weak: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) clear: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) info: unsafe extern "C" fn(*mut c_void, *mut CacheInfo) -> c_int,
    pub(crate) last_error: unsafe extern "C" fn() -> *const c_char,
}
type ApiEntry = unsafe extern "C" fn() -> *const Api;

pub(crate) struct Library(NonNull<c_void>);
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
pub(crate) struct Loaded {
    _library: Library,
    pub(crate) api: Api,
}
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}
impl Loaded {
    pub(crate) fn bundled() -> Result<Arc<Self>, CacheError> {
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
        if api.major != 0 || api.minor < 7 || api.struct_size < std::mem::size_of::<Api>() {
            return Err(CacheError::Native("unsupported cache ABI".into()));
        }
        Ok(Arc::new(Self {
            _library: library,
            api,
        }))
    }
}

pub(crate) fn error_from(api: &Api) -> CacheError {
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
