//! Python-free Rust bindings for the configuration C ABI.
//!
//! The native side splits the original `config.cc` into a nanobind-free core
//! (`config_core`), which owns process-wide registration order and per-thread
//! overrides, and an immutable function table published by `config_c_api`.
//! This module binds that table and owns every value it hands across the ABI.
//!
//! Values are opaque to the native core: it stores a pointer and calls the
//! `retain`/`release` operations from [`VALUE_OPS`]. Here a value is an
//! `Arc`-owned payload of arbitrary `Any + Send + Sync` type, so identity is
//! stable across the boundary and the payload type stays with the caller.

use std::any::Any;
use std::error::Error;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

#[cfg(windows)]
use crate::pjrt_loader::{GetProcAddress, LoadLibraryW};
#[cfg(unix)]
use crate::pjrt_loader::{RTLD_LOCAL, RTLD_NOW, dlopen, dlsym};

pub const API_MAJOR: u32 = 0;
pub const API_MINOR: u32 = 1;

pub const STATUS_OK: i32 = 0;
pub const STATUS_NEED_CAPACITY: i32 = 1;
pub const STATUS_INVALID_KEY: i32 = -1;
pub const STATUS_ARITY: i32 = -2;
pub const STATUS_INVALID_ARGUMENT: i32 = -3;
pub const STATUS_INTERNAL: i32 = -4;

/// Opaque value owned by the embedding runtime (this crate).
#[repr(C)]
pub struct JaxConfigValue {
    _private: [u8; 0],
}

#[repr(C)]
pub struct JaxConfigValueOps {
    pub retain: unsafe extern "C" fn(value: *mut JaxConfigValue) -> *mut JaxConfigValue,
    pub release: unsafe extern "C" fn(value: *mut JaxConfigValue),
}

/// A borrowed value pointer plus its lifetime operations. A null `value` is the
/// native "unset" sentinel.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JaxConfigHandle {
    pub value: *mut JaxConfigValue,
    pub ops: *const JaxConfigValueOps,
}

/// Snapshot selectors; discriminants match `JaxConfigSnapshotKind`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum SnapshotKind {
    Jit = 0,
    Trace = 1,
    JaxprEqnCtx = 2,
}

/// The native function table. Field order and types mirror `JaxConfigApi`.
#[repr(C)]
pub struct JaxConfigApi {
    pub struct_size: usize,
    pub major: u32,
    pub minor: u32,
    pub register_config: unsafe extern "C" fn(
        name: *const c_char,
        value: JaxConfigHandle,
        include_in_jit_key: u8,
        include_in_trace_context: u8,
        include_in_jaxpr_eqn_ctx: u8,
        out_key: *mut i32,
    ) -> i32,
    pub count: unsafe extern "C" fn() -> usize,
    pub name: unsafe extern "C" fn(key: i32) -> *const c_char,
    pub last_error: unsafe extern "C" fn() -> *const c_char,
    pub get: unsafe extern "C" fn(key: i32, out: *mut JaxConfigHandle) -> i32,
    pub get_global: unsafe extern "C" fn(key: i32, out: *mut JaxConfigHandle) -> i32,
    pub get_local:
        unsafe extern "C" fn(key: i32, out: *mut JaxConfigHandle, out_is_set: *mut u8) -> i32,
    pub set_global: unsafe extern "C" fn(key: i32, value: JaxConfigHandle) -> i32,
    pub set_local: unsafe extern "C" fn(key: i32, value: JaxConfigHandle, is_set: u8) -> i32,
    pub swap_local: unsafe extern "C" fn(
        key: i32,
        value: JaxConfigHandle,
        is_set: u8,
        out_previous: *mut JaxConfigHandle,
        out_previous_is_set: *mut u8,
    ) -> i32,
    pub snapshot_len: unsafe extern "C" fn(kind: u32, out_len: *mut usize) -> i32,
    pub snapshot: unsafe extern "C" fn(
        kind: u32,
        out: *mut JaxConfigHandle,
        capacity: usize,
        out_len: *mut usize,
    ) -> i32,
    pub snapshot_names: unsafe extern "C" fn(
        kind: u32,
        out: *mut *const c_char,
        capacity: usize,
        out_len: *mut usize,
    ) -> i32,
    pub swap_local_jaxpr_eqn_ctx: unsafe extern "C" fn(
        values: *const JaxConfigHandle,
        len: usize,
        out_previous: *mut JaxConfigHandle,
        out_capacity: usize,
    ) -> i32,
    pub set_local_jaxpr_eqn_ctx:
        unsafe extern "C" fn(values: *const JaxConfigHandle, len: usize) -> i32,
    pub visit_values: unsafe extern "C" fn(
        key: i32,
        user: *mut c_void,
        visit: Option<unsafe extern "C" fn(user: *mut c_void, value: *mut JaxConfigValue) -> c_int>,
    ) -> i32,
    pub clear_values: unsafe extern "C" fn(key: i32) -> i32,
}

struct ConfigValuePayload(Box<dyn Any + Send + Sync>);

unsafe extern "C" fn retain_value(value: *mut JaxConfigValue) -> *mut JaxConfigValue {
    let raw = value.cast::<ConfigValuePayload>();
    // SAFETY: non-null values crossing this ABI were created by `ConfigValue::new`
    // from `Arc::into_raw` of this exact payload type.
    unsafe { Arc::increment_strong_count(raw) };
    value
}

unsafe extern "C" fn release_value(value: *mut JaxConfigValue) {
    let raw = value.cast::<ConfigValuePayload>();
    // SAFETY: the matching creation or `retain` added the reference dropped here.
    drop(unsafe { Arc::from_raw(raw) });
}

static VALUE_OPS: JaxConfigValueOps = JaxConfigValueOps {
    retain: retain_value,
    release: release_value,
};

/// An owned reference to a configuration value.
///
/// Cloning adds a native reference; dropping releases it. Native identity is the
/// payload address, so clones stay the same value.
///
/// `Send + Sync`: the payload is `Box<dyn Any + Send + Sync>` inside an `Arc`
/// with atomic reference counting, and the only native operations invoked on it
/// are the atomic retain/release pair. Values therefore carry no thread-local
/// state; a value installed in one thread's override may be read, cloned, or
/// dropped from another thread.
pub struct ConfigValue {
    ptr: NonNull<JaxConfigValue>,
    ops: NonNull<JaxConfigValueOps>,
}

// `ConfigValuePayload` is `Any + Send + Sync`, and the callbacks only retain or
// release its atomic `Arc` allocation. The opaque handle is therefore safe to
// move and share while the process-pinned ABI remains loaded.
unsafe impl Send for ConfigValue {}
unsafe impl Sync for ConfigValue {}

impl ConfigValue {
    /// Wraps an arbitrary payload as a native value.
    pub fn new<T: Any + Send + Sync>(value: T) -> Self {
        let payload = Arc::new(ConfigValuePayload(Box::new(value)));
        // SAFETY: `Arc::into_raw` never yields a null pointer.
        let ptr = unsafe { NonNull::new_unchecked(Arc::into_raw(payload) as *mut JaxConfigValue) };
        Self {
            ptr,
            ops: NonNull::from(&VALUE_OPS),
        }
    }

    /// The native handle for this value.
    pub fn handle(&self) -> JaxConfigHandle {
        JaxConfigHandle {
            value: self.ptr.as_ptr(),
            ops: self.ops.as_ptr(),
        }
    }

    /// Address identity of the underlying allocation.
    pub fn identity(&self) -> *const JaxConfigValue {
        self.ptr.as_ptr()
    }

    /// Downcasts the payload when it has type `T`.
    pub fn payload<T: Any>(&self) -> Option<&T> {
        if !std::ptr::eq(self.ops.as_ptr(), &raw const VALUE_OPS) {
            return None;
        }
        // SAFETY: `ptr` came from `Arc<ConfigValuePayload>`, which stays alive
        // while this reference exists, and the ops tag proves this is the
        // allocation layout created by `ConfigValue::new`.
        let payload = unsafe { &*self.ptr.as_ptr().cast::<ConfigValuePayload>() };
        payload.0.downcast_ref::<T>()
    }
}

impl Clone for ConfigValue {
    fn clone(&self) -> Self {
        // SAFETY: retaining preserves the allocation and its ops.
        unsafe { (self.ops.as_ref().retain)(self.ptr.as_ptr()) };
        Self {
            ptr: self.ptr,
            ops: self.ops,
        }
    }
}

impl Drop for ConfigValue {
    fn drop(&mut self) {
        // SAFETY: this drops exactly the reference owned by `self`.
        unsafe { (self.ops.as_ref().release)(self.ptr.as_ptr()) };
    }
}

impl fmt::Debug for ConfigValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ConfigValue")
            .field("identity", &self.ptr.as_ptr())
            .finish_non_exhaustive()
    }
}

/// Owning conversion from a native handle.
///
/// # Safety
///
/// `handle.value` must be a new reference owned by the caller, carrying the ops
/// that created it.
unsafe fn take_handle(handle: JaxConfigHandle) -> Option<ConfigValue> {
    let ptr = NonNull::new(handle.value)?;
    let ops = NonNull::new(handle.ops.cast_mut())?;
    Some(ConfigValue { ptr, ops })
}

const fn unset_handle() -> JaxConfigHandle {
    JaxConfigHandle {
        value: std::ptr::null_mut(),
        ops: std::ptr::null(),
    }
}

/// Errors from the configuration ABI and its loader.
#[derive(Debug)]
pub enum ConfigApiError {
    /// The table is smaller or newer than this binding supports.
    IncompatibleApi { detail: String },
    /// A native call failed; `message` is the native diagnostic.
    Call { code: i32, message: String },
    /// A required exported symbol is missing.
    SymbolMissing { symbol: String },
    /// A call succeeded but returned the unset sentinel where a value was
    /// required; snapshot entries stay aligned with their names only if every
    /// entry carries a value.
    UnsetValue { context: String },
    /// The shared library could not be opened.
    LibraryOpen { path: PathBuf, message: String },
    /// The library handle was already closed.
    HandleClosed,
    /// A path embedded a NUL byte.
    PathContainsNul { path: PathBuf },
    /// Dynamic loading is not implemented for this platform.
    UnsupportedPlatform,
}

impl fmt::Display for ConfigApiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IncompatibleApi { detail } => {
                write!(formatter, "incompatible config ABI: {detail}")
            }
            Self::Call { code, message } => {
                write!(formatter, "config call failed ({code}): {message}")
            }
            Self::SymbolMissing { symbol } => write!(formatter, "missing config symbol: {symbol}"),
            Self::UnsetValue { context } => {
                write!(
                    formatter,
                    "unset config value where one was required: {context}"
                )
            }
            Self::LibraryOpen { path, message } => {
                write!(
                    formatter,
                    "cannot open config library {}: {message}",
                    path.display()
                )
            }
            Self::HandleClosed => formatter.write_str("config library handle is closed"),
            Self::PathContainsNul { path } => {
                write!(
                    formatter,
                    "config library path contains NUL: {}",
                    path.display()
                )
            }
            Self::UnsupportedPlatform => {
                formatter.write_str("dynamic loading is unsupported on this platform")
            }
        }
    }
}

impl Error for ConfigApiError {}

/// Validated view of the native function table.
///
/// `Send + Sync`: the table is immutable for its lifetime, and the native core
/// serializes its own registration, global storage, and thread-state registry.
/// Thread-local overrides still belong to the calling thread, which is exactly
/// the native semantic.
pub struct ConfigApi {
    raw: &'static JaxConfigApi,
}

impl ConfigApi {
    /// Validates a table pointer.
    ///
    /// # Safety
    ///
    /// `raw` must point to a live `JaxConfigApi` for the rest of the process
    /// whose `struct_size` bytes are readable.
    pub unsafe fn from_raw(raw: *const JaxConfigApi) -> Result<Self, ConfigApiError> {
        let raw = NonNull::new(raw.cast_mut()).ok_or_else(|| ConfigApiError::IncompatibleApi {
            detail: "null function table".to_owned(),
        })?;
        // SAFETY: the caller guarantees the table is readable.
        let raw: &'static JaxConfigApi = unsafe { raw.as_ref() };
        if raw.struct_size < std::mem::size_of::<JaxConfigApi>() {
            return Err(ConfigApiError::IncompatibleApi {
                detail: format!(
                    "table reports {} bytes, binding needs {}",
                    raw.struct_size,
                    std::mem::size_of::<JaxConfigApi>()
                ),
            });
        }
        if raw.major != API_MAJOR || raw.minor > API_MINOR {
            return Err(ConfigApiError::IncompatibleApi {
                detail: format!("table version {}.{}", raw.major, raw.minor),
            });
        }
        Ok(Self { raw })
    }

    fn last_error(&self) -> String {
        // SAFETY: the ABI returns a borrowed, NUL-terminated, thread-local string
        // that stays valid until the next call on this thread.
        unsafe { CStr::from_ptr((self.raw.last_error)()) }
            .to_string_lossy()
            .into_owned()
    }

    fn check(&self, status: i32) -> Result<(), ConfigApiError> {
        if status == STATUS_OK {
            return Ok(());
        }
        Err(ConfigApiError::Call {
            code: status,
            message: self.last_error(),
        })
    }

    /// Registers an option and returns its native key.
    pub fn register(
        &self,
        name: &str,
        default: &ConfigValue,
        include_in_jit_key: bool,
        include_in_trace_context: bool,
        include_in_jaxpr_eqn_ctx: bool,
    ) -> Result<i32, ConfigApiError> {
        let name = CString::new(name).map_err(|_| ConfigApiError::Call {
            code: STATUS_INVALID_ARGUMENT,
            message: "configuration name contains NUL".to_owned(),
        })?;
        let mut key = -1;
        // SAFETY: `name` outlives the call and `key` is a valid out-pointer.
        let status = unsafe {
            (self.raw.register_config)(
                name.as_ptr(),
                default.handle(),
                u8::from(include_in_jit_key),
                u8::from(include_in_trace_context),
                u8::from(include_in_jaxpr_eqn_ctx),
                &raw mut key,
            )
        };
        self.check(status)?;
        Ok(key)
    }

    /// Number of registered options.
    pub fn count(&self) -> usize {
        // SAFETY: the table entry takes no arguments.
        unsafe { (self.raw.count)() }
    }

    /// Registered name for `key`.
    pub fn name(&self, key: i32) -> Option<String> {
        // SAFETY: the pointer is null or a process-lifetime C string owned by
        // the native core.
        let ptr = unsafe { (self.raw.name)(key) };
        if ptr.is_null() {
            return None;
        }
        Some(
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

impl ConfigApi {
    fn take(&self, status: i32, handle: JaxConfigHandle) -> Result<ConfigValue, ConfigApiError> {
        self.check(status)?;
        // SAFETY: a successful call returns a new reference.
        unsafe { take_handle(handle) }.ok_or_else(|| ConfigApiError::UnsetValue {
            context: "value query".to_owned(),
        })
    }

    /// Thread-local value when set, otherwise the global value.
    pub fn get(&self, key: i32) -> Result<ConfigValue, ConfigApiError> {
        let mut handle = unset_handle();
        // SAFETY: `handle` is a valid out-pointer.
        let status = unsafe { (self.raw.get)(key, &raw mut handle) };
        self.take(status, handle)
    }

    /// Global value.
    pub fn get_global(&self, key: i32) -> Result<ConfigValue, ConfigApiError> {
        let mut handle = unset_handle();
        // SAFETY: `handle` is a valid out-pointer.
        let status = unsafe { (self.raw.get_global)(key, &raw mut handle) };
        self.take(status, handle)
    }

    /// Thread-local value, or `None` when the thread-local entry is unset.
    pub fn get_local(&self, key: i32) -> Result<Option<ConfigValue>, ConfigApiError> {
        let mut handle = unset_handle();
        let mut is_set = 0_u8;
        // SAFETY: both out-pointers are valid for the call.
        let status = unsafe { (self.raw.get_local)(key, &raw mut handle, &raw mut is_set) };
        self.check(status)?;
        if is_set == 0 {
            return Ok(None);
        }
        // SAFETY: a set local slot returns a new reference.
        Ok(unsafe { take_handle(handle) })
    }

    /// Sets the global value.
    pub fn set_global(&self, key: i32, value: &ConfigValue) -> Result<(), ConfigApiError> {
        // SAFETY: the handle keeps its reference for the duration of the call.
        let status = unsafe { (self.raw.set_global)(key, value.handle()) };
        self.check(status)
    }

    /// Sets or clears the thread-local value.
    pub fn set_local(&self, key: i32, value: Option<&ConfigValue>) -> Result<(), ConfigApiError> {
        let (handle, is_set) = match value {
            Some(value) => (value.handle(), 1_u8),
            None => (unset_handle(), 0_u8),
        };
        // SAFETY: the handle is valid for the call when set.
        let status = unsafe { (self.raw.set_local)(key, handle, is_set) };
        self.check(status)
    }

    /// Installs a thread-local value and returns the previous state.
    pub fn swap_local(
        &self,
        key: i32,
        value: Option<&ConfigValue>,
    ) -> Result<Option<ConfigValue>, ConfigApiError> {
        let (handle, is_set) = match value {
            Some(value) => (value.handle(), 1_u8),
            None => (unset_handle(), 0_u8),
        };
        let mut previous = unset_handle();
        let mut previous_is_set = 0_u8;
        // SAFETY: the handle is valid and both out-pointers are writable.
        let status = unsafe {
            (self.raw.swap_local)(
                key,
                handle,
                is_set,
                &raw mut previous,
                &raw mut previous_is_set,
            )
        };
        self.check(status)?;
        if previous_is_set == 0 {
            return Ok(None);
        }
        // SAFETY: a set previous slot returns a new reference.
        Ok(unsafe { take_handle(previous) })
    }

    /// Length of a snapshot family.
    pub fn snapshot_len(&self, kind: SnapshotKind) -> Result<usize, ConfigApiError> {
        let mut len = 0_usize;
        // SAFETY: `len` is a valid out-pointer.
        let status = unsafe { (self.raw.snapshot_len)(kind as u32, &raw mut len) };
        self.check(status)?;
        Ok(len)
    }

    /// Ordered values for a snapshot family, each a new reference.
    pub fn snapshot(&self, kind: SnapshotKind) -> Result<Vec<ConfigValue>, ConfigApiError> {
        let capacity = self.snapshot_len(kind)?;
        let mut handles = vec![unset_handle(); capacity];
        let mut written = 0_usize;
        // SAFETY: the buffer holds `capacity` handles.
        let status = unsafe {
            (self.raw.snapshot)(
                kind as u32,
                handles.as_mut_ptr(),
                capacity,
                &raw mut written,
            )
        };
        if status == STATUS_NEED_CAPACITY {
            return Err(ConfigApiError::Call {
                code: status,
                message: format!("snapshot grew past {capacity} entries during the call"),
            });
        }
        self.check(status)?;
        handles.truncate(written);
        let mut values = Vec::with_capacity(written);
        for (index, handle) in handles.into_iter().enumerate() {
            // SAFETY: each written entry is a new reference.
            let value =
                unsafe { take_handle(handle) }.ok_or_else(|| ConfigApiError::UnsetValue {
                    context: format!("{kind:?} snapshot entry {index}"),
                })?;
            values.push(value);
        }
        Ok(values)
    }

    /// Names parallel to [`ConfigApi::snapshot`].
    pub fn snapshot_names(&self, kind: SnapshotKind) -> Result<Vec<String>, ConfigApiError> {
        let mut len = 0_usize;
        // SAFETY: `len` is a valid out-pointer; a null buffer reports the size.
        let status = unsafe {
            (self.raw.snapshot_names)(kind as u32, std::ptr::null_mut(), 0, &raw mut len)
        };
        if status != STATUS_OK && status != STATUS_NEED_CAPACITY {
            return Err(ConfigApiError::Call {
                code: status,
                message: self.last_error(),
            });
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut names = vec![std::ptr::null(); len];
        // SAFETY: the buffer holds `len` pointers.
        let status = unsafe {
            (self.raw.snapshot_names)(kind as u32, names.as_mut_ptr(), len, &raw mut len)
        };
        self.check(status)?;
        names.truncate(len);
        Ok(names
            .into_iter()
            .map(|ptr| {
                if ptr.is_null() {
                    String::new()
                } else {
                    // SAFETY: names are borrowed, process-lifetime C strings.
                    unsafe { CStr::from_ptr(ptr) }
                        .to_string_lossy()
                        .into_owned()
                }
            })
            .collect())
    }

    /// Exact-arity thread-local context swap.
    pub fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: &[Option<&ConfigValue>],
    ) -> Result<Vec<Option<ConfigValue>>, ConfigApiError> {
        let handles = to_handles(values);
        let mut previous = vec![unset_handle(); handles.len()];
        // SAFETY: both buffers have the reported length.
        let status = unsafe {
            (self.raw.swap_local_jaxpr_eqn_ctx)(
                handles.as_ptr(),
                handles.len(),
                previous.as_mut_ptr(),
                previous.len(),
            )
        };
        self.check(status)?;
        Ok(previous
            .into_iter()
            // SAFETY: each entry is a new reference or the unset sentinel.
            .map(|handle| unsafe { take_handle(handle) })
            .collect())
    }

    /// Exact-arity thread-local context installation.
    pub fn set_local_jaxpr_eqn_ctx(
        &self,
        values: &[Option<&ConfigValue>],
    ) -> Result<(), ConfigApiError> {
        let handles = to_handles(values);
        // SAFETY: the buffer has the reported length.
        let status = unsafe { (self.raw.set_local_jaxpr_eqn_ctx)(handles.as_ptr(), handles.len()) };
        self.check(status)
    }
}

fn to_handles(values: &[Option<&ConfigValue>]) -> Vec<JaxConfigHandle> {
    values
        .iter()
        .map(|value| value.map_or_else(unset_handle, ConfigValue::handle))
        .collect()
}

/// A loaded shared library that exports `jax_config_api`.
///
/// The config core is process-global and owns native TLS state, so this loader
/// pins the module for the process lifetime. There is intentionally no safe
/// unload operation: a registration or thread-local value may outlive any
/// particular Rust owner. The operating system releases the module at exit.
pub struct ConfigLibrary {
    _pinned_library: NativeLibrary,
    api: ConfigApi,
}

// The table is immutable after loading and the native core serializes global
// state while using compiler TLS for local state. The module is never unloaded.
unsafe impl Send for ConfigLibrary {}
unsafe impl Sync for ConfigLibrary {}

impl ConfigLibrary {
    /// The shared library built by this crate's Python-free native build step.
    ///
    /// This is a Cargo build artifact path, not a relocatable installation
    /// contract. Packagers should provide an explicit deployed path to [`open`].
    pub fn bundled_path() -> &'static Path {
        Path::new(env!("JAXLIB_CONFIG_LIBRARY"))
    }

    /// Loads the shared library built for the current Cargo target, preferring
    /// `JAXLIB_CONFIG_LIBRARY` at runtime so prebuilt SDK bundles remain relocatable.
    pub fn open_bundled() -> Result<Self, ConfigApiError> {
        if let Some(path) = std::env::var_os("JAXLIB_CONFIG_LIBRARY")
            && !path.is_empty()
        {
            return Self::open(Path::new(&path));
        }
        Self::open(Self::bundled_path())
    }

    /// Loads `path` and validates the exported table.
    pub fn open(path: &Path) -> Result<Self, ConfigApiError> {
        let handle = NativeLibrary::open(path)?;
        // SAFETY: the caller supplies a library that exports the documented
        // entry point; the table it returns is static while the library loads.
        let symbol = unsafe { handle.symbol(b"jax_config_api\0") }?;
        // SAFETY: `jax_config_api` has this exact C signature.
        let entry: unsafe extern "C" fn() -> *const JaxConfigApi =
            unsafe { std::mem::transmute(symbol) };
        let raw = unsafe { entry() };
        // SAFETY: the table is static for the lifetime of the loaded library.
        let api = unsafe { ConfigApi::from_raw(raw) }?;
        Ok(Self {
            _pinned_library: handle,
            api,
        })
    }

    /// The validated function table.
    pub fn api(&self) -> &ConfigApi {
        &self.api
    }

    /// Resolves the guard table from this same pinned native library.
    ///
    /// The returned table is valid for the process lifetime because
    /// ConfigLibrary deliberately never unloads its native module.
    pub fn guard_api(&self) -> Result<crate::guard::GuardApi, ConfigApiError> {
        // SAFETY: the symbol is resolved from the same live module that owns
        // this configuration API; the export has the exact table-entry ABI.
        let symbol = unsafe { self._pinned_library.symbol(b"jax_guard_api\0") }?;
        let entry: unsafe extern "C" fn() -> *const crate::guard::JaxGuardApi =
            unsafe { std::mem::transmute(symbol) };
        // SAFETY: the native entry returns its process-lifetime immutable table.
        let raw = unsafe { entry() };
        // SAFETY: the loaded module remains pinned for the process lifetime.
        unsafe { crate::guard::GuardApi::from_raw(raw) }.map_err(|error| ConfigApiError::Call {
            code: crate::guard::STATUS_INTERNAL,
            message: error.to_string(),
        })
    }
}

/// Minimal platform loader with the same error reporting as the PJRT loader.
struct NativeLibrary {
    raw: Option<NonNull<c_void>>,
}

impl NativeLibrary {
    #[allow(clippy::needless_return)]
    fn open(path: &Path) -> Result<Self, ConfigApiError> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            if wide.contains(&0) {
                return Err(ConfigApiError::PathContainsNul {
                    path: path.to_path_buf(),
                });
            }
            wide.push(0);
            // SAFETY: `wide` is NUL-terminated and lives through the call.
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            let raw = NonNull::new(handle.cast()).ok_or_else(|| ConfigApiError::LibraryOpen {
                path: path.to_path_buf(),
                message: std::io::Error::last_os_error().to_string(),
            })?;
            return Ok(Self { raw: Some(raw) });
        }

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let mut bytes = path.as_os_str().as_bytes().to_vec();
            if bytes.contains(&0) {
                return Err(ConfigApiError::PathContainsNul {
                    path: path.to_path_buf(),
                });
            }
            bytes.push(0);
            // SAFETY: the path is NUL-terminated and valid for this call.
            let handle = unsafe { dlopen(bytes.as_ptr().cast(), RTLD_NOW | RTLD_LOCAL) };
            let raw = NonNull::new(handle).ok_or_else(|| ConfigApiError::LibraryOpen {
                path: path.to_path_buf(),
                message: "dlopen failed".to_owned(),
            })?;
            return Ok(Self { raw: Some(raw) });
        }

        #[cfg(not(any(windows, unix)))]
        {
            let _ = path;
            Err(ConfigApiError::UnsupportedPlatform)
        }
    }

    /// # Safety
    ///
    /// `symbol` must be NUL-terminated and name a symbol with the expected
    /// signature for the loaded library.
    #[allow(clippy::needless_return)]
    unsafe fn symbol(&self, symbol: &[u8]) -> Result<*mut c_void, ConfigApiError> {
        let Some(raw) = self.raw else {
            return Err(ConfigApiError::HandleClosed);
        };
        let name = String::from_utf8_lossy(symbol)
            .trim_end_matches('\0')
            .to_owned();

        #[cfg(windows)]
        {
            // SAFETY: `raw` is an open module and `symbol` is NUL-terminated.
            let address = unsafe { GetProcAddress(raw.as_ptr(), symbol.as_ptr()) };
            return NonNull::new(address)
                .map(NonNull::as_ptr)
                .ok_or(ConfigApiError::SymbolMissing { symbol: name });
        }

        #[cfg(unix)]
        {
            // SAFETY: `raw` is an open library and `symbol` is NUL-terminated.
            let address = unsafe { dlsym(raw.as_ptr(), symbol.as_ptr().cast()) };
            return NonNull::new(address)
                .map(NonNull::as_ptr)
                .ok_or(ConfigApiError::SymbolMissing { symbol: name });
        }

        #[cfg(not(any(windows, unix)))]
        Err(ConfigApiError::UnsupportedPlatform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct ForeignPayload {
        drops: Arc<AtomicUsize>,
    }

    unsafe extern "C" fn retain_foreign(value: *mut JaxConfigValue) -> *mut JaxConfigValue {
        // SAFETY: the test allocation is an Arc<ForeignPayload> and uses the
        // foreign ops table for every retain/release operation.
        unsafe { Arc::increment_strong_count(value.cast::<ForeignPayload>()) };
        value
    }

    unsafe extern "C" fn release_foreign(value: *mut JaxConfigValue) {
        // SAFETY: this balances the Arc reference represented by `value`.
        let payload = unsafe { Arc::from_raw(value.cast::<ForeignPayload>()) };
        if Arc::strong_count(&payload) == 1 {
            payload.drops.fetch_add(1, Ordering::SeqCst);
        }
        drop(payload);
    }

    static FOREIGN_OPS: JaxConfigValueOps = JaxConfigValueOps {
        retain: retain_foreign,
        release: release_foreign,
    };

    #[test]
    fn payload_rejects_foreign_ops_without_leaking_or_downcasting() {
        let drops = Arc::new(AtomicUsize::new(0));
        let foreign = Arc::new(ForeignPayload {
            drops: Arc::clone(&drops),
        });
        let ptr = unsafe { NonNull::new_unchecked(Arc::into_raw(foreign) as *mut JaxConfigValue) };
        let value = ConfigValue {
            ptr,
            ops: NonNull::from(&FOREIGN_OPS),
        };

        assert!(value.payload::<String>().is_none());
        let clone = value.clone();
        assert!(clone.payload::<ForeignPayload>().is_none());
        drop(value);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(clone);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
