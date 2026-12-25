//! Dynamic loading of the PJRT C API entry point.
//!
//! This module owns only the platform loader boundary. It does not select a
//! backend, call PJRT operations, or manufacture a fallback API table.

use std::ffi::c_void;
#[cfg(unix)]
use std::ffi::{CStr, c_char, c_int};
use std::fmt;
use std::marker::PhantomData;
use std::mem::{transmute, transmute_copy};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::pjrt_c_api::{PJRT_Api, PjrtAbiError, ValidatedApiPrefix, validate_api_ptr};

const GET_PJRT_API_SYMBOL: &[u8] = b"GetPjrtApi\0";

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;

/// An owned failure from opening, resolving, validating, or closing a PJRT
/// library.
#[derive(Debug)]
pub enum PjrtLoaderError {
    /// The path contains a NUL byte and cannot be passed to the OS loader.
    PathContainsNul { path: PathBuf },
    /// The current target has no loader implementation yet.
    UnsupportedPlatform,
    /// The operating system rejected the library.
    LibraryOpen {
        path: PathBuf,
        message: String,
        code: Option<i32>,
    },
    /// The library did not export the required C symbol.
    SymbolMissing {
        symbol: String,
        message: String,
        code: Option<i32>,
    },
    /// The returned API table failed prefix validation.
    Abi(PjrtAbiError),
    /// Closing the owned library handle failed.
    Close {
        path: PathBuf,
        message: String,
        code: Option<i32>,
    },
    /// An internal handle operation was attempted after explicit close.
    HandleClosed,
    /// The library still has an owned PJRT client/API lease.
    ActiveLeases { path: PathBuf },
}

impl fmt::Display for PjrtLoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PathContainsNul { path } => write!(f, "PJRT library path contains NUL: {path:?}"),
            Self::UnsupportedPlatform => {
                f.write_str("PJRT dynamic loading is unsupported on this target")
            }
            Self::LibraryOpen {
                path,
                message,
                code,
            } => {
                write!(f, "failed to open PJRT library {path:?}: {message}")?;
                if let Some(code) = code {
                    write!(f, " (os error {code})")?;
                }
                Ok(())
            }
            Self::SymbolMissing {
                symbol,
                message,
                code,
            } => {
                write!(f, "PJRT library does not export {symbol}(): {message}")?;
                if let Some(code) = code {
                    write!(f, " (os error {code})")?;
                }
                Ok(())
            }
            Self::Abi(error) => error.fmt(f),
            Self::Close {
                path,
                message,
                code,
            } => {
                write!(f, "failed to close PJRT library {path:?}: {message}")?;
                if let Some(code) = code {
                    write!(f, " (os error {code})")?;
                }
                Ok(())
            }
            Self::HandleClosed => f.write_str("PJRT library handle is already closed"),
            Self::ActiveLeases { path } => write!(
                f,
                "cannot close PJRT library {path:?} while a native client lease is active"
            ),
        }
    }
}

impl std::error::Error for PjrtLoaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Abi(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtAbiError> for PjrtLoaderError {
    fn from(error: PjrtAbiError) -> Self {
        Self::Abi(error)
    }
}

/// A PJRT API view whose validity is tied to the owning loader borrow.
///
/// The view contains a raw pointer only for future, explicitly mapped PJRT
/// operations. It does not expose a Rust reference to the foreign vtable.
/// The shared state also permits a successfully-created client to retain a
/// strong DSO lease after this temporary view is dropped.
#[derive(Clone)]
pub struct PjrtApi<'owner> {
    pointer: NonNull<PJRT_Api>,
    metadata: ValidatedApiPrefix,
    state: Weak<LibraryState>,
    _lease: Option<Arc<LibraryState>>,
    _owner: PhantomData<&'owner PjrtApiLoader>,
}

// SAFETY: The pointed-to `PJRT_Api` table is immutable after `GetPjrtApi`
// returns, and `state`/`_lease` use `Arc`/`Weak` over a `Send + Sync`
// `LibraryState` keeping the library mapped while any owned lease exists.
unsafe impl Send for PjrtApi<'_> {}
unsafe impl Sync for PjrtApi<'_> {}

impl<'owner> PjrtApi<'owner> {
    /// Return the copied version and size metadata.
    pub fn metadata(&self) -> ValidatedApiPrefix {
        self.metadata
    }

    /// Return the API pointer for a future explicitly audited operation.
    ///
    /// The pointer is valid only while this view's loader borrow remains live.
    pub fn as_ptr(&self) -> *const PJRT_Api {
        self.pointer.as_ptr()
    }

    /// Clone this API pointer together with its DSO lease for an owned native
    /// operation. The shared state keeps the library mapped until the final
    /// lease is dropped.
    pub(crate) fn owned(&self) -> PjrtApi<'static> {
        PjrtApi {
            pointer: self.pointer,
            metadata: self.metadata,
            state: Weak::clone(&self.state),
            _lease: Some(
                self.state
                    .upgrade()
                    .expect("an API view can only be owned while its loader is open"),
            ),
            _owner: PhantomData,
        }
    }
}

/// An owned dynamic-library handle and validated PJRT API prefix.
///
/// This type intentionally has no `Clone`, `Copy`, `Send`, or `Sync` promise.
/// The native plugin must remain loaded for the API pointer's entire lifetime.
#[derive(Debug)]
pub struct PjrtApiLoader {
    library: LibraryHandle,
    api: NonNull<PJRT_Api>,
    metadata: ValidatedApiPrefix,
    _not_send_sync: PhantomData<*mut ()>,
}

impl PjrtApiLoader {
    /// Open `path`, resolve `GetPjrtApi`, call it once, and validate its known
    /// prefix. No PJRT operation is called.
    ///
    /// # Safety
    ///
    /// The caller must provide a trusted library whose exported
    /// `GetPjrtApi` symbol has exactly the pinned `unsafe extern "C" fn() ->
    /// *const PJRT_Api` ABI, cannot let a Rust panic or C++ exception unwind
    /// across that boundary, and returns a live, correctly aligned PJRT table.
    /// The outer and nested prefix scalar fields must be initialized and remain
    /// readable for the library handle's lifetime. The returned table and all
    /// future function pointers must remain valid until the loader is closed;
    /// this adapter does not make an arbitrary DLL safe or retain a foreign
    /// Rust reference.
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self, PjrtLoaderError> {
        let path = path.as_ref().to_path_buf();
        let library = LibraryHandle::open(&path)?;
        let symbol = library.symbol(GET_PJRT_API_SYMBOL)?;

        // SAFETY: The symbol name is the PJRT C ABI entry point. The caller is
        // responsible for loading a trusted native library whose exported
        // function has this exact signature. The returned pointer is validated
        // before it is retained, and no function pointer is invoked afterward.
        let get_api: unsafe extern "C" fn() -> *const PJRT_Api = unsafe { transmute(symbol) };
        // SAFETY: The same trusted-library contract covers the C entry point.
        let api_pointer = unsafe { get_api() };
        let api = NonNull::new(api_pointer as *mut PJRT_Api)
            .ok_or(PjrtLoaderError::Abi(PjrtAbiError::NullApiPointer))?;
        // SAFETY: `get_api` returned a pointer to a C PJRT table. Validation
        // reads only the declared, known prefix and copies scalar metadata.
        let metadata = unsafe { validate_api_ptr(api.as_ptr()) }?;

        Ok(Self {
            library,
            api,
            metadata,
            _not_send_sync: PhantomData,
        })
    }

    /// Return copied ABI metadata that remains valid after this loader closes.
    pub fn metadata(&self) -> ValidatedApiPrefix {
        self.metadata
    }

    /// Borrow an API view tied to this loader's lifetime.
    ///
    /// Copied [`Self::metadata`] remains available after close, but no raw API
    /// view can be created once the native library handle is closed.
    pub fn api(&self) -> Result<PjrtApi<'_>, PjrtLoaderError> {
        if self
            .library
            .state
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_none()
        {
            return Err(PjrtLoaderError::HandleClosed);
        }
        Ok(PjrtApi {
            pointer: self.api,
            metadata: self.metadata,
            state: Arc::downgrade(&self.library.state),
            _lease: None,
            _owner: PhantomData,
        })
    }

    /// Resolve a caller-declared function pointer from the still-open module.
    ///
    /// The returned pointer does not hold a loader lease. It remains callable
    /// after this loader is dropped only when another owned PJRT object retains
    /// the same library state. The symbol name must be NUL-terminated and the
    /// caller must choose `T` with the exact exported C ABI.
    ///
    /// # Safety
    ///
    /// The caller must provide a trusted module and an exact function-pointer
    /// type for the requested symbol. The returned pointer must not be called
    /// after the final library lease is dropped.
    pub unsafe fn symbol<T: Copy>(&self, symbol: &[u8]) -> Result<T, PjrtLoaderError> {
        let address = self.library.symbol(symbol)?;
        // SAFETY: The caller promises that `T` is the exact function-pointer
        // ABI exported by this symbol. Copying the pointer does not invoke it.
        Ok(unsafe { transmute_copy(&address) })
    }

    /// Explicitly close the library. On a close error ownership is retained
    /// so the caller can retry; a successful close clears the handle.
    ///
    /// ```compile_fail
    /// # use jaxlib::pjrt_loader::PjrtApiLoader;
    /// let mut loader = unsafe { PjrtApiLoader::load("plugin.dll") }.unwrap();
    /// let view = loader.api().unwrap();
    /// let _ = loader.close();
    /// let _ = view.metadata();
    /// ```
    pub fn close(&mut self) -> Result<(), PjrtLoaderError> {
        self.library.close()
    }

    /// Pin this loaded native library for the remainder of the process so
    /// [`Self::close`] and [`Drop`] do not unload it via `dlclose`/`FreeLibrary`.
    ///
    /// Needed for real XLA PJRT plugins (such as `pjrt_c_api_cpu_plugin.so`)
    /// whose static C++ destructors can fault during dynamic unload.
    pub fn pin_for_process(&self) {
        self.library.state.pinned.store(true, Ordering::Release);
    }

    /// Return whether this library is pinned for the process lifetime.
    pub fn is_pinned(&self) -> bool {
        self.library.state.pinned.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct LibraryState {
    raw: Mutex<Option<NonNull<c_void>>>,
    path: PathBuf,
    pinned: AtomicBool,
}

// SAFETY: `raw` is protected by `Mutex` and released only when the sole
// `Arc<LibraryState>` owner closes or drops it; `pinned` is `AtomicBool`;
// `path` is immutable.
unsafe impl Send for LibraryState {}
unsafe impl Sync for LibraryState {}

impl Drop for LibraryState {
    fn drop(&mut self) {
        if self.pinned.load(Ordering::Acquire) {
            return;
        }
        let raw = self
            .raw
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(raw) = raw {
            let _ = release_platform_handle(raw);
        }
    }
}

#[derive(Debug)]
struct LibraryHandle {
    state: Arc<LibraryState>,
}

#[derive(Debug)]
struct CloseFailure {
    message: String,
    code: Option<i32>,
}

impl LibraryHandle {
    #[allow(clippy::needless_return)]
    fn open(path: &Path) -> Result<Self, PjrtLoaderError> {
        #[cfg(windows)]
        {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            if wide.contains(&0) {
                return Err(PjrtLoaderError::PathContainsNul {
                    path: path.to_path_buf(),
                });
            }
            wide.push(0);
            // SAFETY: `wide` is NUL-terminated and lives through the call.
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            let raw = NonNull::new(handle.cast()).ok_or_else(|| {
                let error = std::io::Error::last_os_error();
                PjrtLoaderError::LibraryOpen {
                    path: path.to_path_buf(),
                    message: error.to_string(),
                    code: error.raw_os_error(),
                }
            })?;
            return Ok(Self {
                state: Arc::new(LibraryState {
                    raw: Mutex::new(Some(raw)),
                    path: path.to_path_buf(),
                    pinned: AtomicBool::new(false),
                }),
            });
        }

        #[cfg(unix)]
        {
            let bytes = path.as_os_str().as_bytes();
            if bytes.contains(&0) {
                return Err(PjrtLoaderError::PathContainsNul {
                    path: path.to_path_buf(),
                });
            }
            let mut nul_terminated = bytes.to_vec();
            nul_terminated.push(0);
            // SAFETY: The path is NUL-terminated and valid for this call.
            let handle = unsafe { dlopen(nul_terminated.as_ptr().cast(), RTLD_NOW | RTLD_LOCAL) };
            let raw = NonNull::new(handle).ok_or_else(|| PjrtLoaderError::LibraryOpen {
                path: path.to_path_buf(),
                message: unix_dlerror_copy()
                    .unwrap_or_else(|| "unknown dynamic-loader error".to_owned()),
                code: None,
            })?;
            return Ok(Self {
                state: Arc::new(LibraryState {
                    raw: Mutex::new(Some(raw)),
                    path: path.to_path_buf(),
                    pinned: AtomicBool::new(false),
                }),
            });
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = path;
            Err(PjrtLoaderError::UnsupportedPlatform)
        }
    }

    #[allow(clippy::needless_return)]
    fn symbol(&self, symbol: &[u8]) -> Result<*mut c_void, PjrtLoaderError> {
        let Some(raw) = *self
            .state
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        else {
            return Err(PjrtLoaderError::HandleClosed);
        };
        #[cfg(windows)]
        {
            // SAFETY: `raw` is an open module and `symbol` is NUL-terminated.
            let address = unsafe { GetProcAddress(raw.as_ptr(), symbol.as_ptr()) };
            let error = if address.is_null() {
                Some(std::io::Error::last_os_error())
            } else {
                None
            };
            return NonNull::new(address).map_or_else(
                || {
                    Err(PjrtLoaderError::SymbolMissing {
                        symbol: String::from_utf8_lossy(
                            symbol.strip_suffix(&[0]).unwrap_or(symbol),
                        )
                        .into_owned(),
                        message: error.as_ref().map_or_else(String::new, ToString::to_string),
                        code: error.as_ref().and_then(std::io::Error::raw_os_error),
                    })
                },
                |address| Ok(address.as_ptr()),
            );
        }

        #[cfg(unix)]
        {
            // POSIX requires clearing any stale diagnostic before dlsym and
            // reading it immediately afterward.
            unsafe { dlerror() };
            // SAFETY: `raw` is an open DSO and `symbol` is NUL-terminated.
            let address = unsafe { dlsym(raw.as_ptr(), symbol.as_ptr().cast()) };
            let error = unix_dlerror_copy();
            return NonNull::new(address).map_or_else(
                || {
                    Err(PjrtLoaderError::SymbolMissing {
                        symbol: String::from_utf8_lossy(
                            symbol.strip_suffix(&[0]).unwrap_or(symbol),
                        )
                        .into_owned(),
                        message: error.unwrap_or_else(|| "unknown dynamic-loader error".to_owned()),
                        code: None,
                    })
                },
                |address| Ok(address.as_ptr()),
            );
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = (raw, symbol);
            Err(PjrtLoaderError::UnsupportedPlatform)
        }
    }

    #[allow(clippy::needless_return)]
    fn close(&mut self) -> Result<(), PjrtLoaderError> {
        if self.state.pinned.load(Ordering::Acquire) {
            return Ok(());
        }
        if Arc::strong_count(&self.state) > 1 {
            return Err(PjrtLoaderError::ActiveLeases {
                path: self.state.path.clone(),
            });
        }
        self.close_with(release_platform_handle)
    }

    fn close_with<F>(&mut self, mut release: F) -> Result<(), PjrtLoaderError>
    where
        F: FnMut(NonNull<c_void>) -> Result<(), CloseFailure>,
    {
        let Some(raw) = *self
            .state
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        else {
            return Ok(());
        };
        if let Err(error) = release(raw) {
            return Err(PjrtLoaderError::Close {
                path: self.state.path.clone(),
                message: error.message,
                code: error.code,
            });
        }
        *self
            .state
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(())
    }
}

impl Drop for LibraryHandle {
    fn drop(&mut self) {
        if Arc::strong_count(&self.state) == 1 {
            let _ = self.close();
        }
    }
}

#[cfg(windows)]
fn release_platform_handle(raw: NonNull<c_void>) -> Result<(), CloseFailure> {
    // SAFETY: `raw` came from LoadLibraryW and is released exactly once by the
    // sole LibraryHandle owner.
    if unsafe { FreeLibrary(raw.as_ptr()) } == 0 {
        let error = std::io::Error::last_os_error();
        Err(CloseFailure {
            message: error.to_string(),
            code: error.raw_os_error(),
        })
    } else {
        Ok(())
    }
}

#[cfg(unix)]
fn release_platform_handle(raw: NonNull<c_void>) -> Result<(), CloseFailure> {
    // SAFETY: `raw` came from dlopen and is released exactly once by the sole
    // LibraryHandle owner.
    if unsafe { dlclose(raw.as_ptr()) } != 0 {
        Err(CloseFailure {
            message: unix_dlerror_copy()
                .unwrap_or_else(|| "unknown dynamic-loader error".to_owned()),
            code: None,
        })
    } else {
        Ok(())
    }
}

#[cfg(not(any(unix, windows)))]
fn release_platform_handle(_raw: NonNull<c_void>) -> Result<(), CloseFailure> {
    Err(CloseFailure {
        message: "PJRT dynamic loading is unsupported on this target".to_owned(),
        code: None,
    })
}

#[cfg(windows)]
pub(crate) type Hmodule = *mut c_void;

// Shared with the configuration loader so the crate declares each platform
// symbol exactly once.
#[cfg(windows)]
unsafe extern "system" {
    pub(crate) fn LoadLibraryW(name: *const u16) -> Hmodule;
    pub(crate) fn GetProcAddress(module: Hmodule, name: *const u8) -> *mut c_void;
    pub(crate) fn FreeLibrary(module: Hmodule) -> i32;
}

#[cfg(unix)]
pub(crate) const RTLD_NOW: c_int = 2;
#[cfg(all(unix, target_vendor = "apple"))]
pub(crate) const RTLD_LOCAL: c_int = 4;
#[cfg(all(unix, not(target_vendor = "apple")))]
pub(crate) const RTLD_LOCAL: c_int = 0;

#[cfg(unix)]
unsafe extern "C" {
    pub(crate) fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub(crate) fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub(crate) fn dlclose(handle: *mut c_void) -> c_int;
    pub(crate) fn dlerror() -> *const c_char;
}

#[cfg(unix)]
fn unix_dlerror_copy() -> Option<String> {
    // SAFETY: `dlerror` returns a process-owned message pointer valid until the
    // next loader call; it is copied immediately.
    let message = unsafe { dlerror() };
    if message.is_null() {
        None
    } else {
        // SAFETY: POSIX specifies a NUL-terminated diagnostic string.
        Some(
            unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

#[cfg(all(test, windows, target_env = "gnu"))]
mod tests {
    use super::{CloseFailure, PjrtApiLoader};
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn failed_injected_close_retains_real_fixture_handle_for_retry() {
        let compiler = std::env::var_os("CC").expect("CC must name the fixture compiler");
        let compiler = PathBuf::from(compiler);
        let target = Command::new(&compiler)
            .arg("-dumpmachine")
            .output()
            .expect("probe fixture compiler");
        assert!(target.status.success());
        assert_eq!(
            String::from_utf8_lossy(&target.stdout).trim(),
            "x86_64-w64-mingw32"
        );

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .join("target")
            .join(format!(
                "pjrt-loader-state-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("system clock")
                    .as_nanos()
            ));
        std::fs::create_dir_all(&root).expect("create state-test output");
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native/tests/pjrt_loader_valid.c");
        let library = root.join("pjrt_loader_valid.dll");
        let output = Command::new(&compiler)
            .args(["-shared"])
            .arg(source)
            .arg("-o")
            .arg(&library)
            .output()
            .expect("compile state-test fixture");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );

        // SAFETY: The fixture is compiled from the pinned C header and exports
        // the trusted GetPjrtApi C ABI used by this test.
        let mut loader = unsafe { PjrtApiLoader::load(&library) }.expect("load real fixture");
        let mut injected_calls = 0;
        let error = loader
            .library
            .close_with(|_| {
                injected_calls += 1;
                Err(CloseFailure {
                    message: "injected close failure".to_owned(),
                    code: Some(1234),
                })
            })
            .expect_err("injected close must fail");
        assert_eq!(injected_calls, 1);
        assert!(
            loader
                .library
                .state
                .raw
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some(),
            "failed close must retain ownership"
        );
        assert!(error.to_string().contains("injected close failure"));
        assert!(loader.api().is_ok(), "failed close must preserve API view");

        loader.close().expect("real retry close must succeed");
        assert!(
            loader
                .library
                .state
                .raw
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_none(),
            "successful close clears ownership"
        );
        assert!(matches!(
            loader.api(),
            Err(super::PjrtLoaderError::HandleClosed)
        ));
        std::fs::remove_file(&library).expect("unloaded fixture must be removable");
        std::fs::remove_dir(&root).expect("remove exact state-test output");
    }
}
