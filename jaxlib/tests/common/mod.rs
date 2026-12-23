#![allow(dead_code)]

use std::ffi::c_void;
#[cfg(unix)]
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

/// Reserve a process-unique fixture directory before compiling into it.
///
/// The timestamp is only entropy. `create_dir` is the ownership check, and the
/// atomic sequence handles Windows clocks that report the same value to
/// parallel test threads.
pub fn unique_fixture_root(prefix: &str) -> PathBuf {
    let target = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .join("target");
    std::fs::create_dir_all(&target).expect("create fixture target directory");
    let process = std::process::id();
    loop {
        let sequence = NEXT_FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let root = target.join(format!("{prefix}-{process}-{timestamp}-{sequence}"));
        match std::fs::create_dir(&root) {
            Ok(()) => return root,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => panic!(
                "create fixture output directory {}: {error}",
                root.display()
            ),
        }
    }
}

pub const fn shared_lib_ext() -> &'static str {
    if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

pub fn c_compiler() -> PathBuf {
    let compiler = std::env::var_os("CC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "gcc" } else { "cc" }));
    #[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
    {
        let probe = Command::new(&compiler)
            .arg("-dumpmachine")
            .output()
            .expect("probe configured fixture compiler target");
        assert!(probe.status.success(), "CC -dumpmachine failed");
        assert_eq!(
            String::from_utf8_lossy(&probe.stdout).trim(),
            "x86_64-w64-mingw32",
            "Windows GNU fixtures require the x86_64-w64-mingw32 compiler"
        );
    }
    compiler
}

pub fn cxx_compiler() -> PathBuf {
    if let Some(cxx) = std::env::var_os("CXX") {
        return PathBuf::from(cxx);
    }
    #[cfg(windows)]
    if let Some(cc) = std::env::var_os("CC") {
        let sibling = PathBuf::from(cc).with_file_name("g++.exe");
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from(if cfg!(windows) { "g++" } else { "c++" })
}

pub fn compile_c_fixture(source: &Path, output: &Path, extra_args: &[&str]) {
    let compiler = c_compiler();
    let mut command = Command::new(&compiler);
    command.args(extra_args).arg("-shared");
    if cfg!(unix) {
        command.arg("-fPIC");
    }
    let result = command
        .arg(source)
        .arg("-o")
        .arg(output)
        .output()
        .unwrap_or_else(|error| panic!("spawn C fixture compiler {:?}: {error}", compiler));
    assert!(
        result.status.success(),
        "C fixture failed ({}):\n{}",
        source.display(),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(target_vendor = "apple")]
const RTLD_LOCAL: c_int = 4;
#[cfg(all(unix, not(target_vendor = "apple")))]
const RTLD_LOCAL: c_int = 0;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
fn unix_dlerror() -> String {
    // SAFETY: `dlerror` returns NULL or a NUL-terminated error string valid
    // until the next dynamic-loader call; we copy it immediately.
    let message = unsafe { dlerror() };
    if message.is_null() {
        "unknown dynamic-loader error".to_owned()
    } else {
        // SAFETY: POSIX guarantees a NUL-terminated C string.
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    }
}

pub struct DynamicLibrary {
    handle: *mut c_void,
}

impl DynamicLibrary {
    pub fn open(path: &Path) -> Self {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `wide` is NUL-terminated and `path` points to a test fixture DSO.
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            assert!(
                !handle.is_null(),
                "LoadLibraryW failed for {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
            Self { handle }
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let c_path = CString::new(path.as_os_str().as_bytes())
                .expect("fixture library path must not contain interior NUL");
            // SAFETY: `c_path` is NUL-terminated and points to a test fixture DSO.
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            assert!(
                !handle.is_null(),
                "dlopen failed for {}: {}",
                path.display(),
                unix_dlerror()
            );
            Self { handle }
        }
    }

    pub unsafe fn symbol<T: Copy>(&self, name: &[u8]) -> T {
        assert!(
            name.ends_with(&[0]) && !name[..name.len() - 1].contains(&0),
            "symbol name must be NUL-terminated with no interior NUL: {name:?}"
        );
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*mut c_void>(),
            "symbol target type must be pointer-sized"
        );
        #[cfg(windows)]
        let pointer = {
            // SAFETY: `self.handle` is an open module and `name` is NUL-terminated.
            let pointer = unsafe { GetProcAddress(self.handle, name.as_ptr()) };
            assert!(
                !pointer.is_null(),
                "fixture symbol missing: {:?}",
                String::from_utf8_lossy(&name[..name.len() - 1])
            );
            pointer
        };
        #[cfg(unix)]
        let pointer = {
            // SAFETY: Clear any stale dlerror state before dlsym per POSIX.
            unsafe { dlerror() };
            // SAFETY: `self.handle` is an open DSO and `name` is NUL-terminated.
            let pointer = unsafe { dlsym(self.handle, name.as_ptr().cast()) };
            assert!(
                !pointer.is_null(),
                "fixture symbol missing {:?}: {}",
                String::from_utf8_lossy(&name[..name.len() - 1]),
                unix_dlerror()
            );
            pointer
        };
        // SAFETY: Caller guarantees `T` matches the exported C function pointer ABI.
        unsafe { std::mem::transmute_copy(&pointer) }
    }

    pub fn raw_handle(&self) -> usize {
        self.handle as usize
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            // SAFETY: `self.handle` was returned by LoadLibraryW and is freed once.
            let released = unsafe { FreeLibrary(self.handle) };
            assert_ne!(
                released,
                0,
                "FreeLibrary failed: {}",
                std::io::Error::last_os_error()
            );
        }
        #[cfg(unix)]
        {
            // SAFETY: `self.handle` was returned by dlopen and is closed once.
            let status = unsafe { dlclose(self.handle) };
            assert_eq!(status, 0, "dlclose failed: {}", unix_dlerror());
        }
    }
}

pub struct CFixture {
    root: PathBuf,
    path: PathBuf,
    library: Option<DynamicLibrary>,
}

impl CFixture {
    pub fn compile_and_open(prefix: &str, stem: &str, extra_args: &[&str]) -> Self {
        let root = unique_fixture_root(prefix);
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("native/tests")
            .join(format!("{stem}.c"));
        let path = root.join(format!("{stem}.{}", shared_lib_ext()));
        compile_c_fixture(&source, &path, extra_args);
        let library = DynamicLibrary::open(&path);
        Self {
            root,
            path,
            library: Some(library),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn raw_handle(&self) -> usize {
        self.library.as_ref().expect("fixture open").raw_handle()
    }

    pub unsafe fn symbol<T: Copy>(&self, name: &[u8]) -> T {
        unsafe { self.library.as_ref().expect("fixture open").symbol(name) }
    }

    pub fn close(mut self) {
        drop(self.library.take());
        std::fs::remove_file(&self.path).expect("unloaded fixture must be removable");
        std::fs::remove_dir(&self.root).expect("fixture directory cleanup");
    }
}

impl Drop for CFixture {
    fn drop(&mut self) {
        if let Some(library) = self.library.take() {
            drop(library);
            let _ = std::fs::remove_file(&self.path);
            let _ = std::fs::remove_dir(&self.root);
        }
    }
}
