//! Rust replacement for `jax/build/rocm/tools/libc.py`.

pub fn get_libc_version() -> Option<String> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let pointer = unsafe { libc::gnu_get_libc_version() };
        if pointer.is_null() { return None; }
        return Some(unsafe { std::ffi::CStr::from_ptr(pointer) }.to_string_lossy().into_owned());
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    { None }
}

pub fn main() {
    if let Some(version) = get_libc_version() { println!("{version}"); }
}
