//! Port of `jaxlib/cpu/lapack_kernels.cc` / `lapack_kernels.h`: the CPU LAPACK FFI handlers.
//!
//! Each handler has the XLA FFI typed signature `XLA_FFI_Error* (XLA_FFI_CallFrame*)` and is
//! registered with the PJRT plugin through the FFI extension (`PJRT_FFI_Register_Handler`). The
//! kernels call the LAPACK routines that scipy's `cython_lapack` exposes (`scipy_*` symbols in
//! the bundled OpenBLAS), so CPU execution uses the same LAPACK implementation Python JAX uses.

use crate::ffi_c_api::*;
use num_complex::{Complex32, Complex64};
use std::ffi::{CString, c_char, c_void};
use std::sync::{LazyLock, OnceLock};

// ---------------------------------------------------------------------------
// LAPACK library resolution
// ---------------------------------------------------------------------------

struct LapackLibrary {
    #[cfg_attr(not(unix), allow(dead_code))]
    handle: *mut c_void,
}

// SAFETY: the handle is a process-wide dlopen handle used only for dlsym lookups.
unsafe impl Send for LapackLibrary {}
unsafe impl Sync for LapackLibrary {}

static LAPACK: LazyLock<Option<LapackLibrary>> = LazyLock::new(|| {
    #[cfg(unix)]
    {
        for candidate in candidate_paths() {
            let Ok(path_c) = CString::new(candidate.as_str()) else {
                continue;
            };
            let handle = unsafe {
                crate::pjrt_loader::dlopen(
                    path_c.as_ptr(),
                    crate::pjrt_loader::RTLD_NOW | crate::pjrt_loader::RTLD_LOCAL,
                )
            };
            if !handle.is_null() {
                return Some(LapackLibrary { handle });
            }
        }
        None
    }
    #[cfg(not(unix))]
    {
        None
    }
});

#[cfg(unix)]
fn candidate_paths() -> Vec<String> {
    let mut paths = Vec::new();
    if let Some(explicit) = std::env::var_os("RUST_JAX_LAPACK_LIB") {
        paths.push(explicit.to_string_lossy().into_owned());
    }
    paths.push("liblapack.so.3".to_string());
    paths.push("libopenblas.so.0".to_string());
    // Locate the OpenBLAS bundled with scipy the same way Python's jaxlib does by asking
    // scipy for the kernels: scan `scipy.libs` directories near the local Python installs.
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(std::path::PathBuf::from(&home).join(".local/lib"));
    }
    if let Some(venv) = std::env::var_os("VIRTUAL_ENV") {
        roots.push(std::path::PathBuf::from(venv).join("lib"));
    }
    roots.push(std::path::PathBuf::from("/usr/lib"));
    roots.push(std::path::PathBuf::from("/usr/local/lib"));
    for root in roots {
        collect_openblas_candidates(&root, &mut paths, 0);
    }
    paths
}

#[cfg(unix)]
fn collect_openblas_candidates(dir: &std::path::Path, out: &mut Vec<String>, depth: usize) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if name.starts_with("python") || name == "site-packages" || name == "scipy.libs" {
                collect_openblas_candidates(&path, out, depth + 1);
            }
        } else if name.starts_with("libscipy_openblas") && name.ends_with(".so") {
            out.push(path.to_string_lossy().into_owned());
        } else if name.starts_with("libopenblas") && name.ends_with(".so") {
            out.push(path.to_string_lossy().into_owned());
        } else if name.starts_with("liblapack.so") {
            out.push(path.to_string_lossy().into_owned());
        }
    }
}

fn lapack_library() -> Option<&'static LapackLibrary> {
    LAPACK.as_ref()
}

#[cfg(unix)]
fn lapack_symbol(base: &str) -> Option<*mut c_void> {
    let library = lapack_library()?;
    for candidate in [format!("scipy_{base}"), base.to_string()] {
        let Ok(name) = CString::new(candidate) else {
            continue;
        };
        let ptr = unsafe { crate::pjrt_loader::dlsym(library.handle, name.as_ptr()) };
        if !ptr.is_null() {
            return Some(ptr);
        }
    }
    None
}

#[cfg(not(unix))]
fn lapack_symbol(_base: &str) -> Option<*mut c_void> {
    None
}

// ---------------------------------------------------------------------------
// Handler plumbing
// ---------------------------------------------------------------------------

fn invalid_argument(api: *const XLA_FFI_Api, message: &str) -> FfiResult {
    let text = CString::new(message).unwrap_or_default();
    unsafe { error_create(api, ERR_INVALID_ARGUMENT, &text) }
}

fn unimplemented(api: *const XLA_FFI_Api, message: &str) -> FfiResult {
    let text = CString::new(message).unwrap_or_default();
    unsafe { error_create(api, ERR_UNIMPLEMENTED, &text) }
}

type PotrfFn = unsafe extern "C" fn(*const c_char, *const i32, *mut c_void, *const i32, *mut i32);
type GetrfFn =
    unsafe extern "C" fn(*const i32, *const i32, *mut c_void, *const i32, *mut i32, *mut i32);

unsafe fn cholesky_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "potrf expects operand 0");
    };
    let Some(out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "potrf expects result 0");
    };
    let Some(info) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "potrf expects result 1 (info)");
    };
    let x = unsafe { &*x };
    let x_out = unsafe { &*out };
    let info_buf = unsafe { &*info };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "potrf expects a matrix operand");
    }
    let n = dims[dims.len() - 1];
    if dims[dims.len() - 2] != n {
        return invalid_argument(api, "potrf expects a square matrix");
    }
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let uplo = unsafe { attr_u8(frame, "uplo", b'L') } as c_char;
    // The output aliases the operand; copy when XLA has not aliased the buffer.
    let numel = unsafe { buffer_numel(x) };
    if x.data != x_out.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                x_out.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    let Some(symbol) = lapack_symbol(&format!("{prefix}potrf_")) else {
        return unimplemented(api, "LAPACK potrf is not available (set RUST_JAX_LAPACK_LIB)");
    };
    let routine: PotrfFn = unsafe { std::mem::transmute(symbol) };
    let n_i32 = n as i32;
    let lda = n_i32;
    let info_data = info_buf.data as *mut i32;
    let block = n * n * elem_size;
    for index in 0..batch {
        let mut info_value: i32 = 0;
        let matrix = unsafe { (x_out.data as *mut u8).add(index * block) } as *mut c_void;
        unsafe { routine(&uplo, &n_i32, matrix, &lda, &mut info_value) };
        unsafe { *info_data.add(index) = info_value };
    }
    std::ptr::null_mut()
}

unsafe fn lu_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "getrf expects operand 0");
    };
    let Some(out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "getrf expects result 0");
    };
    let Some(pivots) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "getrf expects result 1 (ipiv)");
    };
    let Some(info) = (unsafe { ret_buffer(frame, 2) }) else {
        return invalid_argument(api, "getrf expects result 2 (info)");
    };
    let x = unsafe { &*x };
    let x_out = unsafe { &*out };
    let pivots_buf = unsafe { &*pivots };
    let info_buf = unsafe { &*info };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "getrf expects a matrix operand");
    }
    let rows = dims[dims.len() - 2];
    let cols = dims[dims.len() - 1];
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(x) };
    if x.data != x_out.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                x_out.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    let Some(symbol) = lapack_symbol(&format!("{prefix}getrf_")) else {
        return unimplemented(api, "LAPACK getrf is not available (set RUST_JAX_LAPACK_LIB)");
    };
    let routine: GetrfFn = unsafe { std::mem::transmute(symbol) };
    let m_i32 = rows as i32;
    let n_i32 = cols as i32;
    let lda = m_i32.max(1);
    let pivot_step = rows.min(cols);
    let info_data = info_buf.data as *mut i32;
    let pivot_data = pivots_buf.data as *mut i32;
    let block = rows * cols * elem_size;
    for index in 0..batch {
        let mut info_value: i32 = 0;
        if rows > 0 && cols > 0 {
            let matrix = unsafe { (x_out.data as *mut u8).add(index * block) } as *mut c_void;
            let local_pivots = unsafe { pivot_data.add(index * pivot_step) };
            unsafe { routine(&m_i32, &n_i32, matrix, &lda, local_pivots, &mut info_value) };
        }
        unsafe { *info_data.add(index) = info_value };
    }
    std::ptr::null_mut()
}

type GeqrfFn = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut i32,
);
type OrgqrFn = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const i32,
    *mut c_void,
    *const i32,
    *const c_void,
    *mut c_void,
    *const i32,
    *mut i32,
);

fn read_workspace_query(words: &[u64; 2], prefix: &str) -> f64 {
    if matches!(prefix, "s" | "c") {
        unsafe { *(words.as_ptr() as *const f32) as f64 }
    } else {
        unsafe { *(words.as_ptr() as *const f64) }
    }
}

unsafe fn geqrf_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "geqrf expects operand 0");
    };
    let Some(out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "geqrf expects result 0");
    };
    let Some(tau) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "geqrf expects result 1 (tau)");
    };
    let x = unsafe { &*x };
    let out_buf = unsafe { &*out };
    let tau_buf = unsafe { &*tau };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "geqrf expects a matrix operand");
    }
    let rows = dims[dims.len() - 2] as usize;
    let cols = dims[dims.len() - 1] as usize;
    let k = rows.min(cols);
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(x) };
    if x.data != out_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                out_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if rows == 0 || cols == 0 {
        return std::ptr::null_mut();
    }
    let Some(symbol) = lapack_symbol(&format!("{prefix}geqrf_")) else {
        return unimplemented(api, "LAPACK geqrf is not available (set RUST_JAX_LAPACK_LIB)");
    };
    let routine: GeqrfFn = unsafe { std::mem::transmute(symbol) };
    let m = rows as i32;
    let n = cols as i32;
    let lda = rows as i32;
    let mut query: [u64; 2] = [0, 0];
    let lwork: i32 = -1;
    let mut info: i32 = 0;
    unsafe {
        routine(
            &m,
            &n,
            out_buf.data as *mut c_void,
            &lda,
            tau_buf.data as *mut c_void,
            query.as_mut_ptr() as *mut c_void,
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return invalid_argument(api, "geqrf workspace query failed");
    }
    let optimal = read_workspace_query(&query, prefix).max(1.0).ceil() as usize;
    let mut work = vec![0u64; (optimal * elem_size).div_ceil(8)];
    let block = rows * cols * elem_size;
    let tau_block = k * elem_size;
    for index in 0..batch {
        let out_ptr = unsafe { (out_buf.data as *mut u8).add(index * block) } as *mut c_void;
        let tau_ptr = unsafe { (tau_buf.data as *mut u8).add(index * tau_block) } as *mut c_void;
        let work_len = optimal as i32;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &m,
                &n,
                out_ptr,
                &lda,
                tau_ptr,
                work.as_mut_ptr() as *mut c_void,
                &work_len,
                &mut info,
            );
        }
    }
    std::ptr::null_mut()
}

unsafe fn orgqr_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    symbol_base: &str,
    elem_size: usize,
    workspace_prefix: &str,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "orgqr expects operand 0");
    };
    let Some(tau) = (unsafe { arg_buffer(frame, 1) }) else {
        return invalid_argument(api, "orgqr expects operand 1 (tau)");
    };
    let Some(out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "orgqr expects result 0");
    };
    let x = unsafe { &*x };
    let tau_buf = unsafe { &*tau };
    let out_buf = unsafe { &*out };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "orgqr expects a matrix operand");
    }
    let rows = dims[dims.len() - 2] as usize;
    let cols = dims[dims.len() - 1] as usize;
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let tau_dims = unsafe { buffer_dims(tau_buf) };
    let tau_size = tau_dims.last().copied().unwrap_or(0) as usize;
    let numel = unsafe { buffer_numel(x) };
    if x.data != out_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                out_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if rows == 0 || cols == 0 || tau_size == 0 {
        return std::ptr::null_mut();
    }
    let Some(symbol) = lapack_symbol(symbol_base) else {
        return unimplemented(api, "LAPACK orgqr is not available (set RUST_JAX_LAPACK_LIB)");
    };
    let routine: OrgqrFn = unsafe { std::mem::transmute(symbol) };
    let m = rows as i32;
    let n = cols as i32;
    let k = tau_size as i32;
    let lda = rows as i32;
    let mut query: [u64; 2] = [0, 0];
    let lwork: i32 = -1;
    let mut info: i32 = 0;
    unsafe {
        routine(
            &m,
            &n,
            &k,
            out_buf.data as *mut c_void,
            &lda,
            tau_buf.data as *const c_void,
            query.as_mut_ptr() as *mut c_void,
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return invalid_argument(api, "orgqr workspace query failed");
    }
    let optimal = read_workspace_query(&query, workspace_prefix)
        .max(1.0)
        .ceil() as usize;
    let mut work = vec![0u64; (optimal * elem_size).div_ceil(8)];
    let block = rows * cols * elem_size;
    let tau_block = tau_size * elem_size;
    for index in 0..batch {
        let out_ptr = unsafe { (out_buf.data as *mut u8).add(index * block) } as *mut c_void;
        let tau_ptr = unsafe { (tau_buf.data as *const u8).add(index * tau_block) } as *const c_void;
        let work_len = optimal as i32;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &m,
                &n,
                &k,
                out_ptr,
                &lda,
                tau_ptr,
                work.as_mut_ptr() as *mut c_void,
                &work_len,
                &mut info,
            );
        }
    }
    std::ptr::null_mut()
}

type SyevdFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut i32,
    *const i32,
    *mut i32,
);
type HeevdFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *const i32,
    *mut i32,
);

unsafe fn eigh_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
    complex: bool,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "eigh expects operand 0");
    };
    let Some(v_out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "eigh expects result 0");
    };
    let Some(w_out) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "eigh expects result 1 (eigenvalues)");
    };
    let Some(info_out) = (unsafe { ret_buffer(frame, 2) }) else {
        return invalid_argument(api, "eigh expects result 2 (info)");
    };
    let x = unsafe { &*x };
    let v_buf = unsafe { &*v_out };
    let w_buf = unsafe { &*w_out };
    let info_buf = unsafe { &*info_out };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 || dims[dims.len() - 2] != dims[dims.len() - 1] {
        return invalid_argument(api, "eigh expects square matrices");
    }
    let n = dims[dims.len() - 1] as usize;
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(x) };
    if x.data != v_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                v_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if n == 0 {
        return std::ptr::null_mut();
    }
    let jobz = b'V' as c_char;
    let uplo = unsafe { attr_u8(frame, "uplo", b'L') } as c_char;
    let n_i32 = n as i32;
    let lda = n_i32;
    let real_elem = if matches!(prefix, "s" | "c") { 4 } else { 8 };
    let info_data = info_buf.data as *mut i32;

    if !complex {
        let Some(symbol) = lapack_symbol(&format!("{prefix}syevd_")) else {
            return unimplemented(api, "LAPACK syevd is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: SyevdFn = unsafe { std::mem::transmute(symbol) };
        let mut qwork: [u128; 2] = [0, 0];
        let mut qiwork: i32 = 0;
        let lwork: i32 = -1;
        let liwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &jobz,
                &uplo,
                &n_i32,
                v_buf.data as *mut c_void,
                &lda,
                w_buf.data as *mut c_void,
                qwork.as_mut_ptr() as *mut c_void,
                &lwork,
                &mut qiwork,
                &liwork,
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "syevd workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(qwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let optimal_liwork = qiwork.max(1) as usize;
        let mut work =
            vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        let mut iwork = vec![0i32; optimal_liwork.max(1)];
        let v_step = n * n * elem_size;
        let w_step = n * real_elem;
        for index in 0..batch {
            let v_ptr =
                unsafe { (v_buf.data as *mut u8).add(index * v_step) } as *mut c_void;
            let w_ptr =
                unsafe { (w_buf.data as *mut u8).add(index * w_step) } as *mut c_void;
            let lwork_v = optimal_lwork as i32;
            let liwork_v = optimal_liwork as i32;
            let mut info: i32 = 0;
            unsafe {
                routine(
                    &jobz,
                    &uplo,
                    &n_i32,
                    v_ptr,
                    &lda,
                    w_ptr,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    iwork.as_mut_ptr(),
                    &liwork_v,
                    &mut info,
                );
                *info_data.add(index) = info;
            }
        }
        std::ptr::null_mut()
    } else {
        let Some(symbol) = lapack_symbol(&format!("{prefix}heevd_")) else {
            return unimplemented(api, "LAPACK heevd is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: HeevdFn = unsafe { std::mem::transmute(symbol) };
        let mut qwork: [u128; 2] = [0, 0];
        let mut qrwork: [u128; 2] = [0, 0];
        let mut qiwork: i32 = 0;
        let lwork: i32 = -1;
        let lrwork: i32 = -1;
        let liwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &jobz,
                &uplo,
                &n_i32,
                v_buf.data as *mut c_void,
                &lda,
                w_buf.data as *mut c_void,
                qwork.as_mut_ptr() as *mut c_void,
                &lwork,
                qrwork.as_mut_ptr() as *mut c_void,
                &lrwork,
                &mut qiwork,
                &liwork,
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "heevd workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(qwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let optimal_lrwork = if real_elem == 4 {
            unsafe { *(qrwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qrwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let optimal_liwork = qiwork.max(1) as usize;
        let mut work =
            vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        let mut rwork =
            vec![0u128; (optimal_lrwork * real_elem).div_ceil(16).max(1)];
        let mut iwork = vec![0i32; optimal_liwork.max(1)];
        let v_step = n * n * elem_size;
        let w_step = n * real_elem;
        for index in 0..batch {
            let v_ptr =
                unsafe { (v_buf.data as *mut u8).add(index * v_step) } as *mut c_void;
            let w_ptr =
                unsafe { (w_buf.data as *mut u8).add(index * w_step) } as *mut c_void;
            let lwork_v = optimal_lwork as i32;
            let lrwork_v = optimal_lrwork as i32;
            let liwork_v = optimal_liwork as i32;
            let mut info: i32 = 0;
            unsafe {
                routine(
                    &jobz,
                    &uplo,
                    &n_i32,
                    v_ptr,
                    &lda,
                    w_ptr,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    rwork.as_mut_ptr() as *mut c_void,
                    &lrwork_v,
                    iwork.as_mut_ptr(),
                    &liwork_v,
                    &mut info,
                );
                *info_data.add(index) = info;
            }
        }
        std::ptr::null_mut()
    }
}

type GesddRealFn = unsafe extern "C" fn(
    *const c_char,
    *const i32,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *mut i32,
);
type GesddComplexFn = unsafe extern "C" fn(
    *const c_char,
    *const i32,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut i32,
    *mut i32,
);

unsafe fn svd_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
    complex: bool,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "svd expects operand 0");
    };
    let Some(x_out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "svd expects result 0");
    };
    let Some(s_out) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "svd expects result 1 (s)");
    };
    let Some(u_out) = (unsafe { ret_buffer(frame, 2) }) else {
        return invalid_argument(api, "svd expects result 2 (u)");
    };
    let Some(vt_out) = (unsafe { ret_buffer(frame, 3) }) else {
        return invalid_argument(api, "svd expects result 3 (vt)");
    };
    let Some(info_out) = (unsafe { ret_buffer(frame, 4) }) else {
        return invalid_argument(api, "svd expects result 4 (info)");
    };
    let x = unsafe { &*x };
    let x_out_buf = unsafe { &*x_out };
    let s_buf = unsafe { &*s_out };
    let u_buf = unsafe { &*u_out };
    let vt_buf = unsafe { &*vt_out };
    let info_buf = unsafe { &*info_out };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "svd expects a matrix operand");
    }
    let m = dims[dims.len() - 2] as usize;
    let n = dims[dims.len() - 1] as usize;
    let k = m.min(n);
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(x) };
    if x.data != x_out_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                x_out_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if m == 0 || n == 0 {
        return std::ptr::null_mut();
    }
    let mode = unsafe { attr_u8(frame, "mode", b'A') } as c_char;
    let real_elem = if matches!(prefix, "s" | "c") { 4 } else { 8 };
    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let lda = m_i32;
    let ldu = m_i32;
    let ldvt = if mode == b'A' as c_char {
        n as i32
    } else {
        k as i32
    };
    let u_dims = unsafe { buffer_dims(u_buf) };
    let u_rows = u_dims[u_dims.len() - 2] as usize;
    let u_cols = u_dims[u_dims.len() - 1] as usize;
    let vt_dims = unsafe { buffer_dims(vt_buf) };
    let vt_rows = vt_dims[vt_dims.len() - 2] as usize;
    let vt_cols = vt_dims[vt_dims.len() - 1] as usize;
    let u_step = u_rows * u_cols * elem_size;
    let vt_step = vt_rows * vt_cols * elem_size;
    let x_step = m * n * elem_size;
    let s_step = k * real_elem;
    let info_data = info_buf.data as *mut i32;
    let iwork_size = 8 * k.max(1);
    let rwork_size = if complex {
        if mode != b'N' as c_char {
            let min_dim = k as i64;
            let max_dim = m.max(n) as i64;
            (5 * min_dim * min_dim + 5 * min_dim)
                .max(2 * max_dim * min_dim + 2 * min_dim * min_dim + min_dim)
                as usize
        } else {
            7 * k
        }
    } else {
        0
    };

    if !complex {
        let Some(symbol) = lapack_symbol(&format!("{prefix}gesdd_")) else {
            return unimplemented(api, "LAPACK gesdd is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: GesddRealFn = unsafe { std::mem::transmute(symbol) };
        let mut qwork: [u128; 2] = [0, 0];
        let lwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &mode,
                &m_i32,
                &n_i32,
                std::ptr::null_mut(),
                &lda,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &ldu,
                std::ptr::null_mut(),
                &ldvt,
                qwork.as_mut_ptr() as *mut c_void,
                &lwork,
                std::ptr::null_mut(),
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "gesdd workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(qwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let mut work = vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        let mut iwork = vec![0i32; iwork_size.max(1)];
        for index in 0..batch {
            let x_ptr =
                unsafe { (x_out_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let s_ptr = unsafe { (s_buf.data as *mut u8).add(index * s_step) } as *mut c_void;
            let u_ptr = unsafe { (u_buf.data as *mut u8).add(index * u_step) } as *mut c_void;
            let vt_ptr = unsafe { (vt_buf.data as *mut u8).add(index * vt_step) } as *mut c_void;
            let lwork_v = optimal_lwork as i32;
            let mut info: i32 = 0;
            unsafe {
                routine(
                    &mode,
                    &m_i32,
                    &n_i32,
                    x_ptr,
                    &lda,
                    s_ptr,
                    u_ptr,
                    &ldu,
                    vt_ptr,
                    &ldvt,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    iwork.as_mut_ptr(),
                    &mut info,
                );
                *info_data.add(index) = info;
            }
        }
        std::ptr::null_mut()
    } else {
        let Some(symbol) = lapack_symbol(&format!("{prefix}gesdd_")) else {
            return unimplemented(api, "LAPACK gesdd is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: GesddComplexFn = unsafe { std::mem::transmute(symbol) };
        let mut qwork: [u128; 2] = [0, 0];
        let lwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &mode,
                &m_i32,
                &n_i32,
                std::ptr::null_mut(),
                &lda,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &ldu,
                std::ptr::null_mut(),
                &ldvt,
                qwork.as_mut_ptr() as *mut c_void,
                &lwork,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "gesdd complex workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(qwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let mut work = vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        let mut rwork =
            vec![0u128; (rwork_size * real_elem).div_ceil(16).max(1)];
        let mut iwork = vec![0i32; iwork_size.max(1)];
        for index in 0..batch {
            let x_ptr =
                unsafe { (x_out_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let s_ptr = unsafe { (s_buf.data as *mut u8).add(index * s_step) } as *mut c_void;
            let u_ptr = unsafe { (u_buf.data as *mut u8).add(index * u_step) } as *mut c_void;
            let vt_ptr = unsafe { (vt_buf.data as *mut u8).add(index * vt_step) } as *mut c_void;
            let lwork_v = optimal_lwork as i32;
            let mut info: i32 = 0;
            unsafe {
                routine(
                    &mode,
                    &m_i32,
                    &n_i32,
                    x_ptr,
                    &lda,
                    s_ptr,
                    u_ptr,
                    &ldu,
                    vt_ptr,
                    &ldvt,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    rwork.as_mut_ptr() as *mut c_void,
                    iwork.as_mut_ptr(),
                    &mut info,
                );
                *info_data.add(index) = info;
            }
        }
        std::ptr::null_mut()
    }
}

type TrsmFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    *const i32,
    *const i32,
    *const c_void,
    *const c_void,
    *const i32,
    *mut c_void,
    *const i32,
);

unsafe fn trsm_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
    _complex: bool,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "trsm expects operand 0 (a)");
    };
    let Some(y) = (unsafe { arg_buffer(frame, 1) }) else {
        return invalid_argument(api, "trsm expects operand 1 (b)");
    };
    let Some(y_out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "trsm expects result 0");
    };
    let x = unsafe { &*x };
    let y = unsafe { &*y };
    let y_out_buf = unsafe { &*y_out };
    let y_dims = unsafe { buffer_dims(y) };
    if y_dims.len() < 2 {
        return invalid_argument(api, "trsm expects a rank >= 2 rhs");
    }
    let rows = y_dims[y_dims.len() - 2] as usize;
    let cols = y_dims[y_dims.len() - 1] as usize;
    let batch: usize = y_dims[..y_dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(y) };
    if y.data != y_out_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                y.data as *const u8,
                y_out_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if rows == 0 || cols == 0 {
        return std::ptr::null_mut();
    }
    let side = unsafe { attr_u8(frame, "side", b'L') } as c_char;
    let uplo = unsafe { attr_u8(frame, "uplo", b'L') } as c_char;
    let trans_x = unsafe { attr_u8(frame, "trans_x", b'N') } as c_char;
    let diag = unsafe { attr_u8(frame, "diag", b'N') } as c_char;
    let Some(symbol) = lapack_symbol(&format!("{prefix}trsm_")) else {
        return unimplemented(api, "LAPACK trsm is not available (set RUST_JAX_LAPACK_LIB)");
    };
    let routine: TrsmFn = unsafe { std::mem::transmute(symbol) };
    let lda = if side == b'L' as c_char { rows } else { cols };
    let lda_i32 = lda as i32;
    let m_i32 = rows as i32;
    let n_i32 = cols as i32;
    let ldb_i32 = rows as i32;
    let mut alpha_bytes = [0u8; 16];
    if matches!(prefix, "s" | "c") {
        alpha_bytes[..4].copy_from_slice(&1.0f32.to_ne_bytes());
    } else {
        alpha_bytes[..8].copy_from_slice(&1.0f64.to_ne_bytes());
    }
    let x_step = lda * lda * elem_size;
    let y_step = rows * cols * elem_size;
    for index in 0..batch {
        let x_ptr = unsafe { (x.data as *const u8).add(index * x_step) } as *const c_void;
        let y_ptr = unsafe { (y_out_buf.data as *mut u8).add(index * y_step) } as *mut c_void;
        unsafe {
            routine(
                &side,
                &uplo,
                &trans_x,
                &diag,
                &m_i32,
                &n_i32,
                alpha_bytes.as_ptr() as *const c_void,
                x_ptr,
                &lda_i32,
                y_ptr,
                &ldb_i32,
            );
        }
    }
    std::ptr::null_mut()
}

type Geqp3RealFn = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut i32,
);
type Geqp3ComplexFn = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut i32,
);

unsafe fn geqp3_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
    complex: bool,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "geqp3 expects operand 0 (a)");
    };
    let Some(jpvt) = (unsafe { arg_buffer(frame, 1) }) else {
        return invalid_argument(api, "geqp3 expects operand 1 (jpvt)");
    };
    let Some(x_out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "geqp3 expects result 0 (a)");
    };
    let Some(jpvt_out) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "geqp3 expects result 1 (jpvt)");
    };
    let Some(tau) = (unsafe { ret_buffer(frame, 2) }) else {
        return invalid_argument(api, "geqp3 expects result 2 (tau)");
    };
    let x = unsafe { &*x };
    let jpvt = unsafe { &*jpvt };
    let x_out_buf = unsafe { &*x_out };
    let jpvt_out_buf = unsafe { &*jpvt_out };
    let tau_buf = unsafe { &*tau };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "geqp3 expects a matrix operand");
    }
    let rows = dims[dims.len() - 2] as usize;
    let cols = dims[dims.len() - 1] as usize;
    let k = rows.min(cols);
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(x) };
    if x.data != x_out_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                x_out_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if jpvt.data != jpvt_out_buf.data {
        let mut jpvt_dims = unsafe { buffer_dims(jpvt) };
        // jpvt length per batch = n
        let _ = &mut jpvt_dims;
        let count = batch * cols;
        if count > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    jpvt.data as *const u8,
                    jpvt_out_buf.data as *mut u8,
                    count * 4,
                );
            }
        }
    }
    if rows == 0 || cols == 0 {
        return std::ptr::null_mut();
    }
    let m = rows as i32;
    let n = cols as i32;
    let lda = rows as i32;
    let real_elem = if matches!(prefix, "s" | "c") { 4 } else { 8 };
    let x_step = rows * cols * elem_size;
    let jpvt_step = cols * 4;
    let tau_step = k * elem_size;
    let mut rwork = if complex {
        vec![0u128; (2 * cols * real_elem).div_ceil(16).max(1)]
    } else {
        Vec::new()
    };

    if !complex {
        let Some(symbol) = lapack_symbol(&format!("{prefix}geqp3_")) else {
            return unimplemented(api, "LAPACK geqp3 is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: Geqp3RealFn = unsafe { std::mem::transmute(symbol) };
        let mut query: [u128; 2] = [0, 0];
        let lwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &m,
                &n,
                x_out_buf.data as *mut c_void,
                &lda,
                jpvt_out_buf.data as *mut i32,
                tau_buf.data as *mut c_void,
                query.as_mut_ptr() as *mut c_void,
                &lwork,
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "geqp3 workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(query.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(query.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let mut work = vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        for index in 0..batch {
            let x_ptr =
                unsafe { (x_out_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let jpvt_ptr =
                unsafe { (jpvt_out_buf.data as *mut u8).add(index * jpvt_step) } as *mut i32;
            let tau_ptr =
                unsafe { (tau_buf.data as *mut u8).add(index * tau_step) } as *mut c_void;
            let lwork_v = optimal_lwork as i32;
            let mut info: i32 = 0;
            unsafe {
                routine(
                    &m,
                    &n,
                    x_ptr,
                    &lda,
                    jpvt_ptr,
                    tau_ptr,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    &mut info,
                );
            }
        }
        std::ptr::null_mut()
    } else {
        let Some(symbol) = lapack_symbol(&format!("{prefix}geqp3_")) else {
            return unimplemented(api, "LAPACK geqp3 is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: Geqp3ComplexFn = unsafe { std::mem::transmute(symbol) };
        let mut query: [u128; 2] = [0, 0];
        let lwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &m,
                &n,
                x_out_buf.data as *mut c_void,
                &lda,
                jpvt_out_buf.data as *mut i32,
                tau_buf.data as *mut c_void,
                query.as_mut_ptr() as *mut c_void,
                &lwork,
                rwork.as_mut_ptr() as *mut c_void,
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "geqp3 complex workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(query.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(query.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let mut work = vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        for index in 0..batch {
            let x_ptr =
                unsafe { (x_out_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let jpvt_ptr =
                unsafe { (jpvt_out_buf.data as *mut u8).add(index * jpvt_step) } as *mut i32;
            let tau_ptr =
                unsafe { (tau_buf.data as *mut u8).add(index * tau_step) } as *mut c_void;
            let lwork_v = optimal_lwork as i32;
            let mut info: i32 = 0;
            unsafe {
                routine(
                    &m,
                    &n,
                    x_ptr,
                    &lda,
                    jpvt_ptr,
                    tau_ptr,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    rwork.as_mut_ptr() as *mut c_void,
                    &mut info,
                );
            }
        }
        std::ptr::null_mut()
    }
}

type GeesRealFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *mut i32,
);
type GeesComplexFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut i32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    *const i32,
    *mut c_void,
    *mut i32,
    *mut i32,
);

//== Eigenvalue Decomposition (geev) ==//

type SgeevFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *mut f32,
    *const i32,
    *mut f32,
    *mut f32,
    *mut f32,
    *const i32,
    *mut f32,
    *const i32,
    *mut f32,
    *const i32,
    *mut i32,
);
type DgeevFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *mut f64,
    *const i32,
    *mut f64,
    *mut f64,
    *mut f64,
    *const i32,
    *mut f64,
    *const i32,
    *mut f64,
    *const i32,
    *mut i32,
);
type CgeevFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *mut Complex32,
    *const i32,
    *mut Complex32,
    *mut Complex32,
    *const i32,
    *mut Complex32,
    *const i32,
    *mut Complex32,
    *const i32,
    *mut f32,
    *mut i32,
);
type ZgeevFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *mut Complex64,
    *const i32,
    *mut Complex64,
    *mut Complex64,
    *const i32,
    *mut Complex64,
    *const i32,
    *mut Complex64,
    *const i32,
    *mut f64,
    *mut i32,
);

unsafe fn zero_buffer(buffer: &XLA_FFI_Buffer, elem_size: usize) {
    let numel = unsafe { buffer_numel(buffer) };
    if numel > 0 && !buffer.data.is_null() {
        unsafe { std::ptr::write_bytes(buffer.data as *mut u8, 0, numel * elem_size) };
    }
}

unsafe fn unpack_real_eigenvectors_f32(
    source: &[f32],
    out: *mut u8,
    n: usize,
    wi: &[f32],
) {
    let out = out as *mut f32;
    let mut column = 0usize;
    while column < n {
        if wi[column] == 0.0 {
            for row in 0..n {
                let base = (column * n + row) * 2;
                unsafe {
                    *out.add(base) = source[column * n + row];
                    *out.add(base + 1) = 0.0;
                }
            }
            column += 1;
        } else if wi[column] > 0.0 && column + 1 < n {
            for row in 0..n {
                let re = source[column * n + row];
                let im = source[(column + 1) * n + row];
                let base = (column * n + row) * 2;
                let conj = ((column + 1) * n + row) * 2;
                unsafe {
                    *out.add(base) = re;
                    *out.add(base + 1) = im;
                    *out.add(conj) = re;
                    *out.add(conj + 1) = -im;
                }
            }
            column += 2;
        } else {
            column += 1;
        }
    }
}

unsafe fn unpack_real_eigenvectors_f64(
    source: &[f64],
    out: *mut u8,
    n: usize,
    wi: &[f64],
) {
    let out = out as *mut f64;
    let mut column = 0usize;
    while column < n {
        if wi[column] == 0.0 {
            for row in 0..n {
                let base = (column * n + row) * 2;
                unsafe {
                    *out.add(base) = source[column * n + row];
                    *out.add(base + 1) = 0.0;
                }
            }
            column += 1;
        } else if wi[column] > 0.0 && column + 1 < n {
            for row in 0..n {
                let re = source[column * n + row];
                let im = source[(column + 1) * n + row];
                let base = (column * n + row) * 2;
                let conj = ((column + 1) * n + row) * 2;
                unsafe {
                    *out.add(base) = re;
                    *out.add(base + 1) = im;
                    *out.add(conj) = re;
                    *out.add(conj + 1) = -im;
                }
            }
            column += 2;
        } else {
            column += 1;
        }
    }
}

unsafe fn eig_real_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "geev expects operand 0");
    };
    let Some(wr) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "geev expects result 0 (wr)");
    };
    let Some(wi) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "geev expects result 1 (wi)");
    };
    let Some(vl) = (unsafe { ret_buffer(frame, 2) }) else {
        return invalid_argument(api, "geev expects result 2 (vl)");
    };
    let Some(vr) = (unsafe { ret_buffer(frame, 3) }) else {
        return invalid_argument(api, "geev expects result 3 (vr)");
    };
    let Some(info) = (unsafe { ret_buffer(frame, 4) }) else {
        return invalid_argument(api, "geev expects result 4 (info)");
    };
    let x = unsafe { &*x };
    let wr_buf = unsafe { &*wr };
    let wi_buf = unsafe { &*wi };
    let vl_buf = unsafe { &*vl };
    let vr_buf = unsafe { &*vr };
    let info_buf = unsafe { &*info };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "geev expects a matrix operand");
    }
    let n = dims[dims.len() - 1];
    if dims[dims.len() - 2] != n {
        return invalid_argument(api, "geev expects a square matrix");
    }
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let compute_left = unsafe { attr_u8(frame, "compute_left", b'V') } == b'V';
    let compute_right = unsafe { attr_u8(frame, "compute_right", b'V') } == b'V';
    unsafe {
        zero_buffer(vl_buf, 2 * if prefix == "s" { 4 } else { 8 });
        zero_buffer(vr_buf, 2 * if prefix == "s" { 4 } else { 8 });
        zero_buffer(info_buf, 4);
    }
    let Some(symbol) = lapack_symbol(&format!("{prefix}geev_")) else {
        return unimplemented(api, "LAPACK geev is not available (set RUST_JAX_LAPACK_LIB)");
    };
    if n == 0 || batch == 0 {
        return std::ptr::null_mut();
    }
    let n_i32 = n as i32;
    let lda = n_i32;
    let jobvl = if compute_left { b'V' } else { b'N' } as c_char;
    let jobvr = if compute_right { b'V' } else { b'N' } as c_char;
    let work_len = (6 * n + 2 * n * n).max(1);
    let info_data = info_buf.data as *mut i32;
    if prefix == "s" {
        let routine: SgeevFn = unsafe { std::mem::transmute(symbol) };
        let wr_data = wr_buf.data as *mut f32;
        let wi_data = wi_buf.data as *mut f32;
        for index in 0..batch {
            let source = unsafe { (x.data as *const f32).add(index * n * n) };
            let mut a_copy = vec![0.0f32; n * n];
            unsafe { std::ptr::copy_nonoverlapping(source, a_copy.as_mut_ptr(), n * n) };
            let mut wr_local = vec![0.0f32; n];
            let mut wi_local = vec![0.0f32; n];
            let mut work = vec![0.0f32; work_len];
            let mut vl_work = vec![0.0f32; n * n];
            let mut vr_work = vec![0.0f32; n * n];
            let mut info_value: i32 = 0;
            if a_copy.iter().all(|v| v.is_finite()) {
                unsafe {
                    routine(
                        &jobvl,
                        &jobvr,
                        &n_i32,
                        a_copy.as_mut_ptr(),
                        &lda,
                        wr_local.as_mut_ptr(),
                        wi_local.as_mut_ptr(),
                        vl_work.as_mut_ptr(),
                        &lda,
                        vr_work.as_mut_ptr(),
                        &lda,
                        work.as_mut_ptr(),
                        &(work_len as i32),
                        &mut info_value,
                    );
                }
            } else {
                info_value = -4;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(wr_local.as_ptr(), wr_data.add(index * n), n);
                std::ptr::copy_nonoverlapping(wi_local.as_ptr(), wi_data.add(index * n), n);
                *info_data.add(index) = info_value;
            }
            if info_value == 0 {
                if compute_left {
                    unsafe {
                        unpack_real_eigenvectors_f32(
                            &vl_work,
                            (vl_buf.data as *mut u8).add(index * n * n * 8),
                            n,
                            &wi_local,
                        );
                    }
                }
                if compute_right {
                    unsafe {
                        unpack_real_eigenvectors_f32(
                            &vr_work,
                            (vr_buf.data as *mut u8).add(index * n * n * 8),
                            n,
                            &wi_local,
                        );
                    }
                }
            }
        }
    } else {
        let routine: DgeevFn = unsafe { std::mem::transmute(symbol) };
        let wr_data = wr_buf.data as *mut f64;
        let wi_data = wi_buf.data as *mut f64;
        for index in 0..batch {
            let source = unsafe { (x.data as *const f64).add(index * n * n) };
            let mut a_copy = vec![0.0f64; n * n];
            unsafe { std::ptr::copy_nonoverlapping(source, a_copy.as_mut_ptr(), n * n) };
            let mut wr_local = vec![0.0f64; n];
            let mut wi_local = vec![0.0f64; n];
            let mut work = vec![0.0f64; work_len];
            let mut vl_work = vec![0.0f64; n * n];
            let mut vr_work = vec![0.0f64; n * n];
            let mut info_value: i32 = 0;
            if a_copy.iter().all(|v| v.is_finite()) {
                unsafe {
                    routine(
                        &jobvl,
                        &jobvr,
                        &n_i32,
                        a_copy.as_mut_ptr(),
                        &lda,
                        wr_local.as_mut_ptr(),
                        wi_local.as_mut_ptr(),
                        vl_work.as_mut_ptr(),
                        &lda,
                        vr_work.as_mut_ptr(),
                        &lda,
                        work.as_mut_ptr(),
                        &(work_len as i32),
                        &mut info_value,
                    );
                }
            } else {
                info_value = -4;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(wr_local.as_ptr(), wr_data.add(index * n), n);
                std::ptr::copy_nonoverlapping(wi_local.as_ptr(), wi_data.add(index * n), n);
                *info_data.add(index) = info_value;
            }
            if info_value == 0 {
                if compute_left {
                    unsafe {
                        unpack_real_eigenvectors_f64(
                            &vl_work,
                            (vl_buf.data as *mut u8).add(index * n * n * 16),
                            n,
                            &wi_local,
                        );
                    }
                }
                if compute_right {
                    unsafe {
                        unpack_real_eigenvectors_f64(
                            &vr_work,
                            (vr_buf.data as *mut u8).add(index * n * n * 16),
                            n,
                            &wi_local,
                        );
                    }
                }
            }
        }
    }
    std::ptr::null_mut()
}

unsafe fn eig_complex_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "geev expects operand 0");
    };
    let Some(w) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "geev expects result 0 (w)");
    };
    let Some(vl) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "geev expects result 1 (vl)");
    };
    let Some(vr) = (unsafe { ret_buffer(frame, 2) }) else {
        return invalid_argument(api, "geev expects result 2 (vr)");
    };
    let Some(info) = (unsafe { ret_buffer(frame, 3) }) else {
        return invalid_argument(api, "geev expects result 3 (info)");
    };
    let x = unsafe { &*x };
    let w_buf = unsafe { &*w };
    let vl_buf = unsafe { &*vl };
    let vr_buf = unsafe { &*vr };
    let info_buf = unsafe { &*info };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 {
        return invalid_argument(api, "geev expects a matrix operand");
    }
    let n = dims[dims.len() - 1];
    if dims[dims.len() - 2] != n {
        return invalid_argument(api, "geev expects a square matrix");
    }
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let compute_left = unsafe { attr_u8(frame, "compute_left", b'V') } == b'V';
    let compute_right = unsafe { attr_u8(frame, "compute_right", b'V') } == b'V';
    let elem = if prefix == "c" { 8 } else { 16 };
    unsafe {
        zero_buffer(w_buf, elem);
        zero_buffer(vl_buf, elem);
        zero_buffer(vr_buf, elem);
        zero_buffer(info_buf, 4);
    }
    let Some(symbol) = lapack_symbol(&format!("{prefix}geev_")) else {
        return unimplemented(api, "LAPACK geev is not available (set RUST_JAX_LAPACK_LIB)");
    };
    if n == 0 || batch == 0 {
        return std::ptr::null_mut();
    }
    let n_i32 = n as i32;
    let lda = n_i32;
    let jobvl = if compute_left { b'V' } else { b'N' } as c_char;
    let jobvr = if compute_right { b'V' } else { b'N' } as c_char;
    let work_len = (2 * n + n * n).max(1);
    let info_data = info_buf.data as *mut i32;
    if prefix == "c" {
        let routine: CgeevFn = unsafe { std::mem::transmute(symbol) };
        let w_data = w_buf.data as *mut Complex32;
        for index in 0..batch {
            let source = unsafe { (x.data as *const Complex32).add(index * n * n) };
            let mut a_copy = vec![Complex32::new(0.0, 0.0); n * n];
            unsafe { std::ptr::copy_nonoverlapping(source, a_copy.as_mut_ptr(), n * n) };
            let mut w_local = vec![Complex32::new(0.0, 0.0); n];
            let mut work = vec![Complex32::new(0.0, 0.0); work_len];
            let mut rwork = vec![0.0f32; 2 * n];
            let mut vl_work = vec![Complex32::new(0.0, 0.0); n * n];
            let mut vr_work = vec![Complex32::new(0.0, 0.0); n * n];
            let mut info_value: i32 = 0;
            if a_copy
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite())
            {
                unsafe {
                    routine(
                        &jobvl,
                        &jobvr,
                        &n_i32,
                        a_copy.as_mut_ptr(),
                        &lda,
                        w_local.as_mut_ptr(),
                        vl_work.as_mut_ptr(),
                        &lda,
                        vr_work.as_mut_ptr(),
                        &lda,
                        work.as_mut_ptr(),
                        &(work_len as i32),
                        rwork.as_mut_ptr(),
                        &mut info_value,
                    );
                }
            } else {
                info_value = -4;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(w_local.as_ptr(), w_data.add(index * n), n);
                *info_data.add(index) = info_value;
                if info_value == 0 {
                    if compute_left {
                        std::ptr::copy_nonoverlapping(
                            vl_work.as_ptr(),
                            (vl_buf.data as *mut Complex32).add(index * n * n),
                            n * n,
                        );
                    }
                    if compute_right {
                        std::ptr::copy_nonoverlapping(
                            vr_work.as_ptr(),
                            (vr_buf.data as *mut Complex32).add(index * n * n),
                            n * n,
                        );
                    }
                }
            }
        }
    } else {
        let routine: ZgeevFn = unsafe { std::mem::transmute(symbol) };
        let w_data = w_buf.data as *mut Complex64;
        for index in 0..batch {
            let source = unsafe { (x.data as *const Complex64).add(index * n * n) };
            let mut a_copy = vec![Complex64::new(0.0, 0.0); n * n];
            unsafe { std::ptr::copy_nonoverlapping(source, a_copy.as_mut_ptr(), n * n) };
            let mut w_local = vec![Complex64::new(0.0, 0.0); n];
            let mut work = vec![Complex64::new(0.0, 0.0); work_len];
            let mut rwork = vec![0.0f64; 2 * n];
            let mut vl_work = vec![Complex64::new(0.0, 0.0); n * n];
            let mut vr_work = vec![Complex64::new(0.0, 0.0); n * n];
            let mut info_value: i32 = 0;
            if a_copy
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite())
            {
                unsafe {
                    routine(
                        &jobvl,
                        &jobvr,
                        &n_i32,
                        a_copy.as_mut_ptr(),
                        &lda,
                        w_local.as_mut_ptr(),
                        vl_work.as_mut_ptr(),
                        &lda,
                        vr_work.as_mut_ptr(),
                        &lda,
                        work.as_mut_ptr(),
                        &(work_len as i32),
                        rwork.as_mut_ptr(),
                        &mut info_value,
                    );
                }
            } else {
                info_value = -4;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(w_local.as_ptr(), w_data.add(index * n), n);
                *info_data.add(index) = info_value;
                if info_value == 0 {
                    if compute_left {
                        std::ptr::copy_nonoverlapping(
                            vl_work.as_ptr(),
                            (vl_buf.data as *mut Complex64).add(index * n * n),
                            n * n,
                        );
                    }
                    if compute_right {
                        std::ptr::copy_nonoverlapping(
                            vr_work.as_ptr(),
                            (vr_buf.data as *mut Complex64).add(index * n * n),
                            n * n,
                        );
                    }
                }
            }
        }
    }
    std::ptr::null_mut()
}

unsafe fn eig_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
) -> FfiResult {
    if prefix == "s" || prefix == "d" {
        unsafe { eig_real_handler(frame_ptr, prefix) }
    } else {
        unsafe { eig_complex_handler(frame_ptr, prefix) }
    }
}

unsafe fn schur_handler(
    frame_ptr: *mut XLA_FFI_CallFrame,
    prefix: &str,
    elem_size: usize,
    complex: bool,
) -> FfiResult {
    let frame = unsafe { &*frame_ptr };
    let api = frame.api;
    let Some(x) = (unsafe { arg_buffer(frame, 0) }) else {
        return invalid_argument(api, "schur expects operand 0");
    };
    let Some(x_out) = (unsafe { ret_buffer(frame, 0) }) else {
        return invalid_argument(api, "schur expects result 0");
    };
    let Some(vs_out) = (unsafe { ret_buffer(frame, 1) }) else {
        return invalid_argument(api, "schur expects result 1 (vectors)");
    };
    let x = unsafe { &*x };
    let x_out_buf = unsafe { &*x_out };
    let vs_buf = unsafe { &*vs_out };
    let dims = unsafe { buffer_dims(x) };
    if dims.len() < 2 || dims[dims.len() - 2] != dims[dims.len() - 1] {
        return invalid_argument(api, "schur expects square matrices");
    }
    let n = dims[dims.len() - 1] as usize;
    let batch: usize = dims[..dims.len() - 2].iter().product();
    let numel = unsafe { buffer_numel(x) };
    if x.data != x_out_buf.data && numel > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.data as *const u8,
                x_out_buf.data as *mut u8,
                numel * elem_size,
            );
        }
    }
    if n == 0 {
        return std::ptr::null_mut();
    }
    let mode = unsafe { attr_u8(frame, "mode", b'V') } as c_char;
    let sort = unsafe { attr_u8(frame, "sort", b'N') } as c_char;
    let n_i32 = n as i32;
    let lda = n_i32;
    let ldvs = n_i32;
    let real_elem = if matches!(prefix, "s" | "c") { 4 } else { 8 };
    let x_step = n * n * elem_size;

    if !complex {
        let Some(sel_buf) = (unsafe { ret_buffer(frame, 4) }) else {
            return invalid_argument(api, "schur expects result 4 (selected)");
        };
        let Some(info_buf) = (unsafe { ret_buffer(frame, 5) }) else {
            return invalid_argument(api, "schur expects result 5 (info)");
        };
        let Some(wr_out) = (unsafe { ret_buffer(frame, 2) }) else {
            return invalid_argument(api, "schur expects result 2 (wr)");
        };
        let Some(wi_out) = (unsafe { ret_buffer(frame, 3) }) else {
            return invalid_argument(api, "schur expects result 3 (wi)");
        };
        let wr_buf = unsafe { &*wr_out };
        let wi_buf = unsafe { &*wi_out };
        let sel = unsafe { &*sel_buf };
        let info_b = unsafe { &*info_buf };
        let Some(symbol) = lapack_symbol(&format!("{prefix}gees_")) else {
            return unimplemented(api, "LAPACK gees is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: GeesRealFn = unsafe { std::mem::transmute(symbol) };
        let mut qwork: [u128; 2] = [0, 0];
        let mut sdim: i32 = 0;
        let lwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &mode,
                &sort,
                std::ptr::null(),
                &n_i32,
                x_out_buf.data as *mut c_void,
                &lda,
                &mut sdim,
                wr_buf.data as *mut c_void,
                wi_buf.data as *mut c_void,
                vs_buf.data as *mut c_void,
                &ldvs,
                qwork.as_mut_ptr() as *mut c_void,
                &lwork,
                std::ptr::null_mut(),
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "gees workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(qwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let mut work = vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        let eig_step = n * real_elem;
        let sel_step = 4usize;
        for index in 0..batch {
            let x_ptr =
                unsafe { (x_out_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let vs_ptr = unsafe { (vs_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let wr_ptr = unsafe { (wr_buf.data as *mut u8).add(index * eig_step) } as *mut c_void;
            let wi_ptr = unsafe { (wi_buf.data as *mut u8).add(index * eig_step) } as *mut c_void;
            let mut sdim_v: i32 = 0;
            let lwork_v = optimal_lwork as i32;
            let mut info_v: i32 = 0;
            unsafe {
                routine(
                    &mode,
                    &sort,
                    std::ptr::null(),
                    &n_i32,
                    x_ptr,
                    &lda,
                    &mut sdim_v,
                    wr_ptr,
                    wi_ptr,
                    vs_ptr,
                    &ldvs,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    std::ptr::null_mut(),
                    &mut info_v,
                );
                *(sel.data as *mut i32).add(index) = 0;
                *(info_b.data as *mut i32).add(index) = info_v;
                let _ = sel_step;
            }
        }
        std::ptr::null_mut()
    } else {
        let Some(eig_out) = (unsafe { ret_buffer(frame, 2) }) else {
            return invalid_argument(api, "schur expects result 2 (eigvals)");
        };
        let Some(sel_buf) = (unsafe { ret_buffer(frame, 3) }) else {
            return invalid_argument(api, "schur expects result 3 (selected)");
        };
        let Some(info_buf) = (unsafe { ret_buffer(frame, 4) }) else {
            return invalid_argument(api, "schur expects result 4 (info)");
        };
        let eig_buf = unsafe { &*eig_out };
        let sel = unsafe { &*sel_buf };
        let info_b = unsafe { &*info_buf };
        let Some(symbol) = lapack_symbol(&format!("{prefix}gees_")) else {
            return unimplemented(api, "LAPACK gees is not available (set RUST_JAX_LAPACK_LIB)");
        };
        let routine: GeesComplexFn = unsafe { std::mem::transmute(symbol) };
        let mut qwork: [u128; 2] = [0, 0];
        let mut sdim: i32 = 0;
        let lwork: i32 = -1;
        let mut info: i32 = 0;
        unsafe {
            routine(
                &mode,
                &sort,
                std::ptr::null(),
                &n_i32,
                x_out_buf.data as *mut c_void,
                &lda,
                &mut sdim,
                eig_buf.data as *mut c_void,
                vs_buf.data as *mut c_void,
                &ldvs,
                qwork.as_mut_ptr() as *mut c_void,
                &lwork,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut info,
            );
        }
        if info != 0 {
            return invalid_argument(api, "gees complex workspace query failed");
        }
        let optimal_lwork = if real_elem == 4 {
            unsafe { *(qwork.as_ptr() as *const f32) as f64 }
        } else {
            unsafe { *(qwork.as_ptr() as *const f64) }
        }
        .max(1.0)
        .ceil() as usize;
        let mut work = vec![0u128; (optimal_lwork * elem_size).div_ceil(16).max(1)];
        let mut rwork = vec![0u128; (n * real_elem).div_ceil(16).max(1)];
        let eig_step = n * elem_size;
        for index in 0..batch {
            let x_ptr =
                unsafe { (x_out_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let vs_ptr = unsafe { (vs_buf.data as *mut u8).add(index * x_step) } as *mut c_void;
            let eig_ptr = unsafe { (eig_buf.data as *mut u8).add(index * eig_step) } as *mut c_void;
            let mut sdim_v: i32 = 0;
            let lwork_v = optimal_lwork as i32;
            let mut info_v: i32 = 0;
            unsafe {
                routine(
                    &mode,
                    &sort,
                    std::ptr::null(),
                    &n_i32,
                    x_ptr,
                    &lda,
                    &mut sdim_v,
                    eig_ptr,
                    vs_ptr,
                    &ldvs,
                    work.as_mut_ptr() as *mut c_void,
                    &lwork_v,
                    rwork.as_mut_ptr() as *mut c_void,
                    std::ptr::null_mut(),
                    &mut info_v,
                );
                *(sel.data as *mut i32).add(index) = 0;
                *(info_b.data as *mut i32).add(index) = info_v;
            }
        }
        std::ptr::null_mut()
    }
}

// ---------------------------------------------------------------------------
// Exported typed handlers
// ---------------------------------------------------------------------------

macro_rules! cholesky_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { cholesky_handler(frame, $prefix, $elem) }
            }
        )*
    };
}

macro_rules! lu_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { lu_handler(frame, $prefix, $elem) }
            }
        )*
    };
}

cholesky_handlers!(
    (lapack_spotrf_ffi, "s", 4),
    (lapack_dpotrf_ffi, "d", 8),
    (lapack_cpotrf_ffi, "c", 8),
    (lapack_zpotrf_ffi, "z", 16),
);

lu_handlers!(
    (lapack_sgetrf_ffi, "s", 4),
    (lapack_dgetrf_ffi, "d", 8),
    (lapack_cgetrf_ffi, "c", 8),
    (lapack_zgetrf_ffi, "z", 16),
);

macro_rules! geqrf_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { geqrf_handler(frame, $prefix, $elem) }
            }
        )*
    };
}

geqrf_handlers!(
    (lapack_sgeqrf_ffi, "s", 4),
    (lapack_dgeqrf_ffi, "d", 8),
    (lapack_cgeqrf_ffi, "c", 8),
    (lapack_zgeqrf_ffi, "z", 16),
);

macro_rules! orgqr_handlers {
    ($(($name:ident, $symbol:literal, $elem:expr, $wprefix:literal)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { orgqr_handler(frame, $symbol, $elem, $wprefix) }
            }
        )*
    };
}

orgqr_handlers!(
    (lapack_sorgqr_ffi, "sorgqr_", 4, "s"),
    (lapack_dorgqr_ffi, "dorgqr_", 8, "d"),
    (lapack_cungqr_ffi, "cungqr_", 8, "c"),
    (lapack_zungqr_ffi, "zungqr_", 16, "z"),
);

macro_rules! eigh_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr, $complex:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { eigh_handler(frame, $prefix, $elem, $complex) }
            }
        )*
    };
}

eigh_handlers!(
    (lapack_ssyevd_ffi, "s", 4, false),
    (lapack_dsyevd_ffi, "d", 8, false),
    (lapack_cheevd_ffi, "c", 8, true),
    (lapack_zheevd_ffi, "z", 16, true),
);

macro_rules! svd_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr, $complex:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { svd_handler(frame, $prefix, $elem, $complex) }
            }
        )*
    };
}

svd_handlers!(
    (lapack_sgesdd_ffi, "s", 4, false),
    (lapack_dgesdd_ffi, "d", 8, false),
    (lapack_cgesdd_ffi, "c", 8, true),
    (lapack_zgesdd_ffi, "z", 16, true),
);

macro_rules! trsm_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr, $complex:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { trsm_handler(frame, $prefix, $elem, $complex) }
            }
        )*
    };
}

trsm_handlers!(
    (lapack_strsm_ffi, "s", 4, false),
    (lapack_dtrsm_ffi, "d", 8, false),
    (lapack_ctrsm_ffi, "c", 8, true),
    (lapack_ztrsm_ffi, "z", 16, true),
);

macro_rules! geqp3_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr, $complex:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { geqp3_handler(frame, $prefix, $elem, $complex) }
            }
        )*
    };
}

geqp3_handlers!(
    (lapack_sgeqp3_ffi, "s", 4, false),
    (lapack_dgeqp3_ffi, "d", 8, false),
    (lapack_cgeqp3_ffi, "c", 8, true),
    (lapack_zgeqp3_ffi, "z", 16, true),
);

macro_rules! schur_handlers {
    ($(($name:ident, $prefix:literal, $elem:expr, $complex:expr)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { schur_handler(frame, $prefix, $elem, $complex) }
            }
        )*
    };
}

schur_handlers!(
    (lapack_sgees_ffi, "s", 4, false),
    (lapack_dgees_ffi, "d", 8, false),
    (lapack_cgees_ffi, "c", 8, true),
    (lapack_zgees_ffi, "z", 16, true),
);

macro_rules! eig_handlers {
    ($(($name:ident, $prefix:literal)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(
                frame: *mut XLA_FFI_CallFrame,
            ) -> *mut XLA_FFI_Error {
                if unsafe { answer_metadata_query(&*frame) } {
                    return std::ptr::null_mut();
                }
                unsafe { eig_handler(frame, $prefix) }
            }
        )*
    };
}

eig_handlers!(
    (lapack_sgeev_ffi, "s"),
    (lapack_dgeev_ffi, "d"),
    (lapack_cgeev_ffi, "c"),
    (lapack_zgeev_ffi, "z"),
);

/// Implemented CPU LAPACK handlers, by custom-call target name.
const HANDLERS: &[(&str, XLA_FFI_Handler)] = &[
    ("lapack_spotrf_ffi", lapack_spotrf_ffi),
    ("lapack_dpotrf_ffi", lapack_dpotrf_ffi),
    ("lapack_cpotrf_ffi", lapack_cpotrf_ffi),
    ("lapack_zpotrf_ffi", lapack_zpotrf_ffi),
    ("lapack_sgetrf_ffi", lapack_sgetrf_ffi),
    ("lapack_dgetrf_ffi", lapack_dgetrf_ffi),
    ("lapack_cgetrf_ffi", lapack_cgetrf_ffi),
    ("lapack_zgetrf_ffi", lapack_zgetrf_ffi),
    ("lapack_sgeqrf_ffi", lapack_sgeqrf_ffi),
    ("lapack_dgeqrf_ffi", lapack_dgeqrf_ffi),
    ("lapack_cgeqrf_ffi", lapack_cgeqrf_ffi),
    ("lapack_zgeqrf_ffi", lapack_zgeqrf_ffi),
    ("lapack_sorgqr_ffi", lapack_sorgqr_ffi),
    ("lapack_dorgqr_ffi", lapack_dorgqr_ffi),
    ("lapack_cungqr_ffi", lapack_cungqr_ffi),
    ("lapack_zungqr_ffi", lapack_zungqr_ffi),
    ("lapack_ssyevd_ffi", lapack_ssyevd_ffi),
    ("lapack_dsyevd_ffi", lapack_dsyevd_ffi),
    ("lapack_cheevd_ffi", lapack_cheevd_ffi),
    ("lapack_zheevd_ffi", lapack_zheevd_ffi),
    ("lapack_sgesdd_ffi", lapack_sgesdd_ffi),
    ("lapack_dgesdd_ffi", lapack_dgesdd_ffi),
    ("lapack_cgesdd_ffi", lapack_cgesdd_ffi),
    ("lapack_zgesdd_ffi", lapack_zgesdd_ffi),
    ("lapack_strsm_ffi", lapack_strsm_ffi),
    ("lapack_dtrsm_ffi", lapack_dtrsm_ffi),
    ("lapack_ctrsm_ffi", lapack_ctrsm_ffi),
    ("lapack_ztrsm_ffi", lapack_ztrsm_ffi),
    ("lapack_sgeqp3_ffi", lapack_sgeqp3_ffi),
    ("lapack_dgeqp3_ffi", lapack_dgeqp3_ffi),
    ("lapack_cgeqp3_ffi", lapack_cgeqp3_ffi),
    ("lapack_zgeqp3_ffi", lapack_zgeqp3_ffi),
    ("lapack_sgees_ffi", lapack_sgees_ffi),
    ("lapack_dgees_ffi", lapack_dgees_ffi),
    ("lapack_cgees_ffi", lapack_cgees_ffi),
    ("lapack_zgees_ffi", lapack_zgees_ffi),
    ("lapack_sgeev_ffi", lapack_sgeev_ffi),
    ("lapack_dgeev_ffi", lapack_dgeev_ffi),
    ("lapack_cgeev_ffi", lapack_cgeev_ffi),
    ("lapack_zgeev_ffi", lapack_zgeev_ffi),
];

// ---------------------------------------------------------------------------
// PJRT FFI extension registration
// ---------------------------------------------------------------------------

#[repr(C)]
struct PjrtExtensionBase {
    struct_size: usize,
    type_id: i32,
    next: *mut PjrtExtensionBase,
}

#[repr(C)]
struct PjrtFfiRegisterHandlerArgs {
    struct_size: usize,
    target_name: *const c_char,
    target_name_size: usize,
    handler: *mut c_void,
    platform_name: *const c_char,
    platform_name_size: usize,
    traits: u32,
}

type PjrtFfiRegisterHandler = unsafe extern "C" fn(*mut PjrtFfiRegisterHandlerArgs) -> *mut c_void;

/// `PJRT_Extension_Type_FFI` in the pinned PJRT C API.
const PJRT_EXTENSION_TYPE_FFI: i32 = 5;

static REGISTERED: OnceLock<bool> = OnceLock::new();

/// Register the implemented CPU LAPACK FFI handlers with the plugin's FFI extension.
///
/// The FFI extension is found through the `extension_start` chain of the plugin's `PJRT_Api`
/// (`PJRT_Extension_Type_FFI = 5`), then `PJRT_FFI_Register_Handler` is called for each target
/// with platform `Host` (the XLA CPU platform name).
pub fn register_cpu_handlers(api: *const crate::pjrt_c_api::PJRT_Api) -> Result<(), String> {
    if api.is_null() {
        return Err("null PJRT API".to_owned());
    }
    let already = *REGISTERED.get_or_init(|| {
        let api_ref = unsafe { &*api };
        let mut extension = api_ref.extension_start as *mut PjrtExtensionBase;
        let mut ffi_extension: Option<*mut PjrtExtensionBase> = None;
        let mut guard = 0;
        while !extension.is_null() && guard < 64 {
            let ext = unsafe { &*extension };
            if ext.type_id == PJRT_EXTENSION_TYPE_FFI {
                ffi_extension = Some(extension);
                break;
            }
            extension = ext.next;
            guard += 1;
        }
        let Some(ffi_extension) = ffi_extension else {
            return false;
        };
        let ext = unsafe { &*ffi_extension };
        if ext.struct_size < 48 {
            return false;
        }
        // PJRT_FFI_Extension = base (24 bytes) + type_register + user_data_add + register_handler.
        let words = ffi_extension as *const usize;
        let register_ptr = unsafe { *words.add(5) };
        if register_ptr == 0 {
            return false;
        }
        let register_handler: PjrtFfiRegisterHandler = unsafe { std::mem::transmute(register_ptr) };
        let platform = "Host";
        for (name, handler) in HANDLERS {
            let mut args = PjrtFfiRegisterHandlerArgs {
                // `PJRT_DEFINE_STRUCT_TRAITS(..., traits)` = offsetof(traits) + sizeof(traits)
                // = 48 + 4, without the trailing alignment padding of the C struct.
                struct_size: 52,
                target_name: name.as_ptr() as *const c_char,
                target_name_size: name.len(),
                handler: *handler as *mut c_void,
                platform_name: platform.as_ptr() as *const c_char,
                platform_name_size: platform.len(),
                traits: 0,
            };
            let error = unsafe { register_handler(&mut args) };
            if !error.is_null() {
                return false;
            }
        }
        true
    });
    if already {
        Ok(())
    } else {
        Err("PJRT FFI extension could not register the LAPACK handlers".to_owned())
    }
}

/// Whether a LAPACK implementation could be located in this process.
pub fn lapack_available() -> bool {
    lapack_library().is_some()
}
