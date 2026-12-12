#![cfg(windows)]

use std::ffi::c_void;
use std::mem::size_of;
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use jaxlib::pjrt_error::{
    NativePjrtErrorCode, PJRT_ERROR_DESTROY_ARGS_SIZE, PJRT_ERROR_GET_CODE_ARGS_SIZE,
    PJRT_ERROR_MESSAGE_ARGS_SIZE, PjrtErrorMessageDiagnostic, error_api,
};
use jaxlib::pjrt_error::{
    PJRT_Error, PJRT_Error_Destroy_Args, PJRT_Error_GetCode_Args, PJRT_Error_Message_Args,
};
use jaxlib::pjrt_loader::PjrtApiLoader;

type Hmodule = *mut c_void;
type NewError = unsafe extern "C" fn(i32, *const u8, usize, i32, i32) -> *mut PJRT_Error;
type Reset = unsafe extern "C" fn();
type Count = unsafe extern "C" fn() -> i32;
type SetSize = unsafe extern "C" fn(usize);
type SetSlot = unsafe extern "C" fn(i32);

unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> Hmodule;
    fn GetProcAddress(module: Hmodule, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: Hmodule) -> i32;
}

fn fixture() -> (PathBuf, Hmodule) {
    let compiler =
        PathBuf::from(std::env::var_os("CC").expect("CC must name the fixture compiler"));
    let target = Command::new(&compiler)
        .arg("-dumpmachine")
        .output()
        .expect("probe configured fixture compiler");
    assert!(target.status.success());
    assert_eq!(
        String::from_utf8_lossy(&target.stdout).trim(),
        "x86_64-w64-mingw32"
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("target")
        .join(format!(
            "pjrt-error-fixture-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&root).unwrap();
    let output = root.join("pjrt_error_transport.dll");
    let status = Command::new(&compiler)
        .args(["-shared"])
        .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native/tests/pjrt_error_transport.c"))
        .arg("-o")
        .arg(&output)
        .status()
        .expect("compile fixture");
    assert!(status.success());
    let wide: Vec<u16> = output.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: The path is NUL terminated and the DLL is the fixture compiled above.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    assert!(!module.is_null());
    (root, module)
}

unsafe fn symbol<T>(module: Hmodule, name: &[u8]) -> T {
    // SAFETY: The fixture exports each requested symbol with the exact type below.
    let pointer = unsafe { GetProcAddress(module, name.as_ptr()) };
    assert!(!pointer.is_null());
    // SAFETY: This is the corresponding exported C function pointer type.
    unsafe { std::mem::transmute_copy(&pointer) }
}

fn cleanup(root: PathBuf, module: Hmodule) {
    // SAFETY: No function pointers are used after the module is released.
    let released = unsafe { FreeLibrary(module) };
    assert_ne!(released, 0, "FreeLibrary failed for fixture");
    std::fs::remove_file(root.join("pjrt_error_transport.dll")).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn native_argument_prefix_sizes_match_pinned_abi() {
    assert_eq!(size_of::<PJRT_Error_Destroy_Args>(), 24);
    assert_eq!(size_of::<PJRT_Error_Message_Args>(), 40);
    assert_eq!(size_of::<PJRT_Error_GetCode_Args>(), 32);
    assert_eq!(PJRT_ERROR_DESTROY_ARGS_SIZE, 24);
    assert_eq!(PJRT_ERROR_MESSAGE_ARGS_SIZE, 40);
    assert_eq!(PJRT_ERROR_GET_CODE_ARGS_SIZE, 28);
}

#[test]
fn real_fixture_copies_primary_and_preserves_unknown_code() {
    let (root, module) = fixture();
    let reset: Reset = unsafe { symbol(module, b"pjrt_fixture_reset_counters\0") };
    let count: Count = unsafe { symbol(module, b"pjrt_fixture_primary_destroy_count\0") };
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    unsafe { reset() };
    let bytes = [b'a', 0, 0xff, b'b'];
    // SAFETY: The fixture allocates and copies this byte string.
    let raw = unsafe { new_error(1234, bytes.as_ptr(), bytes.len(), 0, 0) };
    assert!(!raw.is_null());
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    let error = {
        let view = loader.api().unwrap();
        // SAFETY: The fixture table is readable through the three slots and
        // its callbacks are the exact pinned C ABI for this borrow.
        let api = unsafe { error_api(&view) }.unwrap();
        // SAFETY: `raw` came from this fixture and this exact API table.
        unsafe { api.convert_raw(raw) }.unwrap()
    };
    assert_eq!(error.message(), bytes);
    assert_eq!(error.code(), NativePjrtErrorCode::Unknown(1234));
    assert_eq!(unsafe { count() }, 1);
    loader.close().unwrap();
    cleanup(root, module);
}

#[test]
fn empty_and_oversized_message_lengths_are_bounded() {
    let (root, module) = fixture();
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    for (mode, expected) in [
        (0, None),
        (2, None),
        (
            3,
            Some(PjrtErrorMessageDiagnostic::LengthExceedsIsize { length: usize::MAX }),
        ),
        (
            5,
            Some(PjrtErrorMessageDiagnostic::PointerRangeOverflow {
                address: usize::MAX - 1,
                length: 4,
            }),
        ),
    ] {
        let input_size = if mode == 0 { 0 } else { 7 };
        let raw = unsafe { new_error(3, b"payload".as_ptr(), input_size, mode, 0) };
        let error = {
            let view = loader.api().unwrap();
            let api = unsafe { error_api(&view) }.unwrap();
            unsafe { api.convert_raw(raw) }.unwrap()
        };
        assert_eq!(error.message(), b"");
        assert_eq!(error.message_diagnostic(), expected.as_ref());
    }
    loader.close().unwrap();
    cleanup(root, module);
}

#[test]
fn null_result_is_success_and_all_known_codes_are_preserved() {
    let (root, module) = fixture();
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    {
        let view = loader.api().unwrap();
        let api = unsafe { error_api(&view) }.unwrap();
        // PJRT operations use null to signal success.
        assert_eq!(
            unsafe { api.convert_result(std::ptr::null_mut()) }.unwrap(),
            None
        );
    }
    for raw_code in 0..=16 {
        let raw = unsafe { new_error(raw_code, b"known".as_ptr(), 5, 0, 0) };
        let error = {
            let view = loader.api().unwrap();
            let api = unsafe { error_api(&view) }.unwrap();
            unsafe { api.convert_raw(raw) }.unwrap()
        };
        assert_eq!(error.code(), NativePjrtErrorCode::from_raw(raw_code));
    }
    loader.close().unwrap();
    cleanup(root, module);
}

#[test]
fn table_size_and_null_slot_guards_precede_function_calls() {
    let (root, module) = fixture();
    let set_size: SetSize = unsafe { symbol(module, b"pjrt_fixture_set_table_size\0") };
    let set_slot: SetSlot = unsafe { symbol(module, b"pjrt_fixture_set_null_slot\0") };
    let restore: Reset = unsafe { symbol(module, b"pjrt_fixture_restore_slots\0") };
    let path = root.join("pjrt_error_transport.dll");
    for (size, required) in [(40, 48), (48, 56), (56, 64)] {
        unsafe { set_size(size) };
        let loader = unsafe { PjrtApiLoader::load(&path) }.unwrap();
        let error = {
            let view = loader.api().unwrap();
            unsafe { error_api(&view) }.unwrap_err()
        };
        assert!(
            matches!(error, jaxlib::pjrt_error::PjrtErrorApiError::SlotNotCovered { required: actual, .. } if actual == required)
        );
        let mut loader = loader;
        loader.close().unwrap();
    }
    unsafe { restore() };
    for slot in 0..3 {
        unsafe { set_slot(slot) };
        let loader = unsafe { PjrtApiLoader::load(&path) }.unwrap();
        let error = {
            let view = loader.api().unwrap();
            unsafe { error_api(&view) }.unwrap_err()
        };
        assert!(matches!(
            error,
            jaxlib::pjrt_error::PjrtErrorApiError::NullFunctionPointer { .. }
        ));
        let mut loader = loader;
        loader.close().unwrap();
        unsafe { restore() };
    }
    cleanup(root, module);
}

#[test]
fn malformed_message_is_diagnostic_and_still_destroyed() {
    let (root, module) = fixture();
    let reset: Reset = unsafe { symbol(module, b"pjrt_fixture_reset_counters\0") };
    let count: Count = unsafe { symbol(module, b"pjrt_fixture_primary_destroy_count\0") };
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    unsafe { reset() };
    let raw = unsafe { new_error(3, b"bad".as_ptr(), 3, 1, 0) };
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    let error = {
        let view = loader.api().unwrap();
        let api = unsafe { error_api(&view) }.unwrap();
        unsafe { api.convert_raw(raw) }.unwrap()
    };
    assert!(matches!(
        error.message_diagnostic(),
        Some(PjrtErrorMessageDiagnostic::NullPointerWithPositiveLength { length: 7 })
    ));
    assert_eq!(unsafe { count() }, 1);
    loader.close().unwrap();
    cleanup(root, module);
}

#[test]
fn allocation_failure_still_destroys_primary_once() {
    let (root, module) = fixture();
    let reset: Reset = unsafe { symbol(module, b"pjrt_fixture_reset_counters\0") };
    let count: Count = unsafe { symbol(module, b"pjrt_fixture_primary_destroy_count\0") };
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    unsafe { reset() };
    let raw = unsafe { new_error(3, b"alloc-fail".as_ptr(), 9, 4, 0) };
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    let result = {
        let view = loader.api().unwrap();
        let api = unsafe { error_api(&view) }.unwrap();
        unsafe { api.convert_raw(raw) }
    };
    assert!(matches!(
        result,
        Err(jaxlib::pjrt_error::PjrtErrorConversionError::Allocation { .. })
    ));
    assert_eq!(unsafe { count() }, 1);
    loader.close().unwrap();
    cleanup(root, module);
}

#[test]
fn secondary_code_error_is_separate_and_destroyed_once() {
    let (root, module) = fixture();
    let reset: Reset = unsafe { symbol(module, b"pjrt_fixture_reset_counters\0") };
    let primary_count: Count = unsafe { symbol(module, b"pjrt_fixture_primary_destroy_count\0") };
    let secondary_count: Count =
        unsafe { symbol(module, b"pjrt_fixture_secondary_destroy_count\0") };
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    unsafe { reset() };
    let raw = unsafe { new_error(13, b"primary".as_ptr(), 7, 0, 1) };
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    let error = {
        let view = loader.api().unwrap();
        let api = unsafe { error_api(&view) }.unwrap();
        unsafe { api.convert_raw(raw) }.unwrap()
    };
    assert_eq!(error.message(), b"primary");
    assert_eq!(error.code(), NativePjrtErrorCode::Unavailable);
    assert_eq!(error.code_diagnostic().unwrap().message(), b"code-fail");
    assert_eq!(unsafe { primary_count() }, 1);
    assert_eq!(unsafe { secondary_count() }, 1);
    loader.close().unwrap();
    cleanup(root, module);
}

#[test]
fn secondary_allocation_failure_preserves_primary_and_destroys_both_once() {
    let (root, module) = fixture();
    let reset: Reset = unsafe { symbol(module, b"pjrt_fixture_reset_counters\0") };
    let primary_count: Count = unsafe { symbol(module, b"pjrt_fixture_primary_destroy_count\0") };
    let secondary_count: Count =
        unsafe { symbol(module, b"pjrt_fixture_secondary_destroy_count\0") };
    let new_error: NewError = unsafe { symbol(module, b"pjrt_fixture_new_error\0") };
    unsafe { reset() };
    let raw = unsafe { new_error(13, b"primary".as_ptr(), 7, 6, 1) };
    let mut loader = unsafe { PjrtApiLoader::load(root.join("pjrt_error_transport.dll")) }.unwrap();
    let error = {
        let view = loader.api().unwrap();
        let api = unsafe { error_api(&view) }.unwrap();
        unsafe { api.convert_raw(raw) }.unwrap()
    };
    assert_eq!(error.message(), b"primary");
    assert_eq!(error.code(), NativePjrtErrorCode::Unavailable);
    let diagnostic = error.code_diagnostic().unwrap();
    assert_eq!(diagnostic.message(), b"");
    assert_eq!(diagnostic.message_diagnostic(), None);
    assert_eq!(
        diagnostic.allocation_diagnostic().unwrap().requested(),
        isize::MAX as usize
    );
    assert_eq!(unsafe { primary_count() }, 1);
    assert_eq!(unsafe { secondary_count() }, 1);
    loader.close().unwrap();
    cleanup(root, module);
}
