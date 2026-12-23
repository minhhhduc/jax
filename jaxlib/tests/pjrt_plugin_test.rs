mod common;

use jaxlib::pjrt_c_api::PJRT_API_PREFIX_SIZE;
use jaxlib::pjrt_error::{NativePjrtErrorCode, PjrtErrorApiError, PjrtKnownErrorCode};
use jaxlib::pjrt_loader::PjrtApiLoader;
use jaxlib::pjrt_plugin::{
    PJRT_PLUGIN_INITIALIZE_API_END, PJRT_PLUGIN_INITIALIZE_ARGS_SIZE,
    PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET, PjrtPluginApiError, PjrtPluginInitializeError,
    initialize_pjrt_plugin, plugin_api,
};

type Reset = unsafe extern "C" fn();
type SetFailure = unsafe extern "C" fn(i32);
type SetTableSize = unsafe extern "C" fn(usize);
type SetNullInitialize = unsafe extern "C" fn(i32);
type SetNullError = unsafe extern "C" fn(i32);
type Count = unsafe extern "C" fn() -> i32;
type Size = unsafe extern "C" fn() -> usize;

fn fixture() -> common::CFixture {
    common::CFixture::compile_and_open(
        "pjrt-plugin-fixture",
        "pjrt_plugin_initialize",
        &["-std=c11", "-Wall", "-Wextra", "-Werror"],
    )
}

#[test]
fn c_probe_matches_target_abi_constants() {
    let fixture = fixture();
    let c_offset: Size = unsafe { fixture.symbol(b"pjrt_plugin_fixture_c_slot_offset\0") };
    let c_end: Size = unsafe { fixture.symbol(b"pjrt_plugin_fixture_c_slot_end\0") };
    let c_args: Size = unsafe { fixture.symbol(b"pjrt_plugin_fixture_c_args_size\0") };
    assert_eq!(PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET, unsafe { c_offset() });
    assert_eq!(PJRT_PLUGIN_INITIALIZE_API_END, unsafe { c_end() });
    assert_eq!(PJRT_PLUGIN_INITIALIZE_ARGS_SIZE, unsafe { c_args() });
    assert_eq!(
        PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET,
        PJRT_API_PREFIX_SIZE + 24
    );
    fixture.close();
}

#[test]
fn successful_initialization_uses_exact_args_and_unloads_after_owner_close() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_fixture_reset\0") };
    let calls: Count = unsafe { fixture.symbol(b"pjrt_plugin_fixture_initialize_calls\0") };
    let args_size: Size =
        unsafe { fixture.symbol(b"pjrt_plugin_fixture_last_initialize_size\0") };
    let extension_null: Count =
        unsafe { fixture.symbol(b"pjrt_plugin_fixture_last_extension_was_null\0") };
    unsafe { reset() };
    let mut loader = unsafe { PjrtApiLoader::load(fixture.path()) }.unwrap();
    {
        let api = loader.api().unwrap();
        // SAFETY: This is the trusted C fixture, whose covered slots have the
        // pinned ABI and remain loaded for the API borrow.
        unsafe { initialize_pjrt_plugin(&api) }.unwrap();
    }
    assert_eq!(unsafe { calls() }, 1);
    assert_eq!(unsafe { args_size() }, PJRT_PLUGIN_INITIALIZE_ARGS_SIZE);
    assert_eq!(unsafe { extension_null() }, 1);
    loader.close().unwrap();
    fixture.close();
}

#[test]
fn native_error_is_copied_destroyed_once_and_explicit_retry_is_possible() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_fixture_reset\0") };
    let set_failure: SetFailure = unsafe { fixture.symbol(b"pjrt_plugin_fixture_set_failure\0") };
    let calls: Count = unsafe { fixture.symbol(b"pjrt_plugin_fixture_initialize_calls\0") };
    let destroys: Count = unsafe { fixture.symbol(b"pjrt_plugin_fixture_destroy_calls\0") };
    unsafe { reset() };
    unsafe { set_failure(1) };
    let mut loader = unsafe { PjrtApiLoader::load(fixture.path()) }.unwrap();
    {
        let api = loader.api().unwrap();
        // SAFETY: See the successful fixture test.
        let bound = unsafe { plugin_api(&api) }.unwrap();
        // One explicit invocation makes one native call; it does not retry.
        let first = unsafe { bound.initialize() }.unwrap_err();
        match first {
            PjrtPluginInitializeError::Native(error) => {
                assert_eq!(
                    error.code(),
                    NativePjrtErrorCode::Known(PjrtKnownErrorCode::FailedPrecondition)
                );
                assert_eq!(error.message(), b"fixture initialization failed");
            }
            other => panic!("unexpected initialization error: {other:?}"),
        }
        assert_eq!(unsafe { calls() }, 1);
        assert_eq!(unsafe { destroys() }, 1);
        unsafe { set_failure(0) };
        unsafe { bound.initialize() }.unwrap();
        assert_eq!(unsafe { calls() }, 2);
    }
    loader.close().unwrap();
    fixture.close();
}

#[test]
fn undersized_and_null_initialize_slots_are_rejected_before_call() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_fixture_reset\0") };
    let set_size: SetTableSize =
        unsafe { fixture.symbol(b"pjrt_plugin_fixture_set_table_size\0") };
    let set_null: SetNullInitialize =
        unsafe { fixture.symbol(b"pjrt_plugin_fixture_set_null_initialize\0") };
    let calls: Count = unsafe { fixture.symbol(b"pjrt_plugin_fixture_initialize_calls\0") };
    unsafe { reset() };
    let mut loader = unsafe { PjrtApiLoader::load(fixture.path()) }.unwrap();
    {
        let api = loader.api().unwrap();
        unsafe { set_size(PJRT_ERROR_API_END_FOR_TEST) };
        // SAFETY: The fixture still provides the readable prefix promised by
        // the loader; the adapter must stop before reading the init slot.
        let error = unsafe { plugin_api(&api) }.unwrap_err();
        assert!(matches!(error, PjrtPluginApiError::SlotNotCovered { .. }));
        assert_eq!(unsafe { calls() }, 0);
        unsafe { set_size(usize::MAX) };
        unsafe { set_null(1) };
        let error = unsafe { plugin_api(&api) }.unwrap_err();
        assert!(matches!(
            error,
            PjrtPluginApiError::NullFunctionPointer { .. }
        ));
    }
    loader.close().unwrap();
    fixture.close();
}

// PJRT_ERROR_API_END is intentionally kept local to the test so the short
// table case cannot accidentally depend on the initialization constant.
const PJRT_ERROR_API_END_FOR_TEST: usize = PJRT_API_PREFIX_SIZE + 3 * std::mem::size_of::<usize>();

#[test]
fn error_transport_slot_failure_is_reported_without_initialization() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_fixture_reset\0") };
    let set_size: SetTableSize =
        unsafe { fixture.symbol(b"pjrt_plugin_fixture_set_table_size\0") };
    let set_null: SetNullError =
        unsafe { fixture.symbol(b"pjrt_plugin_fixture_set_null_error\0") };
    unsafe { reset() };
    let mut loader = unsafe { PjrtApiLoader::load(fixture.path()) }.unwrap();
    {
        let api = loader.api().unwrap();
        unsafe { set_size(usize::MAX) };
        unsafe { set_null(0) };
        let error = unsafe { plugin_api(&api) }.unwrap_err();
        assert!(matches!(
            error,
            PjrtPluginApiError::ErrorApi(PjrtErrorApiError::NullFunctionPointer { .. })
        ));
    }
    loader.close().unwrap();
    fixture.close();
}
