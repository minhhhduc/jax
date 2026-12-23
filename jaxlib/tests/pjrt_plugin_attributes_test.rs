mod common;

use jaxlib::pjrt_c_api::PJRT_API_PREFIX_SIZE;
use jaxlib::pjrt_error::{NativePjrtErrorCode, PjrtKnownErrorCode};
use jaxlib::pjrt_loader::PjrtApiLoader;
use jaxlib::pjrt_plugin::{
    PJRT_PLUGIN_ATTRIBUTES_API_END, PJRT_PLUGIN_ATTRIBUTES_ARGS_SIZE,
    PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET, PjrtNamedValueError, PjrtNamedValueValue,
    PjrtPluginAttributesApiError, PjrtPluginAttributesError, plugin_attributes_api,
};

type Reset = unsafe extern "C" fn();
type SetInt = unsafe extern "C" fn(i32);
type Count = unsafe extern "C" fn() -> i32;
type Size = unsafe extern "C" fn() -> usize;

fn fixture() -> common::CFixture {
    common::CFixture::compile_and_open(
        "pjrt-plugin-attributes-fixture",
        "pjrt_plugin_attributes",
        &["-std=c11", "-Wall", "-Wextra", "-Werror"],
    )
}

fn load_and_bind(fixture: &common::CFixture) -> PjrtApiLoader {
    let loader = unsafe { PjrtApiLoader::load(fixture.path()) }.unwrap();
    let api = loader.api().unwrap();
    // SAFETY: This is the trusted fixture and its covered table bytes and
    // callbacks remain readable/callable while the loader is borrowed.
    unsafe { plugin_attributes_api(&api) }.unwrap();
    loader
}

#[test]
fn c_probe_matches_attributes_layout() {
    let fixture = fixture();
    let c_offset: Size =
        unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_c_slot_offset\0") };
    let c_end: Size = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_c_slot_end\0") };
    let c_args: Size = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_c_args_size\0") };
    let c_named: Size =
        unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_c_named_size\0") };
    assert_eq!(PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET, unsafe { c_offset() });
    assert_eq!(PJRT_PLUGIN_ATTRIBUTES_API_END, unsafe { c_end() });
    assert_eq!(PJRT_PLUGIN_ATTRIBUTES_ARGS_SIZE, unsafe { c_args() });
    assert_eq!(jaxlib::pjrt_plugin::PJRT_NAMED_VALUE_SIZE, unsafe {
        c_named()
    });
    assert_eq!(
        PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET,
        PJRT_API_PREFIX_SIZE + 32
    );
    fixture.close();
}

#[test]
fn successful_query_copies_all_five_kinds_and_survives_unload() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_reset\0") };
    let calls: Count = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_calls\0") };
    unsafe { reset() };
    let mut loader = load_and_bind(&fixture);
    let values = {
        let api = loader.api().unwrap();
        let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
        // SAFETY: The fixture records process-lifetime output and uses the
        // exact pinned ABI; its owner remains loaded through this call.
        unsafe { bound.attributes() }.unwrap()
    };
    assert_eq!(unsafe { calls() }, 1);
    assert_eq!(values[0].name, b"na\0m");
    assert_eq!(
        values[0].value,
        PjrtNamedValueValue::String(b"v\0x".to_vec())
    );
    assert_eq!(values[1].value, PjrtNamedValueValue::Int64(-123));
    assert_eq!(
        values[2].value,
        PjrtNamedValueValue::Int64List(vec![-7, 0, i64::MAX])
    );
    assert_eq!(values[3].value, PjrtNamedValueValue::Float(1.25));
    assert_eq!(values[4].value, PjrtNamedValueValue::Bool(true));
    loader.close().unwrap();
    assert_eq!(values[0].name, b"na\0m");
    fixture.close();
}

#[test]
fn native_error_is_owned_and_destroyed_once_without_retry() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_reset\0") };
    let set_mode: SetInt = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_set_mode\0") };
    let calls: Count = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_calls\0") };
    let destroys: Count =
        unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_destroy_calls\0") };
    unsafe {
        reset();
        set_mode(1);
    }
    let mut loader = load_and_bind(&fixture);
    let error = {
        let api = loader.api().unwrap();
        let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
        // SAFETY: See the successful fixture test.
        unsafe { bound.attributes() }.unwrap_err()
    };
    match error {
        PjrtPluginAttributesError::Native(error) => {
            assert_eq!(
                error.code(),
                NativePjrtErrorCode::Known(PjrtKnownErrorCode::InvalidArgument)
            );
            assert_eq!(error.message(), b"fixture attributes failed");
        }
        other => panic!("unexpected attributes error: {other:?}"),
    }
    assert_eq!(unsafe { calls() }, 1);
    assert_eq!(unsafe { destroys() }, 1);
    loader.close().unwrap();
    fixture.close();
}

#[test]
fn malformed_records_are_rejected_without_union_ub() {
    for mode in 2..=7 {
        let fixture = fixture();
        let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_reset\0") };
        let set_mode: SetInt =
            unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_set_mode\0") };
        unsafe {
            reset();
            set_mode(mode);
        }
        let mut loader = load_and_bind(&fixture);
        let result = {
            let api = loader.api().unwrap();
            let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
            // SAFETY: The fixture's malformed records remain inside the
            // operation contract; the adapter must reject before unsafe reads.
            unsafe { bound.attributes() }
        };
        let error = match result {
            Ok(values) => panic!("mode {mode} unexpectedly succeeded with {values:?}"),
            Err(error) => error,
        };
        assert!(
            matches!(error, PjrtPluginAttributesError::Malformed(_)),
            "mode {mode}: {error}"
        );
        loader.close().unwrap();
        fixture.close();
    }
    for mode in 9..=10 {
        let fixture = fixture();
        let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_reset\0") };
        let set_mode: SetInt =
            unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_set_mode\0") };
        unsafe {
            reset();
            set_mode(mode);
        }
        let mut loader = load_and_bind(&fixture);
        let result = {
            let api = loader.api().unwrap();
            let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
            // SAFETY: The fixture's oversized lengths remain inside the
            // operation contract; checked arithmetic must reject them first.
            unsafe { bound.attributes() }
        };
        assert!(matches!(
            result,
            Err(PjrtPluginAttributesError::Malformed(_))
        ));
        loader.close().unwrap();
        fixture.close();
    }
}

#[test]
fn zero_count_accepts_null_and_short_or_null_slots_do_not_call() {
    let first_fixture = fixture();
    let reset: Reset = unsafe { first_fixture.symbol(b"pjrt_plugin_attributes_fixture_reset\0") };
    let set_mode: SetInt =
        unsafe { first_fixture.symbol(b"pjrt_plugin_attributes_fixture_set_mode\0") };
    let calls: Count = unsafe { first_fixture.symbol(b"pjrt_plugin_attributes_fixture_calls\0") };
    unsafe {
        reset();
        set_mode(8);
    }
    let mut loader = load_and_bind(&first_fixture);
    {
        let api = loader.api().unwrap();
        let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
        // SAFETY: Mode 8 returns zero count and process-lifetime fixture data.
        assert!(unsafe { bound.attributes() }.unwrap().is_empty());
    }
    assert_eq!(unsafe { calls() }, 1);
    loader.close().unwrap();
    first_fixture.close();

    let second_fixture = fixture();
    let set_size: unsafe extern "C" fn(usize) =
        unsafe { second_fixture.symbol(b"pjrt_plugin_attributes_fixture_set_table_size\0") };
    unsafe { set_size(PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET) };
    let mut loader = unsafe { PjrtApiLoader::load(second_fixture.path()) }.unwrap();
    {
        let api = loader.api().unwrap();
        let error = unsafe { plugin_attributes_api(&api) }.unwrap_err();
        assert!(matches!(
            error,
            PjrtPluginAttributesApiError::SlotNotCovered { .. }
        ));
    }
    loader.close().unwrap();
    second_fixture.close();

    let third_fixture = fixture();
    let set_null: SetInt =
        unsafe { third_fixture.symbol(b"pjrt_plugin_attributes_fixture_set_null_attributes\0") };
    unsafe { set_null(1) };
    let mut loader = unsafe { PjrtApiLoader::load(third_fixture.path()) }.unwrap();
    {
        let api = loader.api().unwrap();
        let error = unsafe { plugin_attributes_api(&api) }.unwrap_err();
        assert!(matches!(
            error,
            PjrtPluginAttributesApiError::NullFunctionPointer { .. }
        ));
    }
    loader.close().unwrap();
    third_fixture.close();
}

#[test]
fn unknown_tag_is_retained_in_diagnostic_without_reading_union() {
    let fixture = fixture();
    let reset: Reset = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_reset\0") };
    let set_mode: SetInt = unsafe { fixture.symbol(b"pjrt_plugin_attributes_fixture_set_mode\0") };
    unsafe {
        reset();
        set_mode(3);
    }
    let mut loader = load_and_bind(&fixture);
    {
        let api = loader.api().unwrap();
        let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
        let error = unsafe { bound.attributes() }.unwrap_err();
        assert!(matches!(
            error,
            PjrtPluginAttributesError::Malformed(PjrtNamedValueError::UnknownType {
                index: 0,
                raw_type: 99
            })
        ));
    }
    loader.close().unwrap();
    fixture.close();
}
