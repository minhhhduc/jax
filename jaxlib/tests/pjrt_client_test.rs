use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Barrier};

mod common;

use jaxlib::pjrt_buffer::{PJRT_Buffer, PjrtBufferError, PjrtBufferType};
use jaxlib::pjrt_c_api::PJRT_Api;
use jaxlib::pjrt_client::*;
use jaxlib::pjrt_executable::*;
use jaxlib::pjrt_loader::{PjrtApiLoader, PjrtLoaderError};
use jaxlib::pjrt_plugin::{PjrtNamedValueInput, PjrtNamedValueValue};

struct Fixture {
    inner: common::CFixture,
    output: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let inner = common::CFixture::compile_and_open("pjrt-client", "pjrt_client", &["-O0"]);
        let output = inner.path().to_path_buf();
        Self { inner, output }
    }

    unsafe fn function<T: Copy>(&self, name: &[u8]) -> T {
        unsafe { self.inner.symbol(name) }
    }

    unsafe fn reset(&self) {
        type Reset = unsafe extern "C" fn();
        let reset: Reset = unsafe { self.function(b"pjrt_client_fixture_reset\0") };
        // SAFETY: Exact fixture function pointer and loaded module.
        unsafe { reset() };
    }

    unsafe fn set_mode(&self, mode: i32) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_mode\0") };
        unsafe { set(mode) };
    }

    unsafe fn set_table_size(&self, size: usize) {
        type Set = unsafe extern "C" fn(usize);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_table_size\0") };
        unsafe { set(size) };
    }

    unsafe fn set_null_compile(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_null_compile\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_loaded_destroy(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_null_loaded_destroy\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_loaded_get_executable(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set =
            unsafe { self.function(b"pjrt_client_fixture_set_null_loaded_get_executable\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_loaded_addressable_devices(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set =
            unsafe { self.function(b"pjrt_client_fixture_set_null_loaded_addressable_devices\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_executable_destroy(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set =
            unsafe { self.function(b"pjrt_client_fixture_set_null_executable_destroy\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_executable_metadata(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set =
            unsafe { self.function(b"pjrt_client_fixture_set_null_executable_metadata\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_execute(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_null_execute\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_buffer_destroy(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_null_buffer_destroy\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_event_destroy(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_client_fixture_set_null_event_destroy\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn count(&self, symbol: &[u8]) -> i32 {
        type Count = unsafe extern "C" fn() -> i32;
        let count: Count = unsafe { self.function(symbol) };
        unsafe { count() }
    }

    unsafe fn size(&self, symbol: &[u8]) -> usize {
        type Size = unsafe extern "C" fn() -> usize;
        let size: Size = unsafe { self.function(symbol) };
        unsafe { size() }
    }

    unsafe fn pointer<T>(&self, symbol: &[u8]) -> *const T {
        type Pointer<T> = unsafe extern "C" fn() -> *const T;
        let pointer: Pointer<T> = unsafe { self.function(symbol) };
        unsafe { pointer() }
    }
}

fn fixture_size(fixture: &Fixture, symbol: &str) -> usize {
    let mut name = symbol.as_bytes().to_vec();
    name.push(0);
    // SAFETY: `symbol` names an exported size probe from this fixture.
    unsafe { fixture.size(&name) }
}

#[derive(Default)]
struct Store;

impl PjrtKeyValueStore for Store {
    fn get(&self, key: &[u8], timeout_in_ms: i32) -> Result<Vec<u8>, PjrtKeyValueError> {
        if key == b"error" {
            return Err(PjrtKeyValueError::new(7, b"provider failure\0".to_vec()).unwrap());
        }
        assert_eq!(key, b"k\0y");
        assert_eq!(timeout_in_ms, 17);
        Ok(Vec::new())
    }

    fn try_get(&self, key: &[u8]) -> Result<Vec<u8>, PjrtKeyValueError> {
        if key == b"error" {
            return Err(PjrtKeyValueError::new(7, b"try-get failure\0".to_vec()).unwrap());
        }
        assert_eq!(key, b"k\0y");
        Ok(b"try".to_vec())
    }

    fn put(&self, key: &[u8], value: &[u8]) -> Result<(), PjrtKeyValueError> {
        if key == b"error" {
            return Err(PjrtKeyValueError::new(7, b"put failure\0".to_vec()).unwrap());
        }
        assert_eq!(key, b"k\0y");
        assert_eq!(value, b"v\0x");
        Ok(())
    }
}

#[test]
fn concurrent_fixtures_keep_modes_and_counters_isolated() {
    let barrier = Arc::new(Barrier::new(2));
    let handles = [0, 7].into_iter().map(|mode| {
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            let setup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let fixture = Fixture::new();
                unsafe {
                    fixture.reset();
                    fixture.set_mode(mode);
                }
                let loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
                let api = loader.api().unwrap();
                let client = unsafe { PjrtClient::create(&api, &[], None) };
                drop(api);
                let created = unsafe { fixture.count(b"pjrt_client_fixture_create_calls\0") };
                let creation_succeeded = client.is_ok();
                (fixture, loader, client, created, creation_succeeded)
            }));
            barrier.wait();
            let (fixture, mut loader, client, created, creation_succeeded) = match setup {
                Ok(state) => state,
                Err(panic) => std::panic::resume_unwind(panic),
            };
            if let Ok(client) = client {
                client.destroy();
            }
            let destroyed = unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") };
            loader.close().unwrap();
            (
                fixture.inner.root().to_path_buf(),
                fixture.inner.raw_handle(),
                created,
                destroyed,
                creation_succeeded,
            )
        })
    });
    let handles: Vec<_> = handles.collect();
    let mut results: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect();
    let first = results.remove(0);
    let second = results.remove(0);
    assert_ne!(first.0, second.0);
    assert_ne!(first.1, second.1);
    assert_eq!((first.2, first.3, first.4), (1, 1, true));
    assert_eq!((second.2, second.3, second.4), (1, 0, false));
}

#[test]
fn provider_error_rejects_success_code_without_normalization() {
    let error = PjrtKeyValueError::new(0, b"not an error".to_vec()).unwrap_err();
    assert!(matches!(
        &error,
        PjrtKeyValueErrorConstructionError::SuccessCode { .. }
    ));
    assert_eq!(error.code(), 0);
    assert_eq!(error.message(), b"not an error");
    for code in 1..=16 {
        let error = PjrtKeyValueError::new(code, b"provider".to_vec()).unwrap();
        assert_eq!(error.code(), code);
        assert_eq!(error.message(), b"provider");
    }
    for code in [i32::MIN, -1, 17, i32::MAX] {
        let error = PjrtKeyValueError::new(code, b"raw diagnostic".to_vec()).unwrap_err();
        assert_eq!(error.code(), code);
        assert_eq!(error.message(), b"raw diagnostic");
        assert_eq!(error.invalid_code(), Some(code));
    }
}

fn options() -> Vec<PjrtNamedValueInput> {
    vec![
        PjrtNamedValueInput::new(
            b"string\0".to_vec(),
            PjrtNamedValueValue::String(b"v\0".to_vec()),
        ),
        PjrtNamedValueInput::new(b"int", PjrtNamedValueValue::Int64(-7)),
        PjrtNamedValueInput::new(b"list", PjrtNamedValueValue::Int64List(vec![-1, 2])),
        PjrtNamedValueInput::new(b"float", PjrtNamedValueValue::Float(1.5)),
        PjrtNamedValueInput::new(b"bool", PjrtNamedValueValue::Bool(true)),
    ]
}

#[test]
fn probes_match_pinned_abi_and_success_destroy() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    assert_eq!(PJRT_CLIENT_CREATE_ARGS_SIZE, 88);
    assert_eq!(PJRT_CLIENT_DESTROY_ARGS_SIZE, 24);
    assert_eq!(PJRT_CLIENT_API_END, 296);
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_create_slot_offset\0") },
        120
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_destroy_slot_offset\0") },
        128
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_api_end\0") },
        PJRT_CLIENT_API_END
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_create_args_size\0") },
        PJRT_CLIENT_CREATE_ARGS_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_destroy_args_size\0") },
        PJRT_CLIENT_DESTROY_ARGS_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_get_args_size\0") },
        PJRT_KEY_VALUE_GET_ARGS_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_try_get_args_size\0") },
        PJRT_KEY_VALUE_TRY_GET_ARGS_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_put_args_size\0") },
        PJRT_KEY_VALUE_PUT_ARGS_SIZE
    );
    let slots = [
        (
            "pjrt_client_fixture_platform_name_slot_offset",
            PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_process_index_slot_offset",
            PJRT_CLIENT_PROCESS_INDEX_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_platform_version_slot_offset",
            PJRT_CLIENT_PLATFORM_VERSION_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_devices_slot_offset",
            PJRT_CLIENT_DEVICES_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_addressable_devices_slot_offset",
            PJRT_CLIENT_ADDRESSABLE_DEVICES_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_lookup_device_slot_offset",
            PJRT_CLIENT_LOOKUP_DEVICE_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_lookup_addressable_device_slot_offset",
            PJRT_CLIENT_LOOKUP_ADDRESSABLE_DEVICE_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_description_id_slot_offset",
            PJRT_DEVICE_DESCRIPTION_ID_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_description_process_index_slot_offset",
            PJRT_DEVICE_DESCRIPTION_PROCESS_INDEX_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_description_kind_slot_offset",
            PJRT_DEVICE_DESCRIPTION_KIND_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_description_debug_string_slot_offset",
            PJRT_DEVICE_DESCRIPTION_DEBUG_STRING_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_description_to_string_slot_offset",
            PJRT_DEVICE_DESCRIPTION_TO_STRING_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_device_get_description_slot_offset",
            PJRT_DEVICE_GET_DESCRIPTION_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_device_is_addressable_slot_offset",
            PJRT_DEVICE_IS_ADDRESSABLE_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_device_local_hardware_id_slot_offset",
            PJRT_DEVICE_LOCAL_HARDWARE_ID_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_device_addressable_memories_slot_offset",
            PJRT_DEVICE_ADDRESSABLE_MEMORIES_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_device_default_memory_slot_offset",
            PJRT_DEVICE_DEFAULT_MEMORY_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_memory_id_slot_offset",
            PJRT_MEMORY_ID_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_memory_kind_slot_offset",
            PJRT_MEMORY_KIND_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_memory_debug_string_slot_offset",
            PJRT_MEMORY_DEBUG_STRING_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_memory_to_string_slot_offset",
            PJRT_MEMORY_TO_STRING_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_memory_addressable_by_devices_slot_offset",
            PJRT_MEMORY_ADDRESSABLE_DEVICES_SLOT_OFFSET,
        ),
    ];
    for (symbol, expected) in slots {
        assert_eq!(fixture_size(&fixture, symbol), expected, "{symbol}");
    }
    let skipped_slots = [
        ("pjrt_client_fixture_addressable_memories_slot_offset", 192),
        ("pjrt_client_fixture_compile_slot_offset", 200),
        (
            "pjrt_client_fixture_default_device_assignment_slot_offset",
            208,
        ),
        (
            "pjrt_client_fixture_buffer_from_host_buffer_slot_offset",
            216,
        ),
    ];
    for (symbol, expected) in skipped_slots {
        assert_eq!(fixture_size(&fixture, symbol), expected, "{symbol}");
    }
    assert!(fixture_size(&fixture, "pjrt_client_fixture_api_sizeof") >= PJRT_CLIENT_API_END);
    assert_eq!(
        fixture_size(&fixture, "pjrt_client_fixture_api_alignof"),
        align_of::<PJRT_Api>()
    );
    let records = [
        (
            "platform_name_args",
            PJRT_CLIENT_PLATFORM_NAME_ARGS_SIZE,
            size_of::<PJRT_Client_PlatformName_Args>(),
            align_of::<PJRT_Client_PlatformName_Args>(),
        ),
        (
            "process_index_args",
            PJRT_CLIENT_PROCESS_INDEX_ARGS_SIZE,
            size_of::<PJRT_Client_ProcessIndex_Args>(),
            align_of::<PJRT_Client_ProcessIndex_Args>(),
        ),
        (
            "platform_version_args",
            PJRT_CLIENT_PLATFORM_VERSION_ARGS_SIZE,
            size_of::<PJRT_Client_PlatformVersion_Args>(),
            align_of::<PJRT_Client_PlatformVersion_Args>(),
        ),
        (
            "devices_args",
            PJRT_CLIENT_DEVICES_ARGS_SIZE,
            size_of::<PJRT_Client_Devices_Args>(),
            align_of::<PJRT_Client_Devices_Args>(),
        ),
        (
            "addressable_devices_args",
            PJRT_CLIENT_ADDRESSABLE_DEVICES_ARGS_SIZE,
            size_of::<PJRT_Client_AddressableDevices_Args>(),
            align_of::<PJRT_Client_AddressableDevices_Args>(),
        ),
        (
            "lookup_device_args",
            PJRT_CLIENT_LOOKUP_DEVICE_ARGS_SIZE,
            size_of::<PJRT_Client_LookupDevice_Args>(),
            align_of::<PJRT_Client_LookupDevice_Args>(),
        ),
        (
            "lookup_addressable_device_args",
            PJRT_CLIENT_LOOKUP_ADDRESSABLE_DEVICE_ARGS_SIZE,
            size_of::<PJRT_Client_LookupAddressableDevice_Args>(),
            align_of::<PJRT_Client_LookupAddressableDevice_Args>(),
        ),
        (
            "description_id_args",
            PJRT_DEVICE_DESCRIPTION_ID_ARGS_SIZE,
            size_of::<PJRT_DeviceDescription_Id_Args>(),
            align_of::<PJRT_DeviceDescription_Id_Args>(),
        ),
        (
            "description_process_index_args",
            PJRT_DEVICE_DESCRIPTION_PROCESS_INDEX_ARGS_SIZE,
            size_of::<PJRT_DeviceDescription_ProcessIndex_Args>(),
            align_of::<PJRT_DeviceDescription_ProcessIndex_Args>(),
        ),
        (
            "description_kind_args",
            PJRT_DEVICE_DESCRIPTION_KIND_ARGS_SIZE,
            size_of::<PJRT_DeviceDescription_Kind_Args>(),
            align_of::<PJRT_DeviceDescription_Kind_Args>(),
        ),
        (
            "description_debug_string_args",
            PJRT_DEVICE_DESCRIPTION_DEBUG_STRING_ARGS_SIZE,
            size_of::<PJRT_DeviceDescription_DebugString_Args>(),
            align_of::<PJRT_DeviceDescription_DebugString_Args>(),
        ),
        (
            "description_to_string_args",
            PJRT_DEVICE_DESCRIPTION_TO_STRING_ARGS_SIZE,
            size_of::<PJRT_DeviceDescription_ToString_Args>(),
            align_of::<PJRT_DeviceDescription_ToString_Args>(),
        ),
        (
            "device_get_description_args",
            PJRT_DEVICE_GET_DESCRIPTION_ARGS_SIZE,
            size_of::<PJRT_Device_GetDescription_Args>(),
            align_of::<PJRT_Device_GetDescription_Args>(),
        ),
        (
            "device_is_addressable_args",
            PJRT_DEVICE_IS_ADDRESSABLE_ARGS_SIZE,
            size_of::<PJRT_Device_IsAddressable_Args>(),
            align_of::<PJRT_Device_IsAddressable_Args>(),
        ),
        (
            "device_local_hardware_id_args",
            PJRT_DEVICE_LOCAL_HARDWARE_ID_ARGS_SIZE,
            size_of::<PJRT_Device_LocalHardwareId_Args>(),
            align_of::<PJRT_Device_LocalHardwareId_Args>(),
        ),
    ];
    for (name, struct_size, rust_size, rust_align) in records {
        assert_eq!(
            fixture_size(&fixture, &format!("pjrt_client_fixture_{name}_size")),
            struct_size,
            "{name} macro size"
        );
        assert_eq!(
            fixture_size(&fixture, &format!("pjrt_client_fixture_{name}_sizeof")),
            rust_size,
            "{name} sizeof"
        );
        assert_eq!(
            fixture_size(&fixture, &format!("pjrt_client_fixture_{name}_alignof")),
            rust_align,
            "{name} alignof"
        );
    }
    macro_rules! field_probe {
        ($record:literal, $field:literal, $ty:ty, $member:ident) => {{
            let symbol = format!("pjrt_client_fixture_{}_{}_offset", $record, $field);
            assert_eq!(
                fixture_size(&fixture, &symbol),
                offset_of!($ty, $member),
                "{symbol}"
            );
        }};
    }
    field_probe!(
        "create_args",
        "struct_size",
        PJRT_Client_Create_Args,
        struct_size
    );
    field_probe!(
        "create_args",
        "extension_start",
        PJRT_Client_Create_Args,
        extension_start
    );
    field_probe!(
        "create_args",
        "create_options",
        PJRT_Client_Create_Args,
        create_options
    );
    field_probe!(
        "create_args",
        "num_options",
        PJRT_Client_Create_Args,
        num_options
    );
    field_probe!(
        "create_args",
        "kv_get_callback",
        PJRT_Client_Create_Args,
        kv_get_callback
    );
    field_probe!(
        "create_args",
        "kv_get_user_arg",
        PJRT_Client_Create_Args,
        kv_get_user_arg
    );
    field_probe!(
        "create_args",
        "kv_put_callback",
        PJRT_Client_Create_Args,
        kv_put_callback
    );
    field_probe!(
        "create_args",
        "kv_put_user_arg",
        PJRT_Client_Create_Args,
        kv_put_user_arg
    );
    field_probe!("create_args", "client", PJRT_Client_Create_Args, client);
    field_probe!(
        "create_args",
        "kv_try_get_callback",
        PJRT_Client_Create_Args,
        kv_try_get_callback
    );
    field_probe!(
        "create_args",
        "kv_try_get_user_arg",
        PJRT_Client_Create_Args,
        kv_try_get_user_arg
    );
    field_probe!(
        "destroy_args",
        "struct_size",
        PJRT_Client_Destroy_Args,
        struct_size
    );
    field_probe!(
        "destroy_args",
        "extension_start",
        PJRT_Client_Destroy_Args,
        extension_start
    );
    field_probe!("destroy_args", "client", PJRT_Client_Destroy_Args, client);
    field_probe!(
        "platform_name_args",
        "struct_size",
        PJRT_Client_PlatformName_Args,
        struct_size
    );
    field_probe!(
        "platform_name_args",
        "extension_start",
        PJRT_Client_PlatformName_Args,
        extension_start
    );
    field_probe!(
        "platform_name_args",
        "client",
        PJRT_Client_PlatformName_Args,
        client
    );
    field_probe!(
        "platform_name_args",
        "platform_name",
        PJRT_Client_PlatformName_Args,
        platform_name
    );
    field_probe!(
        "platform_name_args",
        "platform_name_size",
        PJRT_Client_PlatformName_Args,
        platform_name_size
    );
    field_probe!(
        "process_index_args",
        "struct_size",
        PJRT_Client_ProcessIndex_Args,
        struct_size
    );
    field_probe!(
        "process_index_args",
        "extension_start",
        PJRT_Client_ProcessIndex_Args,
        extension_start
    );
    field_probe!(
        "process_index_args",
        "client",
        PJRT_Client_ProcessIndex_Args,
        client
    );
    field_probe!(
        "process_index_args",
        "process_index",
        PJRT_Client_ProcessIndex_Args,
        process_index
    );
    field_probe!(
        "platform_version_args",
        "struct_size",
        PJRT_Client_PlatformVersion_Args,
        struct_size
    );
    field_probe!(
        "platform_version_args",
        "extension_start",
        PJRT_Client_PlatformVersion_Args,
        extension_start
    );
    field_probe!(
        "platform_version_args",
        "client",
        PJRT_Client_PlatformVersion_Args,
        client
    );
    field_probe!(
        "platform_version_args",
        "platform_version",
        PJRT_Client_PlatformVersion_Args,
        platform_version
    );
    field_probe!(
        "platform_version_args",
        "platform_version_size",
        PJRT_Client_PlatformVersion_Args,
        platform_version_size
    );
    field_probe!(
        "devices_args",
        "struct_size",
        PJRT_Client_Devices_Args,
        struct_size
    );
    field_probe!(
        "devices_args",
        "extension_start",
        PJRT_Client_Devices_Args,
        extension_start
    );
    field_probe!("devices_args", "client", PJRT_Client_Devices_Args, client);
    field_probe!("devices_args", "devices", PJRT_Client_Devices_Args, devices);
    field_probe!(
        "devices_args",
        "num_devices",
        PJRT_Client_Devices_Args,
        num_devices
    );
    field_probe!(
        "addressable_devices_args",
        "struct_size",
        PJRT_Client_AddressableDevices_Args,
        struct_size
    );
    field_probe!(
        "addressable_devices_args",
        "extension_start",
        PJRT_Client_AddressableDevices_Args,
        extension_start
    );
    field_probe!(
        "addressable_devices_args",
        "client",
        PJRT_Client_AddressableDevices_Args,
        client
    );
    field_probe!(
        "addressable_devices_args",
        "addressable_devices",
        PJRT_Client_AddressableDevices_Args,
        addressable_devices
    );
    field_probe!(
        "addressable_devices_args",
        "num_addressable_devices",
        PJRT_Client_AddressableDevices_Args,
        num_addressable_devices
    );
    field_probe!(
        "lookup_device_args",
        "struct_size",
        PJRT_Client_LookupDevice_Args,
        struct_size
    );
    field_probe!(
        "lookup_device_args",
        "extension_start",
        PJRT_Client_LookupDevice_Args,
        extension_start
    );
    field_probe!(
        "lookup_device_args",
        "client",
        PJRT_Client_LookupDevice_Args,
        client
    );
    field_probe!(
        "lookup_device_args",
        "id",
        PJRT_Client_LookupDevice_Args,
        id
    );
    field_probe!(
        "lookup_device_args",
        "device",
        PJRT_Client_LookupDevice_Args,
        device
    );
    field_probe!(
        "lookup_addressable_device_args",
        "struct_size",
        PJRT_Client_LookupAddressableDevice_Args,
        struct_size
    );
    field_probe!(
        "lookup_addressable_device_args",
        "extension_start",
        PJRT_Client_LookupAddressableDevice_Args,
        extension_start
    );
    field_probe!(
        "lookup_addressable_device_args",
        "client",
        PJRT_Client_LookupAddressableDevice_Args,
        client
    );
    field_probe!(
        "lookup_addressable_device_args",
        "local_hardware_id",
        PJRT_Client_LookupAddressableDevice_Args,
        local_hardware_id
    );
    field_probe!(
        "lookup_addressable_device_args",
        "addressable_device",
        PJRT_Client_LookupAddressableDevice_Args,
        addressable_device
    );
    field_probe!(
        "description_id_args",
        "struct_size",
        PJRT_DeviceDescription_Id_Args,
        struct_size
    );
    field_probe!(
        "description_id_args",
        "extension_start",
        PJRT_DeviceDescription_Id_Args,
        extension_start
    );
    field_probe!(
        "description_id_args",
        "device_description",
        PJRT_DeviceDescription_Id_Args,
        device_description
    );
    field_probe!(
        "description_id_args",
        "id",
        PJRT_DeviceDescription_Id_Args,
        id
    );
    field_probe!(
        "description_process_index_args",
        "struct_size",
        PJRT_DeviceDescription_ProcessIndex_Args,
        struct_size
    );
    field_probe!(
        "description_process_index_args",
        "extension_start",
        PJRT_DeviceDescription_ProcessIndex_Args,
        extension_start
    );
    field_probe!(
        "description_process_index_args",
        "device_description",
        PJRT_DeviceDescription_ProcessIndex_Args,
        device_description
    );
    field_probe!(
        "description_process_index_args",
        "process_index",
        PJRT_DeviceDescription_ProcessIndex_Args,
        process_index
    );
    field_probe!(
        "description_kind_args",
        "struct_size",
        PJRT_DeviceDescription_Kind_Args,
        struct_size
    );
    field_probe!(
        "description_kind_args",
        "extension_start",
        PJRT_DeviceDescription_Kind_Args,
        extension_start
    );
    field_probe!(
        "description_kind_args",
        "device_description",
        PJRT_DeviceDescription_Kind_Args,
        device_description
    );
    field_probe!(
        "description_kind_args",
        "device_kind",
        PJRT_DeviceDescription_Kind_Args,
        device_kind
    );
    field_probe!(
        "description_kind_args",
        "device_kind_size",
        PJRT_DeviceDescription_Kind_Args,
        device_kind_size
    );
    field_probe!(
        "description_debug_string_args",
        "struct_size",
        PJRT_DeviceDescription_DebugString_Args,
        struct_size
    );
    field_probe!(
        "description_debug_string_args",
        "extension_start",
        PJRT_DeviceDescription_DebugString_Args,
        extension_start
    );
    field_probe!(
        "description_debug_string_args",
        "device_description",
        PJRT_DeviceDescription_DebugString_Args,
        device_description
    );
    field_probe!(
        "description_debug_string_args",
        "debug_string",
        PJRT_DeviceDescription_DebugString_Args,
        debug_string
    );
    field_probe!(
        "description_debug_string_args",
        "debug_string_size",
        PJRT_DeviceDescription_DebugString_Args,
        debug_string_size
    );
    field_probe!(
        "description_to_string_args",
        "struct_size",
        PJRT_DeviceDescription_ToString_Args,
        struct_size
    );
    field_probe!(
        "description_to_string_args",
        "extension_start",
        PJRT_DeviceDescription_ToString_Args,
        extension_start
    );
    field_probe!(
        "description_to_string_args",
        "device_description",
        PJRT_DeviceDescription_ToString_Args,
        device_description
    );
    field_probe!(
        "description_to_string_args",
        "to_string",
        PJRT_DeviceDescription_ToString_Args,
        to_string
    );
    field_probe!(
        "description_to_string_args",
        "to_string_size",
        PJRT_DeviceDescription_ToString_Args,
        to_string_size
    );
    field_probe!(
        "device_get_description_args",
        "struct_size",
        PJRT_Device_GetDescription_Args,
        struct_size
    );
    field_probe!(
        "device_get_description_args",
        "extension_start",
        PJRT_Device_GetDescription_Args,
        extension_start
    );
    field_probe!(
        "device_get_description_args",
        "device",
        PJRT_Device_GetDescription_Args,
        device
    );
    field_probe!(
        "device_get_description_args",
        "device_description",
        PJRT_Device_GetDescription_Args,
        device_description
    );
    field_probe!(
        "device_is_addressable_args",
        "struct_size",
        PJRT_Device_IsAddressable_Args,
        struct_size
    );
    field_probe!(
        "device_is_addressable_args",
        "extension_start",
        PJRT_Device_IsAddressable_Args,
        extension_start
    );
    field_probe!(
        "device_is_addressable_args",
        "device",
        PJRT_Device_IsAddressable_Args,
        device
    );
    field_probe!(
        "device_is_addressable_args",
        "is_addressable",
        PJRT_Device_IsAddressable_Args,
        is_addressable
    );
    field_probe!(
        "device_local_hardware_id_args",
        "struct_size",
        PJRT_Device_LocalHardwareId_Args,
        struct_size
    );
    field_probe!(
        "device_local_hardware_id_args",
        "extension_start",
        PJRT_Device_LocalHardwareId_Args,
        extension_start
    );
    field_probe!(
        "device_local_hardware_id_args",
        "device",
        PJRT_Device_LocalHardwareId_Args,
        device
    );
    field_probe!(
        "device_local_hardware_id_args",
        "local_hardware_id",
        PJRT_Device_LocalHardwareId_Args,
        local_hardware_id
    );
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &options(), None) }.unwrap();
    drop(api);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_options_seen\0") },
        1
    );
    assert!(matches!(
        loader.close(),
        Err(PjrtLoaderError::ActiveLeases { .. })
    ));
    client.destroy();
    loader.close().unwrap();
    drop(loader);
}

#[test]
fn provider_callbacks_copy_empty_values_and_deleters_once() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(4);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let provider: Arc<dyn PjrtKeyValueStore> = Arc::new(Store);
    let client = unsafe { PjrtClient::create(&api, &options(), Some(provider)) }.unwrap();
    drop(api);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_callback_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_get_deleter_seen\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_try_get_deleter_seen\0") },
        1
    );
    client.destroy();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_get_deleter_seen\0") },
        2
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_try_get_deleter_seen\0") },
        2
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_value_deleter_calls\0") },
        4
    );
    loader.close().unwrap();
}

#[test]
fn provider_error_uses_native_callback_error_factory() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(14);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let provider: Arc<dyn PjrtKeyValueStore> = Arc::new(Store);
    let client = unsafe { PjrtClient::create(&api, &[], Some(provider)) }.unwrap();
    drop(api);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_callback_error_calls\0") },
        3
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_get_error_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_try_get_error_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_put_error_calls\0") },
        1
    );
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn callback_error_code_ok_is_observed_as_an_error_pointer() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(13);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let provider: Arc<dyn PjrtKeyValueStore> = Arc::new(Store);
    let client = unsafe { PjrtClient::create(&api, &[], Some(provider)) }.unwrap();
    drop(api);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_callback_error_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_get_error_calls\0") },
        1
    );
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn missing_callback_error_materialization_fails_closed() {
    if let Some(mode) = std::env::var_os("PJRT_CLIENT_CALLBACK_FAILURE_MODE") {
        let mode: i32 = mode.to_string_lossy().parse().unwrap();
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let provider: Arc<dyn PjrtKeyValueStore> = Arc::new(Store);
        let _ = unsafe { PjrtClient::create(&api, &[], Some(provider)) };
        unreachable!("callback materialization failure must abort the child");
    }
    for mode in [10, 11, 12] {
        let fixture = Fixture::new();
        let child = Command::new(std::env::current_exe().unwrap())
            .env("PJRT_CLIENT_CALLBACK_FAILURE_MODE", mode.to_string())
            .env("PJRT_CLIENT_FIXTURE", &fixture.output)
            .arg("--exact")
            .arg("missing_callback_error_materialization_fails_closed")
            .output()
            .unwrap();
        assert!(
            !child.status.success(),
            "mode {mode} unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            stderr.contains(&format!("PJRT_FIXTURE_CALLBACK_MODE={mode}")),
            "mode {mode}: {stderr}"
        );
    }
}

#[test]
fn nonnull_destroy_code_ok_is_released_without_fatal_exit() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(15);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    drop(api);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_zero_options_pointer_ok\0") },
        1
    );
    client.destroy();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_error_destroy_calls\0") },
        1
    );
    loader.close().unwrap();
}

#[test]
fn create_error_ignores_nonnull_output_and_destroys_only_error() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(8);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let error = unsafe { PjrtClient::create(&api, &[], None) }.unwrap_err();
    assert!(error.to_string().contains("create failed with output"));
    drop(api);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        0
    );
    loader.close().unwrap();
}

#[test]
fn destroy_error_is_fatal_in_a_child_process() {
    if std::env::var_os("PJRT_CLIENT_DESTROY_FATAL_CHILD").is_some() {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(6);
        }
        let loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        drop(api);
        client.destroy();
        unreachable!("fatal destroy must abort the child");
    }
    let fixture = Fixture::new();
    let child = Command::new(std::env::current_exe().unwrap())
        .env("PJRT_CLIENT_DESTROY_FATAL_CHILD", "1")
        .env("PJRT_CLIENT_FIXTURE", &fixture.output)
        .arg("--exact")
        .arg("destroy_error_is_fatal_in_a_child_process")
        .output()
        .unwrap();
    assert!(!child.status.success());
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(
        stderr.contains("PJRT_FIXTURE_DESTROY_CALLS=1 MESSAGE=destroy failed"),
        "{stderr}"
    );
}

#[test]
fn success_with_null_output_is_rejected() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(9);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let error = unsafe { PjrtClient::create(&api, &[], None) }.unwrap_err();
    assert!(error.to_string().contains("null client"));
    drop(api);
    loader.close().unwrap();
}

#[test]
fn short_table_and_null_slots_fail_closed() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let error = unsafe {
        // The fixture's full table is shortened only after load; this test
        // validates the actual bound metadata on a fresh loader below.
        jaxlib::pjrt_client::client_api(&api)
    };
    assert!(error.is_ok());
    drop(api);
    loader.close().unwrap();

    unsafe {
        fixture.reset();
        let set: unsafe extern "C" fn(usize) =
            fixture.function(b"pjrt_client_fixture_set_table_size\0");
        set(PJRT_CLIENT_API_END - 1);
    }
    let mut short = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = short.api().unwrap();
    assert!(matches!(
        unsafe { jaxlib::pjrt_client::client_api(&api) },
        Err(PjrtClientApiError::SlotNotCovered { .. })
    ));
    drop(api);
    short.close().unwrap();

    unsafe {
        fixture.reset();
        let set: unsafe extern "C" fn(i32) =
            fixture.function(b"pjrt_client_fixture_set_null_create\0");
        set(1);
    }
    let mut null_slot = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = null_slot.api().unwrap();
    assert!(matches!(
        unsafe { jaxlib::pjrt_client::client_api(&api) },
        Err(PjrtClientApiError::NullFunctionPointer { .. })
    ));
    drop(api);
    null_slot.close().unwrap();

    unsafe {
        fixture.reset();
        let set: unsafe extern "C" fn(i32) =
            fixture.function(b"pjrt_client_fixture_set_null_destroy\0");
        set(1);
    }
    let mut null_destroy = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = null_destroy.api().unwrap();
    assert!(matches!(
        unsafe { jaxlib::pjrt_client::client_api(&api) },
        Err(PjrtClientApiError::NullFunctionPointer { .. })
    ));
    drop(api);
    null_destroy.close().unwrap();
}

#[test]
fn forgotten_client_keeps_loader_state_alive_until_process_exit() {
    if std::env::var_os("PJRT_CLIENT_FORGET_CHILD").is_some() {
        let fixture_path = std::env::var_os("PJRT_CLIENT_FIXTURE").unwrap();
        let mut loader = unsafe { PjrtApiLoader::load(fixture_path) }.unwrap();
        type Probe = unsafe extern "C" fn() -> i32;
        let probe: Probe = unsafe { loader.symbol(b"pjrt_client_fixture_lease_probe\0").unwrap() };
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        drop(api);
        assert!(matches!(
            loader.close(),
            Err(PjrtLoaderError::ActiveLeases { .. })
        ));
        std::mem::forget(client);
        drop(loader);
        // The function pointer was resolved from this original module before
        // loader drop. Calling it now proves the forgotten client's strong
        // lease kept the DSO mapped; no second inspector handle is opened.
        assert_eq!(unsafe { probe() }, 1);
        return;
    }
    let fixture = Fixture::new();
    let child = Command::new(std::env::current_exe().unwrap())
        .env("PJRT_CLIENT_FORGET_CHILD", "1")
        .env("PJRT_CLIENT_FIXTURE", &fixture.output)
        .arg("--exact")
        .arg("forgotten_client_keeps_loader_state_alive_until_process_exit")
        .status()
        .unwrap();
    assert!(child.success());
}

#[test]
fn devices_copy_metadata_preserve_identity_and_retain_client_owner() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    assert_eq!(client.raw_platform_name().unwrap(), b"cuda");
    assert_eq!(client.platform().unwrap(), "gpu");
    assert_eq!(client.platform_version().unwrap(), b"fixture-1.2");
    assert_eq!(client.process_index().unwrap(), 3);
    let all = client.devices().unwrap();
    let addressable = client.addressable_devices().unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(addressable.len(), 2);
    assert!(all[0].ptr_eq(&addressable[0]));
    assert_eq!(all[0].id().unwrap(), 7);
    assert_eq!(all[0].process_index().unwrap(), 3);
    assert_eq!(all[0].device_kind().unwrap(), b"fixture-kind");
    assert_eq!(all[0].debug_string().unwrap(), b"fixture-debug");
    assert_eq!(all[0].to_string().unwrap(), b"FixtureDevice(id=7)");
    assert!(all[0].is_addressable().unwrap());
    assert_eq!(all[0].local_hardware_id().unwrap(), Some(17));
    assert!(!all[1].is_addressable().unwrap());
    assert_eq!(all[1].local_hardware_id().unwrap(), None);
    assert!(all[0].ptr_eq(&client.lookup_device(7).unwrap()));
    assert!(all[2].ptr_eq(&client.lookup_addressable_device(19).unwrap()));
    drop(api);
    drop(client);
    assert!(matches!(
        loader.close(),
        Err(PjrtLoaderError::ActiveLeases { .. })
    ));
    assert_eq!(all[2].id().unwrap(), 9);
    drop(addressable);
    drop(all);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();
}

#[test]
fn device_outputs_and_native_errors_are_validated_without_adoption() {
    let fixture = Fixture::new();
    for mode in [20, 21, 22, 23, 27, 28] {
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let error = match mode {
            20 | 21 => client.raw_platform_name().unwrap_err(),
            _ => client.devices().unwrap_err(),
        };
        assert!(
            matches!(error, PjrtClientError::InvalidOutput { .. }),
            "mode {mode}: {error}"
        );
        client.destroy();
        assert_eq!(
            fixture_size(&fixture, "pjrt_client_fixture_client_destroy_calls"),
            1
        );
        loader.close().unwrap();
    }

    unsafe {
        fixture.reset();
        fixture.set_mode(24);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    for error in [
        client.lookup_device(7).unwrap_err(),
        client.lookup_addressable_device(17).unwrap_err(),
    ] {
        assert!(matches!(error, PjrtClientError::InvalidOutput { .. }));
    }
    client.destroy();
    loader.close().unwrap();

    unsafe {
        fixture.reset();
        fixture.set_mode(25);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let device = client.devices().unwrap().remove(0);
    assert!(matches!(
        device.id(),
        Err(PjrtClientError::InvalidOutput { .. })
    ));
    client.destroy();
    drop(device);
    loader.close().unwrap();

    unsafe {
        fixture.reset();
        fixture.set_mode(0);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let device = client.devices().unwrap().remove(0);
    unsafe { fixture.set_mode(26) };
    for result in [
        client.raw_platform_name().map(|_| ()),
        client.platform_version().map(|_| ()),
        client.process_index().map(|_| ()),
        client.devices().map(|_| ()),
        client.addressable_devices().map(|_| ()),
        client.lookup_device(7).map(|_| ()),
        client.lookup_addressable_device(17).map(|_| ()),
        device.id().map(|_| ()),
        device.is_addressable().map(|_| ()),
    ] {
        assert!(matches!(result, Err(PjrtClientError::Native(_))));
    }
    client.destroy();
    drop(device);
    loader.close().unwrap();

    unsafe {
        fixture.reset();
        fixture.set_mode(29);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    assert!(client.raw_platform_name().unwrap().is_empty());
    assert!(client.platform_version().unwrap().is_empty());
    assert!(client.devices().unwrap().is_empty());
    assert!(client.addressable_devices().unwrap().is_empty());
    client.destroy();
    loader.close().unwrap();

    unsafe {
        fixture.reset();
        fixture.set_mode(0);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let device = client.devices().unwrap().remove(0);
    macro_rules! native_error {
        ($expression:expr, $message:literal) => {{
            let error = $expression.unwrap_err();
            assert!(matches!(error, PjrtClientError::Native(_)));
            assert!(error.to_string().contains($message), "{error}");
        }};
    }
    unsafe { fixture.set_mode(26) };
    native_error!(device.id(), "description failed");
    unsafe { fixture.set_mode(31) };
    native_error!(device.id(), "id failed");
    unsafe { fixture.set_mode(32) };
    native_error!(device.process_index(), "description process failed");
    unsafe { fixture.set_mode(33) };
    native_error!(device.device_kind(), "kind failed");
    unsafe { fixture.set_mode(34) };
    native_error!(device.debug_string(), "debug failed");
    unsafe { fixture.set_mode(35) };
    native_error!(device.to_string(), "to string failed");
    unsafe { fixture.set_mode(36) };
    native_error!(device.is_addressable(), "addressability failed");
    unsafe { fixture.set_mode(37) };
    native_error!(device.local_hardware_id(), "local id failed");
    client.destroy();
    drop(device);
    loader.close().unwrap();
}

fn compile_program() -> (Vec<u8>, Vec<u8>, PJRT_Program) {
    let mut code = b"fixture-program".to_vec();
    let format = b"mlir".to_vec();
    let program = PJRT_Program {
        struct_size: PJRT_PROGRAM_STRUCT_SIZE,
        extension_start: std::ptr::null_mut(),
        code: code.as_mut_ptr().cast(),
        code_size: code.len(),
        format: format.as_ptr().cast(),
        format_size: format.len(),
    };
    (code, format, program)
}

fn execute_options() -> PJRT_ExecuteOptions {
    PJRT_ExecuteOptions {
        struct_size: PJRT_EXECUTE_OPTIONS_SIZE,
        extension_start: std::ptr::null_mut(),
        send_callbacks: std::ptr::null_mut(),
        recv_callbacks: std::ptr::null_mut(),
        num_send_ops: 0,
        num_recv_ops: 0,
        launch_id: 0,
        non_donatable_input_indices: std::ptr::null(),
        num_non_donatable_input_indices: 0,
        context: std::ptr::null_mut(),
        call_location: std::ptr::null(),
        num_tasks: 0,
        task_ids: std::ptr::null_mut(),
        incarnation_ids: std::ptr::null_mut(),
        multi_slice_config: std::ptr::null_mut(),
        use_major_to_minor_data_layout_for_callbacks: 0,
        hlo_output_callbacks: std::ptr::null_mut(),
        num_hlo_output_callbacks: 0,
        custom_options: std::ptr::null(),
        num_custom_options: 0,
    }
}

#[test]
fn compile_probe_and_owned_loaded_executable_match_pinned_abi() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(PJRT_PROGRAM_STRUCT_SIZE, 48);
    assert_eq!(PJRT_CLIENT_COMPILE_ARGS_SIZE, 56);
    assert_eq!(PJRT_LOADED_EXECUTABLE_DESTROY_ARGS_SIZE, 24);
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_compile_slot_offset\0") },
        PJRT_CLIENT_COMPILE_SLOT_OFFSET
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_loaded_destroy_slot_offset\0") },
        PJRT_LOADED_EXECUTABLE_DESTROY_SLOT_OFFSET
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_program_size\0") },
        PJRT_PROGRAM_STRUCT_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_compile_args_size\0") },
        PJRT_CLIENT_COMPILE_ARGS_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_loaded_destroy_args_size\0") },
        PJRT_LOADED_EXECUTABLE_DESTROY_ARGS_SIZE
    );
}

#[test]
fn compile_forwards_program_and_options_and_retains_client_lease() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (code, _format, program) = compile_program();
    let options = b"serialized-options";
    let loaded =
        unsafe { client.compile_raw(&program, options.as_ptr().cast(), options.len()) }.unwrap();
    assert!(!loaded.as_ptr().is_null());
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_compile_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.pointer::<PJRT_Program>(b"pjrt_client_fixture_last_compile_program\0") },
        &program as *const PJRT_Program
    );
    assert_eq!(
        unsafe {
            fixture.pointer::<std::ffi::c_char>(b"pjrt_client_fixture_last_compile_options\0")
        },
        options.as_ptr().cast()
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_last_compile_options_size\0") },
        options.len()
    );
    drop(code);
    drop(loaded);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_loaded_destroy_calls\0") },
        1
    );
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn compile_errors_and_null_outputs_do_not_adopt_or_destroy_failed_outputs() {
    let fixture = Fixture::new();
    for mode in [40, 41] {
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let result = unsafe { client.compile_raw(&program, std::ptr::null(), 0) };
        if mode == 40 {
            assert!(matches!(result, Err(PjrtExecutableError::Client(_))));
        } else {
            assert!(matches!(
                result,
                Err(PjrtExecutableError::InvalidOutput {
                    operation: "client_compile",
                    ..
                })
            ));
        }
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_loaded_destroy_calls\0") },
            0
        );
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn compile_prevalidates_compile_and_loaded_destroy_slots() {
    let fixture = Fixture::new();
    for missing_compile in [false, true] {
        unsafe {
            fixture.reset();
            if missing_compile {
                fixture.set_null_compile(true);
            } else {
                fixture.set_null_loaded_destroy(true);
            }
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let error = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap_err();
        let expected = if missing_compile {
            PjrtClientSlot::Compile
        } else {
            PjrtClientSlot::LoadedExecutableDestroy
        };
        assert!(matches!(
            error,
            PjrtExecutableError::Client(PjrtClientError::Api(
                PjrtClientApiError::NullFunctionPointer { slot }
            )) if slot == expected
        ));
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_compile_calls\0") },
            0
        );
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn compile_rejects_malformed_raw_inputs_before_foreign_call() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, mut program) = compile_program();
    program.struct_size = PJRT_PROGRAM_STRUCT_SIZE - 1;
    let error = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap_err();
    assert!(matches!(error, PjrtExecutableError::InvalidInput { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_compile_calls\0") },
        0
    );
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn loaded_executable_metadata_uses_pinned_abi_and_retains_client_lease() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_ARGS_SIZE, 32);
    assert_eq!(PJRT_EXECUTABLE_DESTROY_ARGS_SIZE, 24);
    assert_eq!(PJRT_EXECUTABLE_NUM_REPLICAS_ARGS_SIZE, 32);
    assert_eq!(PJRT_EXECUTABLE_NUM_PARTITIONS_ARGS_SIZE, 32);
    assert_eq!(PJRT_EXECUTABLE_NUM_OUTPUTS_ARGS_SIZE, 32);
    for (symbol, expected) in [
        (
            "pjrt_client_fixture_loaded_get_executable_slot_offset",
            PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_executable_destroy_slot_offset",
            PJRT_EXECUTABLE_DESTROY_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_executable_num_replicas_slot_offset",
            PJRT_EXECUTABLE_NUM_REPLICAS_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_executable_num_partitions_slot_offset",
            PJRT_EXECUTABLE_NUM_PARTITIONS_SLOT_OFFSET,
        ),
        (
            "pjrt_client_fixture_executable_num_outputs_slot_offset",
            PJRT_EXECUTABLE_NUM_OUTPUTS_SLOT_OFFSET,
        ),
    ] {
        assert_eq!(fixture_size(&fixture, symbol), expected, "{symbol}");
    }
    for (symbol, expected) in [
        (
            "pjrt_client_fixture_loaded_get_executable_args_size",
            PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_ARGS_SIZE,
        ),
        (
            "pjrt_client_fixture_executable_destroy_args_size",
            PJRT_EXECUTABLE_DESTROY_ARGS_SIZE,
        ),
        (
            "pjrt_client_fixture_executable_num_replicas_args_size",
            PJRT_EXECUTABLE_NUM_REPLICAS_ARGS_SIZE,
        ),
        (
            "pjrt_client_fixture_executable_num_partitions_args_size",
            PJRT_EXECUTABLE_NUM_PARTITIONS_ARGS_SIZE,
        ),
        (
            "pjrt_client_fixture_executable_num_outputs_args_size",
            PJRT_EXECUTABLE_NUM_OUTPUTS_ARGS_SIZE,
        ),
    ] {
        assert_eq!(fixture_size(&fixture, symbol), expected, "{symbol}");
    }

    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let executable = loaded.get_executable().unwrap();
    assert_eq!(executable.num_replicas().unwrap(), 2);
    assert_eq!(executable.num_partitions().unwrap(), 3);
    assert_eq!(executable.num_outputs().unwrap(), 4);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_loaded_get_executable_calls\0") },
        1
    );
    drop(loaded);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
        0
    );
    client.destroy();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        0
    );
    drop(executable);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();
}

#[test]
fn loaded_executable_metadata_prevalidates_slots_and_ignores_native_error_outputs() {
    for missing_get in [true, false] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_null_loaded_get_executable(missing_get);
            if !missing_get {
                fixture.set_null_executable_destroy(true);
            }
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let error = loaded.get_executable().unwrap_err();
        let expected = if missing_get {
            PjrtClientSlot::LoadedExecutableGetExecutable
        } else {
            PjrtClientSlot::ExecutableDestroy
        };
        assert!(matches!(
            error,
            PjrtExecutableError::Client(PjrtClientError::Api(
                PjrtClientApiError::NullFunctionPointer { slot }
            )) if slot == expected
        ));
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_loaded_get_executable_calls\0") },
            0
        );
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }

    for mode in [46, 47] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let error = loaded.get_executable().unwrap_err();
        if mode == 46 {
            assert!(matches!(error, PjrtExecutableError::Client(_)));
        } else {
            assert!(matches!(
                error,
                PjrtExecutableError::InvalidOutput {
                    operation: "loaded_executable_get_executable",
                    ..
                }
            ));
        }
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
            0
        );
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }

    for (mode, operation) in [
        (51, "executable_num_replicas"),
        (52, "executable_num_partitions"),
        (53, "executable_num_outputs"),
    ] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let executable = loaded.get_executable().unwrap();
        let error = match operation {
            "executable_num_replicas" => executable.num_replicas().unwrap_err(),
            "executable_num_partitions" => executable.num_partitions().unwrap_err(),
            _ => executable.num_outputs().unwrap_err(),
        };
        assert!(matches!(error, PjrtExecutableError::Client(_)));
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_executable_metadata_calls\0") },
            1
        );
        drop(executable);
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }

    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_null_executable_metadata(true);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let executable = loaded.get_executable().unwrap();
    let error = executable.num_outputs().unwrap_err();
    assert!(matches!(
        error,
        PjrtExecutableError::Client(PjrtClientError::Api(
            PjrtClientApiError::NullFunctionPointer {
                slot: PjrtClientSlot::ExecutableNumOutputs
            }
        ))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_metadata_calls\0") },
        0
    );
    drop(executable);
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn executable_output_metadata_copies_types_shapes_and_validates_slots() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_ARGS_SIZE, 40);
    assert_eq!(PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_ARGS_SIZE, 48);
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_output_element_types_slot_offset"
        ),
        PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_SLOT_OFFSET
    );
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_output_dimensions_slot_offset"
        ),
        PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_SLOT_OFFSET
    );
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_output_element_types_args_size"
        ),
        PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_ARGS_SIZE
    );
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_output_dimensions_args_size"
        ),
        PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_ARGS_SIZE
    );

    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let executable = loaded.get_executable().unwrap();
    assert_eq!(
        executable.output_element_types().unwrap(),
        vec![PjrtBufferType::S32, PjrtBufferType::F32]
    );
    assert_eq!(
        executable.output_dimensions().unwrap(),
        vec![vec![2, 3], vec![4]]
    );
    drop(executable);
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn executable_output_metadata_rejects_foreign_pointer_count_and_enum_errors() {
    for mode in [56, 57, 58, 59, 60, 61] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let executable = loaded.get_executable().unwrap();
        let error = if mode <= 58 {
            executable.output_element_types().unwrap_err()
        } else {
            executable.output_dimensions().unwrap_err()
        };
        match mode {
            56 | 59 => assert!(matches!(error, PjrtExecutableError::Client(_))),
            57 => assert!(matches!(
                error,
                PjrtExecutableError::InvalidOutput {
                    operation: "executable_output_element_types",
                    ..
                }
            )),
            58 => assert!(matches!(
                error,
                PjrtExecutableError::Buffer(PjrtBufferError::InvalidElementType { .. })
            )),
            60 => assert!(matches!(
                error,
                PjrtExecutableError::InvalidOutput {
                    operation: "executable_output_dimensions",
                    ..
                }
            )),
            61 => assert!(matches!(error, PjrtExecutableError::Buffer(_))),
            _ => unreachable!(),
        }
        drop(executable);
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn executable_output_metadata_accepts_zero_outputs_and_rejects_bad_ranges() {
    for mode in [63, 64, 65] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let executable = loaded.get_executable().unwrap();
        let result = executable.output_element_types();
        if mode == 63 {
            assert!(result.unwrap().is_empty());
        } else if mode == 69 {
            assert!(matches!(
                result.unwrap_err(),
                PjrtExecutableError::Buffer(_)
            ));
        } else {
            assert!(matches!(
                result.unwrap_err(),
                PjrtExecutableError::InvalidOutput {
                    operation: "executable_output_element_types",
                    ..
                }
            ));
        }
        drop(executable);
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }

    for mode in [62, 66, 67, 68, 69] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let executable = loaded.get_executable().unwrap();
        let result = executable.output_dimensions();
        if mode == 62 {
            assert_eq!(result.unwrap(), vec![vec![-1]]);
        } else if mode == 66 {
            assert!(result.unwrap().is_empty());
        } else if mode == 69 {
            assert!(matches!(
                result.unwrap_err(),
                PjrtExecutableError::Buffer(_)
            ));
        } else {
            assert!(matches!(
                result.unwrap_err(),
                PjrtExecutableError::InvalidOutput {
                    operation: "executable_output_dimensions",
                    ..
                }
            ));
        }
        drop(executable);
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn executable_serialization_copies_embedded_nul_bytes_and_releases_deleter() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(PJRT_EXECUTABLE_SERIALIZE_ARGS_SIZE, 56);
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_serialize_slot_offset"
        ),
        PJRT_EXECUTABLE_SERIALIZE_SLOT_OFFSET
    );
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_serialize_args_size"
        ),
        PJRT_EXECUTABLE_SERIALIZE_ARGS_SIZE
    );
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let executable = loaded.get_executable().unwrap();
    let serialized = executable.serialize().unwrap();
    assert_eq!(serialized, b"s\0er");
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_serialized_deleter_calls\0") },
        1
    );
    drop(executable);
    drop(loaded);
    client.destroy();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();

    for mode in [70, 71, 72, 73, 76] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let executable = loaded.get_executable().unwrap();
        let result = executable.serialize();
        assert!(
            (mode == 76 && result.as_ref().is_ok_and(|bytes| bytes.is_empty()))
                || matches!(result, Err(PjrtExecutableError::Client(_)) if mode == 70)
                || matches!(
                    result,
                    Err(PjrtExecutableError::InvalidOutput {
                        operation: "executable_serialize",
                        ..
                    }) if (71..=73).contains(&mode)
                )
        );
        let deleter_calls =
            unsafe { fixture.count(b"pjrt_client_fixture_serialized_deleter_calls\0") };
        assert_eq!(deleter_calls, if mode == 71 || mode == 76 { 1 } else { 0 });
        drop(executable);
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn executable_deserialize_prebinds_destroy_and_preserves_inputs_and_errors() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_ARGS_SIZE, 72);
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_deserialize_and_load_slot_offset"
        ),
        PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_SLOT_OFFSET
    );
    assert_eq!(
        fixture_size(
            &fixture,
            "pjrt_client_fixture_executable_deserialize_and_load_args_size"
        ),
        PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_ARGS_SIZE
    );
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let loaded = client.deserialize_and_load(b"s\0er", Some(b"opt")).unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_deserialize_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_deserialize_input_seen\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_deserialize_options_seen\0") },
        1
    );
    let empty_options = client.deserialize_and_load(b"s\0er", Some(&[])).unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_deserialize_empty_options_nonnull\0") },
        1
    );
    drop(empty_options);
    drop(loaded);
    client.destroy();
    loader.close().unwrap();

    for mode in [74, 75] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let result = client.deserialize_and_load(b"s\0er", None);
        match (mode, result) {
            (74, Err(PjrtExecutableError::Client(_))) => {}
            (
                75,
                Err(PjrtExecutableError::InvalidOutput {
                    operation: "executable_deserialize_and_load",
                    ..
                }),
            ) => {}
            _ => panic!("unexpected deserialize result"),
        }
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_loaded_destroy_calls\0") },
            0
        );
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn loaded_executable_addressable_devices_copies_pjrt_owned_handles() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_loaded_addressable_devices_slot_offset\0") },
        PJRT_LOADED_EXECUTABLE_ADDRESSABLE_DEVICES_SLOT_OFFSET
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_loaded_addressable_devices_args_size\0") },
        PJRT_LOADED_EXECUTABLE_ADDRESSABLE_DEVICES_ARGS_SIZE
    );
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let devices = loaded.addressable_devices().unwrap();
    let expected = client.addressable_devices().unwrap();
    assert_eq!(devices.len(), expected.len());
    assert!(
        devices
            .iter()
            .zip(expected.iter())
            .all(|(actual, expected)| actual.ptr_eq(expected))
    );
    unsafe { fixture.set_mode(79) };
    assert!(loaded.addressable_devices().unwrap().is_empty());
    drop(devices);
    drop(expected);
    drop(loaded);
    client.destroy();
    loader.close().unwrap();

    for mode in [26, 76, 77, 78, 80] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let error = loaded.addressable_devices().unwrap_err();
        match mode {
            26 => assert!(matches!(error, PjrtExecutableError::Client(_))),
            76 | 77 | 78 | 80 => assert!(matches!(error, PjrtExecutableError::Client(_))),
            _ => unreachable!(),
        }
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }

    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_null_loaded_addressable_devices(true);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let error = loaded.addressable_devices().unwrap_err();
    assert!(matches!(
        error,
        PjrtExecutableError::Client(PjrtClientError::Api(
            PjrtClientApiError::NullFunctionPointer {
                slot: PjrtClientSlot::LoadedExecutableAddressableDevices
            }
        ))
    ));
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_with_outputs_queries_arity_and_allocates_owned_results() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null(); 2];
    let mut options = execute_options();
    let result = unsafe {
        loaded.execute_with_outputs_raw(
            &mut options,
            argument_rows.as_ptr(),
            2,
            1,
            true,
            std::ptr::null_mut(),
        )
    }
    .unwrap();
    assert_eq!(result.outputs.len(), 2);
    assert!(result.outputs.iter().all(|row| row.len() == 4));
    assert_eq!(result.device_complete_events.as_ref().unwrap().len(), 2);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_metadata_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        1
    );
    drop(result);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        8
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_event_destroy_calls\0") },
        2
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_with_outputs_caches_num_outputs_lazily_across_calls() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
        0
    );
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
    let mut options = execute_options();
    let first = unsafe {
        loaded.execute_with_outputs_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            true,
            std::ptr::null_mut(),
        )
    }
    .unwrap();
    assert_eq!(first.outputs.len(), 1);
    assert_eq!(first.outputs[0].len(), 4);
    assert_eq!(first.device_complete_events.as_ref().unwrap().len(), 1);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_metadata_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        1
    );

    let second = unsafe {
        loaded.execute_with_outputs_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            true,
            std::ptr::null_mut(),
        )
    }
    .unwrap();
    assert_eq!(second.outputs.len(), 1);
    assert_eq!(second.outputs[0].len(), 4);
    assert_eq!(second.device_complete_events.as_ref().unwrap().len(), 1);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_metadata_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        2
    );

    drop(first);
    drop(second);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        8
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_event_destroy_calls\0") },
        2
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_with_outputs_supports_zero_outputs_and_eventless_execution() {
    for (mode, request_events, expected_outputs, expected_events) in
        [(54, true, 0, Some(1)), (55, false, 2, None)]
    {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
        let mut options = execute_options();
        let result = unsafe {
            loaded.execute_with_outputs_raw(
                &mut options,
                argument_rows.as_ptr(),
                1,
                0,
                request_events,
                std::ptr::null_mut(),
            )
        }
        .unwrap();
        assert_eq!(result.outputs[0].len(), expected_outputs);
        assert_eq!(
            result.device_complete_events.as_ref().map(Vec::len),
            expected_events
        );
        drop(result);
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
            1
        );
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn execute_with_outputs_cleans_metadata_on_errors_before_execute() {
    for mode in [53, 44] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
            if mode == 44 {
                fixture.set_null_buffer_destroy(true);
            }
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
        let mut options = execute_options();
        let error = unsafe {
            loaded.execute_with_outputs_raw(
                &mut options,
                argument_rows.as_ptr(),
                1,
                0,
                true,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err();
        if mode == 53 {
            assert!(matches!(error, PjrtExecutableError::Client(_)));
            assert_eq!(
                unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
                0
            );
        } else {
            assert!(matches!(error, PjrtExecutableError::Buffer(_)));
            assert_eq!(
                unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
                0
            );
        }
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
            1
        );
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }

    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let mut options = execute_options();
    let error = unsafe {
        loaded.execute_with_outputs_raw(
            &mut options,
            std::ptr::null(),
            usize::MAX,
            0,
            false,
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(error, PjrtExecutableError::InvalidInput { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_executable_destroy_calls\0") },
        1
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_abi_and_owned_outputs_cover_multidevice_lifetime() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_execute_slot_offset\0") },
        PJRT_LOADED_EXECUTABLE_EXECUTE_SLOT_OFFSET
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_execute_options_size\0") },
        PJRT_EXECUTE_OPTIONS_SIZE
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_execute_args_size\0") },
        PJRT_LOADED_EXECUTABLE_EXECUTE_ARGS_SIZE
    );
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null(); 2];
    let mut output_rows = vec![vec![std::ptr::null_mut(); 2], vec![std::ptr::null_mut(); 2]];
    let mut events = vec![std::ptr::null_mut(); 2];
    let mut options = execute_options();
    let execute_device = client.devices().unwrap()[0].as_ptr();
    let result = unsafe {
        loaded.execute_raw(
            &mut options,
            argument_rows.as_ptr(),
            2,
            1,
            2,
            &mut output_rows,
            Some(&mut events),
            execute_device,
        )
    }
    .unwrap();
    assert_eq!(result.outputs.len(), 2);
    assert!(result.outputs.iter().all(|row| row.len() == 2));
    assert_eq!(result.device_complete_events.as_ref().unwrap().len(), 2);
    assert!(
        result
            .device_complete_events
            .as_ref()
            .unwrap()
            .iter()
            .all(|event| event.is_ready().unwrap())
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_last_execute_num_devices\0") },
        2
    );
    assert_eq!(
        unsafe { fixture.size(b"pjrt_client_fixture_last_execute_num_args\0") },
        1
    );
    assert_eq!(
        unsafe {
            fixture.pointer::<PJRT_ExecuteOptions>(b"pjrt_client_fixture_last_execute_options\0")
        },
        &options as *const PJRT_ExecuteOptions
    );
    assert_eq!(
        unsafe {
            fixture.pointer::<*const *mut PJRT_Buffer>(
                b"pjrt_client_fixture_last_execute_argument_lists\0",
            )
        },
        argument_rows.as_ptr()
    );
    assert_eq!(
        unsafe { fixture.pointer::<PJRT_Device>(b"pjrt_client_fixture_last_execute_device\0") },
        execute_device
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        0
    );
    drop(result);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        4
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_event_destroy_calls\0") },
        2
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_native_error_ignores_partial_output_fields() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(43);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
    let mut output_rows = vec![vec![std::ptr::null_mut(); 2]];
    let mut events = vec![std::ptr::null_mut()];
    let mut options = execute_options();
    let error = unsafe {
        loaded.execute_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            2,
            &mut output_rows,
            Some(&mut events),
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(error, PjrtExecutableError::Client(_)));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_event_destroy_calls\0") },
        0
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_success_partial_outputs_are_cleaned_up() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_mode(44);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
    let mut output_rows = vec![vec![std::ptr::null_mut(); 2]];
    let mut events = vec![std::ptr::null_mut()];
    let mut options = execute_options();
    let error = unsafe {
        loaded.execute_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            2,
            &mut output_rows,
            Some(&mut events),
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(error, PjrtExecutableError::InvalidOutput { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_event_destroy_calls\0") },
        1
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_prevalidates_execute_slot_before_foreign_call() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_null_execute(true);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let mut output_rows = vec![vec![std::ptr::null_mut(); 2]];
    let mut options = execute_options();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
    let error = unsafe {
        loaded.execute_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            2,
            &mut output_rows,
            None,
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(
        error,
        PjrtExecutableError::Client(PjrtClientError::Api(
            PjrtClientApiError::NullFunctionPointer {
                slot: PjrtClientSlot::LoadedExecutableExecute
            }
        ))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        0
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_requires_explicit_output_arity_metadata() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
    let mut output_rows = vec![vec![std::ptr::null_mut(); 1]];
    let mut options = execute_options();
    let error = unsafe {
        loaded.execute_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            2,
            &mut output_rows,
            None,
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(error, PjrtExecutableError::InvalidInput { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
        0
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn execute_prevalidates_output_destructors_before_foreign_call() {
    for null_buffer_destroy in [true, false] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_null_buffer_destroy(null_buffer_destroy);
            fixture.set_null_event_destroy(!null_buffer_destroy);
        }
        let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
        let api = loader.api().unwrap();
        let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
        let (_code, _format, program) = compile_program();
        let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
        let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
        let mut output_rows = vec![vec![std::ptr::null_mut(); 2]];
        let mut events = vec![std::ptr::null_mut()];
        let mut options = execute_options();
        let error = unsafe {
            loaded.execute_raw(
                &mut options,
                argument_rows.as_ptr(),
                1,
                0,
                2,
                &mut output_rows,
                Some(&mut events),
                std::ptr::null_mut(),
            )
        }
        .unwrap_err();
        assert!(matches!(
            error,
            PjrtExecutableError::Buffer(_) | PjrtExecutableError::Event(_)
        ));
        assert_eq!(
            unsafe { fixture.count(b"pjrt_client_fixture_execute_calls\0") },
            0
        );
        drop(loaded);
        client.destroy();
        loader.close().unwrap();
    }
}

#[test]
fn execute_without_completion_events_does_not_require_event_destructor() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_null_event_destroy(true);
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let (_code, _format, program) = compile_program();
    let loaded = unsafe { client.compile_raw(&program, std::ptr::null(), 0) }.unwrap();
    let argument_rows: Vec<*const *mut PJRT_Buffer> = vec![std::ptr::null()];
    let mut output_rows = vec![vec![std::ptr::null_mut(); 2]];
    let mut options = execute_options();
    let result = unsafe {
        loaded.execute_raw(
            &mut options,
            argument_rows.as_ptr(),
            1,
            0,
            2,
            &mut output_rows,
            None,
            std::ptr::null_mut(),
        )
    }
    .unwrap();
    assert!(result.device_complete_events.is_none());
    drop(result);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_event_destroy_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_client_fixture_buffer_destroy_calls\0") },
        2
    );
    drop(loaded);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn memory_handles_preserve_identity_and_metadata() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let device = client.addressable_devices().unwrap().remove(0);
    let memories = device.addressable_memories().unwrap();
    assert_eq!(memories.len(), 2);
    assert_eq!(memories[0].id().unwrap(), 0);
    assert_eq!(memories[1].id().unwrap(), 1);
    assert_eq!(memories[0].kind().unwrap(), b"device");
    assert_eq!(memories[1].kind().unwrap(), b"host");
    assert_eq!(memories[0].debug_string().unwrap(), b"memory-debug-0");
    assert_eq!(memories[1].to_string().unwrap(), b"Memory(1)");
    assert!(memories[0].device().ptr_eq(&device));

    // Repeated calls reuse the cached weak handles.
    let again = device.addressable_memories().unwrap();
    assert!(again[0].ptr_eq(&memories[0]));
    assert!(again[1].ptr_eq(&memories[1]));
    assert!(device.default_memory().unwrap().ptr_eq(&memories[0]));

    let addressable = memories[1].addressable_devices().unwrap();
    assert_eq!(addressable.len(), 1);
    assert!(addressable[0].ptr_eq(&device));

    client.destroy();
    drop(addressable);
    drop(device);
    drop(memories);
    drop(again);
    loader.close().unwrap();
}

#[test]
fn memory_failures_map_to_typed_errors() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let device = client.addressable_devices().unwrap().remove(0);

    unsafe { fixture.set_mode(38) };
    assert!(matches!(
        device.addressable_memories(),
        Err(PjrtClientError::Native(_))
    ));
    unsafe { fixture.set_mode(39) };
    let error = device.addressable_memories().unwrap_err();
    assert!(
        matches!(error, PjrtClientError::InvalidOutput { detail, .. } if detail.contains("null memory array"))
    );
    unsafe { fixture.set_mode(40) };
    let error = device.addressable_memories().unwrap_err();
    assert!(
        matches!(error, PjrtClientError::InvalidOutput { detail, .. } if detail.contains("null memory output"))
    );
    unsafe { fixture.set_mode(41) };
    assert!(matches!(
        device.default_memory(),
        Err(PjrtClientError::Native(_))
    ));
    unsafe { fixture.set_mode(42) };
    let error = device.default_memory().unwrap_err();
    assert!(
        matches!(error, PjrtClientError::InvalidOutput { detail, .. } if detail.contains("null memory output"))
    );

    unsafe { fixture.set_mode(0) };
    let memory = device.addressable_memories().unwrap().remove(0);
    unsafe { fixture.set_mode(43) };
    for result in [
        memory.id().map(|_| ()),
        memory.kind().map(|_| ()),
        memory.debug_string().map(|_| ()),
        memory.to_string().map(|_| ()),
    ] {
        assert!(matches!(result, Err(PjrtClientError::Native(_))));
    }
    unsafe { fixture.set_mode(44) };
    assert!(memory.kind().unwrap().is_empty());
    unsafe { fixture.set_mode(45) };
    assert!(matches!(
        memory.addressable_devices(),
        Err(PjrtClientError::Native(_))
    ));
    unsafe { fixture.set_mode(46) };
    let error = memory.addressable_devices().unwrap_err();
    assert!(
        matches!(error, PjrtClientError::InvalidOutput { detail, .. } if detail.contains("null array"))
    );

    client.destroy();
    drop(memory);
    drop(device);
    loader.close().unwrap();
}

#[test]
fn memory_slots_require_reported_api_coverage() {
    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_table_size(PJRT_CLIENT_API_END + size_of::<usize>());
    }
    let mut loader = unsafe { PjrtApiLoader::load(&fixture.output) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { PjrtClient::create(&api, &[], None) }.unwrap();
    let device = client.addressable_devices().unwrap().remove(0);
    // The device memory slot is covered, but the memory-id slot is not.
    let memories = device.addressable_memories().unwrap();
    assert!(matches!(
        memories[0].id(),
        Err(PjrtClientError::Api(PjrtClientApiError::SlotNotCovered {
            slot: PjrtClientSlot::MemoryId,
            ..
        }))
    ));
    client.destroy();
    drop(memories);
    drop(device);
    loader.close().unwrap();
}
