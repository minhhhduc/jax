mod common;

use jaxlib::pjrt_buffer::*;
use jaxlib::pjrt_client::{PjrtClientError, create_pjrt_client};
use jaxlib::pjrt_event::{PjrtEventApiError, PjrtEventError, PjrtEventSlot};
use jaxlib::pjrt_loader::{PjrtApiLoader, PjrtLoaderError};

struct Fixture(common::CFixture);

impl Fixture {
    fn new() -> Self {
        Self(common::CFixture::compile_and_open(
            "pjrt-buffer",
            "pjrt_buffer",
            &["-O0"],
        ))
    }

    unsafe fn function<T: Copy>(&self, name: &[u8]) -> T {
        unsafe { self.0.symbol(name) }
    }

    unsafe fn reset(&self) {
        type Reset = unsafe extern "C" fn();
        let reset: Reset = unsafe { self.function(b"pjrt_buffer_fixture_reset\0") };
        unsafe { reset() };
    }

    unsafe fn set_mode(&self, mode: i32) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_mode\0") };
        unsafe { set(mode) };
    }

    unsafe fn set_table_size(&self, size: usize) {
        type Set = unsafe extern "C" fn(usize);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_table_size\0") };
        unsafe { set(size) };
    }

    unsafe fn set_null_destroy(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_null_destroy\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_buffer_from_host(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_null_buffer_from_host\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_copy_to_device(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_null_copy_to_device\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_null_event_slots(&self, mask: i32) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_null_event_slots\0") };
        unsafe { set(mask) };
    }

    unsafe fn set_is_on_cpu(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_is_on_cpu\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn set_element_type(&self, element_type: PjrtBufferType) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_element_type\0") };
        unsafe { set(element_type as i32) };
    }

    unsafe fn set_layout_kind(&self, kind: i32) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_layout_kind\0") };
        unsafe { set(kind) };
    }

    unsafe fn set_shape_and_size(&self, num_dims: usize, size: usize) {
        type Set = unsafe extern "C" fn(usize, usize);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_shape_and_size\0") };
        unsafe { set(num_dims, size) };
    }

    unsafe fn set_bytes(&self, bytes: &[u8]) {
        type Set = unsafe extern "C" fn(*const u8, usize);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_bytes\0") };
        unsafe { set(bytes.as_ptr(), bytes.len()) };
    }

    unsafe fn set_null_zerocopy_slots(&self, mask: i32) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_buffer_fixture_set_null_zerocopy_slots\0") };
        unsafe { set(mask) };
    }

    unsafe fn buffer(&self) -> *mut PJRT_Buffer {
        type Get = unsafe extern "C" fn() -> *mut PJRT_Buffer;
        let get: Get = unsafe { self.function(b"pjrt_buffer_fixture_buffer\0") };
        unsafe { get() }
    }

    unsafe fn device(&self) -> *mut jaxlib::pjrt_client::PJRT_Device {
        type Get = unsafe extern "C" fn() -> *mut jaxlib::pjrt_client::PJRT_Device;
        let get: Get = unsafe { self.function(b"pjrt_buffer_fixture_device\0") };
        unsafe { get() }
    }

    unsafe fn count(&self, name: &[u8]) -> i32 {
        type Count = unsafe extern "C" fn() -> i32;
        let count: Count = unsafe { self.function(name) };
        unsafe { count() }
    }

    unsafe fn size_symbol(&self, name: &[u8]) -> usize {
        type Size = unsafe extern "C" fn() -> usize;
        let size: Size = unsafe { self.function(name) };
        unsafe { size() }
    }

    unsafe fn pointer_symbol<T>(&self, name: &[u8]) -> *mut T {
        type Pointer<T> = unsafe extern "C" fn() -> *mut T;
        let pointer: Pointer<T> = unsafe { self.function(name) };
        unsafe { pointer() }
    }
}

fn client_and_loader(fixture: &Fixture) -> (PjrtApiLoader, jaxlib::pjrt_client::PjrtClient) {
    let loader = unsafe { PjrtApiLoader::load(fixture.0.path()) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { create_pjrt_client(&api, &[], None) }.unwrap();
    (loader, client)
}

#[test]
fn buffer_probe_constants_match_pinned_header() {
    let fixture = Fixture::new();
    assert_eq!(PJRT_BUFFER_DESTROY_ARGS_SIZE, 24);
    assert_eq!(PJRT_BUFFER_ELEMENT_TYPE_ARGS_SIZE, 28);
    assert_eq!(PJRT_BUFFER_DIMENSIONS_ARGS_SIZE, 40);
    assert_eq!(PJRT_BUFFER_ON_DEVICE_SIZE_ARGS_SIZE, 32);
    assert_eq!(PJRT_BUFFER_DELETE_ARGS_SIZE, 24);
    assert_eq!(PJRT_BUFFER_IS_DELETED_ARGS_SIZE, 25);
    assert_eq!(PJRT_BUFFER_READY_EVENT_ARGS_SIZE, 32);
    assert_eq!(PJRT_BUFFER_IS_ON_CPU_ARGS_SIZE, 25);
    assert_eq!(PJRT_BUFFER_DEVICE_ARGS_SIZE, 32);
    assert_eq!(PJRT_BUFFER_COPY_TO_DEVICE_ARGS_SIZE, 40);
    assert_eq!(PJRT_BUFFER_COPY_TO_MEMORY_ARGS_SIZE, 40);
    assert_eq!(PJRT_BUFFER_TO_HOST_BUFFER_ARGS_SIZE, 56);
    assert_eq!(PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_ARGS_SIZE, 120);
    assert_eq!(PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE, 56);
    assert_eq!(PJRT_BUFFER_MEMORY_LAYOUT_STRIDES_STRUCT_SIZE, 32);
    assert_eq!(PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE, 76);
    assert_eq!(core::mem::size_of::<PJRT_Buffer_MemoryLayout>(), 80);
    assert_eq!(PJRT_BUFFER_GET_MEMORY_LAYOUT_ARGS_SIZE, 104);
    assert_eq!(PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE, 24);
    assert_eq!(PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE, 24);
    assert_eq!(PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_ARGS_SIZE, 32);
    unsafe {
        type Size = unsafe extern "C" fn() -> usize;
        for (name, value) in [
            (
                b"pjrt_buffer_fixture_buffer_destroy_slot_offset\0".as_slice(),
                PJRT_BUFFER_DESTROY_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_element_type_slot_offset\0".as_slice(),
                PJRT_BUFFER_ELEMENT_TYPE_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_dimensions_slot_offset\0".as_slice(),
                PJRT_BUFFER_DIMENSIONS_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_size_slot_offset\0".as_slice(),
                PJRT_BUFFER_ON_DEVICE_SIZE_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_delete_slot_offset\0".as_slice(),
                PJRT_BUFFER_DELETE_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_is_deleted_slot_offset\0".as_slice(),
                PJRT_BUFFER_IS_DELETED_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_ready_event_slot_offset\0".as_slice(),
                PJRT_BUFFER_READY_EVENT_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_is_on_cpu_slot_offset\0".as_slice(),
                PJRT_BUFFER_IS_ON_CPU_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_device_slot_offset\0".as_slice(),
                PJRT_BUFFER_DEVICE_SLOT_OFFSET,
            ),
            (
                b"pjrt_buffer_fixture_buffer_copy_to_device_slot_offset\0".as_slice(),
                PJRT_BUFFER_COPY_TO_DEVICE_SLOT_OFFSET,
            ),
        ] {
            let probe: Size = fixture.function(name);
            assert_eq!(probe(), value);
        }
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_from_host_buffer_slot_offset\0"),
            PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_from_host_buffer_args_size\0"),
            PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_to_host_buffer_slot_offset\0"),
            PJRT_BUFFER_TO_HOST_BUFFER_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_to_host_buffer_args_size\0"),
            PJRT_BUFFER_TO_HOST_BUFFER_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_copy_to_device_slot_offset\0"),
            PJRT_BUFFER_COPY_TO_DEVICE_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_copy_to_device_args_size\0"),
            PJRT_BUFFER_COPY_TO_DEVICE_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_copy_to_memory_slot_offset\0"),
            PJRT_BUFFER_COPY_TO_MEMORY_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_buffer_copy_to_memory_args_size\0"),
            PJRT_BUFFER_COPY_TO_MEMORY_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_memory_layout_tiled_struct_size\0"),
            PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_memory_layout_strides_struct_size\0"),
            PJRT_BUFFER_MEMORY_LAYOUT_STRIDES_STRUCT_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_memory_layout_struct_size\0"),
            PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_memory_layout_sizeof\0"),
            core::mem::size_of::<PJRT_Buffer_MemoryLayout>()
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_get_memory_layout_args_size\0"),
            PJRT_BUFFER_GET_MEMORY_LAYOUT_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_increase_external_ref_args_size\0"),
            PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_decrease_external_ref_args_size\0"),
            PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_opaque_data_ptr_args_size\0"),
            PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_ARGS_SIZE
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_get_memory_layout_slot_offset\0"),
            PJRT_BUFFER_GET_MEMORY_LAYOUT_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_increase_external_ref_slot_offset\0"),
            PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_decrease_external_ref_slot_offset\0"),
            PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET
        );
        assert_eq!(
            fixture.size_symbol(b"pjrt_buffer_fixture_opaque_data_ptr_slot_offset\0"),
            PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_SLOT_OFFSET
        );
    }
}

#[test]
fn buffer_copy_to_memory_adopts_destination_and_validates_ownership() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let memory = unsafe { fixture.pointer_symbol::<PJRT_Memory>(b"pjrt_buffer_fixture_memory\0") };
    let destination = unsafe { source.copy_to_memory_raw(memory) }.unwrap();
    assert_eq!(destination.dimensions().unwrap(), vec![2, 3, 4]);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_copy_to_memory_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.pointer_symbol::<PJRT_Buffer>(b"pjrt_buffer_fixture_last_copy_source\0") },
        source.as_ptr()
    );
    assert_eq!(
        unsafe { fixture.pointer_symbol::<PJRT_Memory>(b"pjrt_buffer_fixture_last_copy_memory\0") },
        memory
    );
    drop(source);
    client.destroy();
    drop(destination);
    loader.close().unwrap();

    for mode in [19, 20] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let (mut loader, client) = client_and_loader(&fixture);
        let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
        let memory =
            unsafe { fixture.pointer_symbol::<PJRT_Memory>(b"pjrt_buffer_fixture_memory\0") };
        let error = unsafe { source.copy_to_memory_raw(memory) }.unwrap_err();
        if mode == 19 {
            assert!(matches!(error, PjrtBufferError::Client(_)));
        } else {
            assert!(matches!(
                error,
                PjrtBufferError::InvalidOutput {
                    operation: "buffer_copy_to_memory",
                    ..
                }
            ));
        }
        drop(source);
        client.destroy();
        loader.close().unwrap();
    }

    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let error = unsafe { source.copy_to_memory_raw(std::ptr::null_mut()) }.unwrap_err();
    assert!(matches!(error, PjrtBufferError::InvalidInput { .. }));
    source.delete().unwrap();
    let memory = unsafe { fixture.pointer_symbol::<PJRT_Memory>(b"pjrt_buffer_fixture_memory\0") };
    let error = unsafe { source.copy_to_memory_raw(memory) }.unwrap_err();
    assert!(matches!(error, PjrtBufferError::Deleted { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_copy_to_memory_calls\0") },
        0
    );
    drop(source);
    client.destroy();
    loader.close().unwrap();

    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_table_size(PJRT_BUFFER_COPY_TO_MEMORY_SLOT_OFFSET);
    }
    let (mut loader, client) = client_and_loader(&fixture);
    let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let memory = unsafe { fixture.pointer_symbol::<PJRT_Memory>(b"pjrt_buffer_fixture_memory\0") };
    let error = unsafe { source.copy_to_memory_raw(memory) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::CopyToMemory,
            ..
        })
    ));
    drop(source);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn buffer_copy_to_device_adopts_destination_and_retains_client_lease() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let destination_device = unsafe { fixture.device() };
    let destination = unsafe { source.copy_to_device_raw(destination_device) }.unwrap();
    assert_eq!(destination.dimensions().unwrap(), vec![2, 3, 4]);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_copy_to_device_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.pointer_symbol::<PJRT_Buffer>(b"pjrt_buffer_fixture_last_copy_source\0") },
        source.as_ptr()
    );
    assert_eq!(
        unsafe {
            fixture.pointer_symbol::<jaxlib::pjrt_client::PJRT_Device>(
                b"pjrt_buffer_fixture_last_copy_device\0",
            )
        },
        destination_device
    );
    drop(source);
    client.destroy();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_client_destroy_calls\0") },
        0
    );
    drop(destination);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();
}

#[test]
fn buffer_copy_to_device_ignores_errors_and_rejects_malformed_or_missing_slots() {
    for mode in [17, 18] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_mode(mode);
        }
        let (mut loader, client) = client_and_loader(&fixture);
        let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
        let error = unsafe { source.copy_to_device_raw(fixture.device()) }.unwrap_err();
        if mode == 17 {
            assert!(matches!(error, PjrtBufferError::Client(_)));
        } else {
            assert!(matches!(
                error,
                PjrtBufferError::InvalidOutput {
                    operation: "buffer_copy_to_device",
                    ..
                }
            ));
        }
        assert_eq!(
            unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
            0
        );
        drop(source);
        client.destroy();
        loader.close().unwrap();
    }

    let fixture = Fixture::new();
    unsafe {
        fixture.reset();
        fixture.set_null_copy_to_device(true);
    }
    let (mut loader, client) = client_and_loader(&fixture);
    let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let error = unsafe { source.copy_to_device_raw(fixture.device()) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::Api(PjrtBufferApiError::NullFunctionPointer {
            slot: PjrtBufferSlot::CopyToDevice
        })
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_copy_to_device_calls\0") },
        0
    );
    drop(source);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn buffer_copy_to_device_validates_input_and_deleted_source_before_foreign_call() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let source = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let error = unsafe { source.copy_to_device_raw(std::ptr::null_mut()) }.unwrap_err();
    assert!(matches!(error, PjrtBufferError::InvalidInput { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_copy_to_device_calls\0") },
        0
    );
    source.delete().unwrap();
    let error = unsafe { source.copy_to_device_raw(fixture.device()) }.unwrap_err();
    assert!(matches!(error, PjrtBufferError::Deleted { .. }));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_copy_to_device_calls\0") },
        0
    );
    drop(source);
    client.destroy();
    loader.close().unwrap();
}

#[test]
fn buffer_to_host_buffer_supports_query_copy_and_pending_completion() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let host_data: Vec<u8> = (0..96).map(|value| value as u8).collect();
    let dims = [96_i64];
    let input = unsafe {
        client.buffer_from_host_buffer_raw(
            host_data.as_ptr().cast(),
            PjrtBufferType::U8,
            dims.as_ptr(),
            dims.len(),
            std::ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
    .unwrap();
    let PjrtBufferFromHostBufferResult {
        buffer,
        done_with_host_buffer,
    } = input;
    drop(done_with_host_buffer);
    let query = unsafe { buffer.to_host_buffer_raw(std::ptr::null_mut(), std::ptr::null_mut(), 0) }
        .unwrap();
    assert_eq!(query.required_size, 96);
    assert!(query.event.is_none());

    let mut output = [0_u8; 96];
    let copy = unsafe {
        buffer.to_host_buffer_raw(
            std::ptr::null_mut(),
            output.as_mut_ptr().cast(),
            output.len(),
        )
    }
    .unwrap();
    assert_eq!(copy.required_size, 96);
    assert_eq!(output, host_data.as_slice());
    let event = copy.event.unwrap();
    assert!(!event.is_ready().unwrap());
    event.await_ready().unwrap();
    drop(event);
    drop(buffer);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_to_host_buffer_calls\0") },
        2
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_destroy_calls\0") },
        2
    );
    drop(client);
    loader.close().unwrap();
}

#[test]
fn buffer_to_host_buffer_reports_size_and_native_errors_without_event_ownership() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();

    let mut too_small = [0_u8; 1];
    let error = unsafe {
        buffer.to_host_buffer_raw(
            std::ptr::null_mut(),
            too_small.as_mut_ptr().cast(),
            too_small.len(),
        )
    }
    .unwrap_err();
    assert!(matches!(error, PjrtBufferError::Client(_)));

    unsafe { fixture.set_mode(15) };
    let mut output = [0_u8; 96];
    let error = unsafe {
        buffer.to_host_buffer_raw(
            std::ptr::null_mut(),
            output.as_mut_ptr().cast(),
            output.len(),
        )
    }
    .unwrap_err();
    assert!(matches!(error, PjrtBufferError::Client(_)));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_destroy_calls\0") },
        0
    );
}

#[test]
fn buffer_to_host_buffer_is_deleted_and_slot_guards_precede_foreign_calls() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    buffer.delete().unwrap();
    let mut output = [0_u8; 96];
    assert!(matches!(
        unsafe {
            buffer.to_host_buffer_raw(
                std::ptr::null_mut(),
                output.as_mut_ptr().cast(),
                output.len(),
            )
        },
        Err(PjrtBufferError::Deleted {
            operation: "buffer_to_host_buffer"
        })
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_to_host_buffer_calls\0") },
        0
    );

    drop(buffer);
    unsafe { fixture.reset() };
    unsafe { fixture.set_null_event_slots(1) };
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    let error = unsafe {
        buffer.to_host_buffer_raw(
            std::ptr::null_mut(),
            output.as_mut_ptr().cast(),
            output.len(),
        )
    }
    .unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::Event(PjrtEventError::Api(
            PjrtEventApiError::NullFunctionPointer {
                slot: PjrtEventSlot::Destroy
            }
        ))
    ));
}

#[test]
fn buffer_from_host_buffer_binds_raw_shape_layout_and_owned_outputs() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let data = [1_u8, 2, 3, 4, 5, 6];
    let dims = [2_i64, 3];
    let strides = [3_i64, 1];
    let result = unsafe {
        client.buffer_from_host_buffer_raw(
            data.as_ptr().cast(),
            PjrtBufferType::U8,
            dims.as_ptr(),
            dims.len(),
            strides.as_ptr(),
            strides.len(),
            PjrtHostBufferSemantics::ImmutableUntilTransferCompletes,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
    .unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_from_host_buffer_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.pointer_symbol::<u8>(b"pjrt_buffer_fixture_last_host_data\0") },
        data.as_ptr().cast_mut()
    );
    assert_eq!(
        unsafe { fixture.pointer_symbol::<i64>(b"pjrt_buffer_fixture_last_host_dims\0") },
        dims.as_ptr().cast_mut()
    );
    assert_eq!(
        unsafe { fixture.size_symbol(b"pjrt_buffer_fixture_last_host_num_dims\0") },
        dims.len()
    );
    assert_eq!(
        unsafe { fixture.pointer_symbol::<i64>(b"pjrt_buffer_fixture_last_host_strides\0") },
        strides.as_ptr().cast_mut()
    );
    assert_eq!(
        unsafe { fixture.size_symbol(b"pjrt_buffer_fixture_last_host_num_strides\0") },
        strides.len()
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_last_host_semantics\0") },
        1
    );
    assert_eq!(result.buffer.dimensions().unwrap(), [2, 3, 4]);
    assert!(!result.done_with_host_buffer.is_ready().unwrap());
    result.done_with_host_buffer.await_ready().unwrap();
    drop(result);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        1
    );
    drop(client);
    loader.close().unwrap();
}

#[test]
fn buffer_from_host_buffer_rejects_bad_raw_shapes_before_native_call() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let data = [0_u8; 1];
    let dims = [1_i64];
    let error = unsafe {
        client.buffer_from_host_buffer_raw(
            data.as_ptr().cast(),
            PjrtBufferType::U8,
            dims.as_ptr(),
            dims.len(),
            std::ptr::null(),
            1,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            ..
        }
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_buffer_from_host_buffer_calls\0") },
        0
    );
}

#[test]
fn buffer_from_host_buffer_prevalidates_outputs_and_ignores_failed_outputs() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_mode(12) };
    let (_loader, client) = client_and_loader(&fixture);
    let data = [0_u8; 1];
    let dims = [1_i64];
    let error = unsafe {
        client.buffer_from_host_buffer_raw(
            data.as_ptr().cast(),
            PjrtBufferType::U8,
            dims.as_ptr(),
            dims.len(),
            std::ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert!(matches!(error, Err(PjrtBufferError::Client(_))));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_destroy_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        0
    );

    unsafe { fixture.reset() };
    unsafe { fixture.set_null_buffer_from_host(true) };
    let error = unsafe {
        client.buffer_from_host_buffer_raw(
            data.as_ptr().cast(),
            PjrtBufferType::U8,
            dims.as_ptr(),
            dims.len(),
            std::ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::Client(PjrtClientError::Api(
            jaxlib::pjrt_client::PjrtClientApiError::NullFunctionPointer {
                slot: jaxlib::pjrt_client::PjrtClientSlot::BufferFromHostBuffer,
            }
        ))
    ));
}

#[test]
fn buffer_from_host_buffer_rejects_null_event_output_without_leaking_buffer() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_mode(14) };
    let (_loader, client) = client_and_loader(&fixture);
    let data = [0_u8; 1];
    let dims = [1_i64];
    let error = unsafe {
        client.buffer_from_host_buffer_raw(
            data.as_ptr().cast(),
            PjrtBufferType::U8,
            dims.as_ptr(),
            dims.len(),
            std::ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
    .unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::InvalidOutput {
            operation: "client_buffer_from_host_buffer",
            ..
        }
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        1
    );
}

#[test]
fn buffer_metadata_delete_and_leases_copy_borrowed_outputs() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    assert_eq!(buffer.element_type().unwrap(), PjrtBufferType::F32);
    assert_eq!(buffer.dimensions().unwrap(), [2, 3, 4]);
    assert_eq!(buffer.on_device_size_in_bytes().unwrap(), 96);
    assert!(!buffer.is_deleted().unwrap());
    buffer.delete().unwrap();
    assert!(buffer.is_deleted().unwrap());
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_delete_calls\0") },
        1
    );
    assert!(matches!(
        buffer.element_type(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_element_type"
        })
    ));
    assert!(matches!(
        buffer.dimensions(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_dimensions"
        })
    ));
    assert!(matches!(
        buffer.on_device_size_in_bytes(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_on_device_size_in_bytes"
        })
    ));
    assert!(matches!(
        buffer.is_on_cpu(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_is_on_cpu"
        })
    ));
    assert!(matches!(
        buffer.device(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_device"
        })
    ));
    buffer.delete().unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_delete_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_forbidden_after_delete_calls\0") },
        0
    );
    assert!(matches!(
        loader.close(),
        Err(PjrtLoaderError::ActiveLeases { .. })
    ));
    drop(buffer);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        1
    );
    drop(client);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();
}

#[test]
fn buffer_errors_validate_raw_enum_bool_and_metadata_pointers() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();

    unsafe { fixture.set_mode(2) };
    assert!(matches!(
        buffer.element_type(),
        Err(PjrtBufferError::InvalidElementType { raw: 999 })
    ));
    unsafe { fixture.set_mode(3) };
    assert!(matches!(
        buffer.dimensions(),
        Err(PjrtBufferError::InvalidOutput {
            operation: "buffer_dimensions",
            ..
        })
    ));
    unsafe { fixture.set_mode(6) };
    assert!(matches!(
        buffer.is_deleted(),
        Err(PjrtBufferError::InvalidOutput {
            operation: "buffer_is_deleted",
            ..
        })
    ));
}

#[test]
fn buffer_native_errors_are_converted_through_the_same_api() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();

    unsafe { fixture.set_mode(1) };
    assert!(matches!(
        buffer.element_type(),
        Err(PjrtBufferError::Client(_))
    ));
    unsafe { fixture.set_mode(4) };
    assert!(matches!(
        buffer.on_device_size_in_bytes(),
        Err(PjrtBufferError::Client(_))
    ));
    unsafe { fixture.set_mode(5) };
    assert!(matches!(buffer.delete(), Err(PjrtBufferError::Client(_))));
    unsafe { fixture.set_mode(0) };
    assert!(!buffer.is_deleted().unwrap());
    assert_eq!(buffer.element_type().unwrap(), PjrtBufferType::F32);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_error_destroy_calls\0") },
        3
    );
}

#[test]
fn buffer_ready_event_returns_owned_event_before_and_after_delete() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    let event = buffer.ready_event().unwrap();
    assert!(!event.is_ready().unwrap());
    event.await_ready().unwrap();
    drop(event);
    buffer.delete().unwrap();
    let event = buffer.ready_event().unwrap();
    assert!(event.is_ready().unwrap());
    drop(event);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_destroy_calls\0") },
        2
    );
}

#[test]
fn buffer_device_reuses_client_owned_device_and_checks_cpu_status() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    let first = buffer.device().unwrap();
    let second = buffer.device().unwrap();
    assert!(first.ptr_eq(&second));
    assert!(buffer.is_on_cpu().unwrap());
    drop(client);
    assert_eq!(first.id().unwrap(), 0);
}

#[test]
fn buffer_device_and_cpu_errors_validate_outputs_and_cleanup() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    unsafe { fixture.set_mode(7) };
    assert!(matches!(
        buffer.is_on_cpu(),
        Err(PjrtBufferError::Client(_))
    ));
    unsafe { fixture.set_mode(8) };
    assert!(matches!(
        buffer.is_on_cpu(),
        Err(PjrtBufferError::InvalidOutput {
            operation: "buffer_is_on_cpu",
            ..
        })
    ));
    unsafe { fixture.set_mode(9) };
    assert!(matches!(
        buffer.device(),
        Err(PjrtBufferError::Client(PjrtClientError::InvalidOutput {
            operation: "buffer_device",
            ..
        }))
    ));
    unsafe { fixture.set_mode(11) };
    assert!(matches!(buffer.device(), Err(PjrtBufferError::Client(_))));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_error_destroy_calls\0") },
        2
    );
}

#[test]
fn buffer_ready_event_slot_is_checked_without_raising_client_minimum() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let existing_buffer_prefix = PJRT_BUFFER_IS_DELETED_SLOT_OFFSET + 8;
    unsafe { fixture.set_table_size(existing_buffer_prefix) };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    match buffer.ready_event() {
        Err(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::ReadyEvent,
            reported,
            required,
        })) => {
            assert_eq!(reported, existing_buffer_prefix);
            assert_eq!(required, PJRT_BUFFER_READY_EVENT_SLOT_OFFSET + 8);
        }
        other => panic!("unexpected ready-event binding result: {other:?}"),
    }
}

#[test]
fn ready_event_prevalidates_event_slots_before_native_allocation() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_null_event_slots(1) };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    assert!(matches!(
        buffer.ready_event(),
        Err(PjrtBufferError::Event(
            jaxlib::pjrt_event::PjrtEventError::Api(
                jaxlib::pjrt_event::PjrtEventApiError::NullFunctionPointer {
                    slot: jaxlib::pjrt_event::PjrtEventSlot::Destroy,
                }
            )
        ))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_calls\0") },
        0
    );
}

#[test]
fn device_and_cpu_slots_are_checked_before_foreign_calls() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_null_event_slots(16 | 32) };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let buffer = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap();
    assert!(matches!(
        buffer.is_on_cpu(),
        Err(PjrtBufferError::Api(
            PjrtBufferApiError::NullFunctionPointer {
                slot: PjrtBufferSlot::IsOnCpu,
            }
        ))
    ));
    assert!(matches!(
        buffer.device(),
        Err(PjrtBufferError::Api(
            PjrtBufferApiError::NullFunctionPointer {
                slot: PjrtBufferSlot::Device,
            }
        ))
    ));
}

#[test]
fn buffer_slots_are_checked_individually_without_changing_client_prefix() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_table_size(PJRT_BUFFER_DESTROY_SLOT_OFFSET) };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let error = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap_err();
    match error {
        PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::Destroy,
            reported,
            required,
        }) => {
            assert_eq!(reported, PJRT_BUFFER_DESTROY_SLOT_OFFSET);
            assert_eq!(required, PJRT_BUFFER_DESTROY_SLOT_OFFSET + 8);
        }
        other => panic!("unexpected buffer binding error: {other:?}"),
    }
}

#[test]
fn null_buffer_is_rejected_before_foreign_access() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let error = unsafe { PjrtBuffer::from_raw(&client, std::ptr::null_mut()) }.unwrap_err();
    assert!(matches!(error, PjrtBufferError::NullBuffer));
}

#[test]
fn covered_null_buffer_slot_is_rejected_before_adoption() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_null_destroy(true) };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_buffer = unsafe { fixture.buffer() };
    let error = unsafe { PjrtBuffer::from_raw(&client, raw_buffer) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtBufferError::Api(PjrtBufferApiError::NullFunctionPointer {
            slot: PjrtBufferSlot::Destroy,
        })
    ));
}

#[test]
fn external_reference_acquires_releases_and_retains_buffer_and_client_leases() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();

    let ext_ref = buffer.acquire_external_reference().unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_increase_external_ref_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_decrease_external_ref_calls\0") },
        0
    );
    let ptr = ext_ref.opaque_device_memory_data_pointer().unwrap();
    assert_eq!(
        ptr,
        unsafe { fixture.pointer_symbol::<core::ffi::c_void>(b"pjrt_buffer_fixture_bytes_ptr\0") }
    );
    assert_eq!(ext_ref.buffer().as_ptr(), buffer.as_ptr());

    // Dropping the buffer and client handles must not destroy either native
    // object while the external reference guard is still alive.
    drop(buffer);
    drop(client);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_client_destroy_calls\0") },
        0
    );
    assert!(matches!(
        loader.close(),
        Err(PjrtLoaderError::ActiveLeases { .. })
    ));

    drop(ext_ref);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_decrease_external_ref_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_saw_zero_external_ref\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();

    // Explicit release() succeeds without double-decrement on drop, and
    // propagates native decrease errors cleanly.
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let ext_ref = buffer.acquire_external_reference().unwrap();
    ext_ref.release().unwrap();
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_decrease_external_ref_calls\0") },
        1
    );

    let ext_ref = buffer.acquire_external_reference().unwrap();
    unsafe { fixture.set_mode(23) };
    assert!(matches!(
        ext_ref.release(),
        Err(PjrtBufferError::Client(_))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_decrease_external_ref_calls\0") },
        2
    );

    unsafe { fixture.set_mode(0) };
    buffer.delete().unwrap();
    assert!(matches!(
        buffer.acquire_external_reference(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_increase_external_reference_count"
        })
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_forbidden_after_delete_calls\0") },
        0
    );
    drop(buffer);
    drop(client);
    loader.close().unwrap();
}

#[test]
fn has_default_layout_distinguishes_tiled_transposed_and_strided_layouts() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();

    // Default untiled row-major Tiled ([2, 1, 0], num_tiles = 0)
    assert!(buffer.has_default_layout().unwrap());

    // Tiled (num_tiles = 1) -> false
    unsafe { fixture.set_layout_kind(1) };
    assert!(!buffer.has_default_layout().unwrap());

    // Transposed minor_to_major ([0, 1, 2]) -> false
    unsafe { fixture.set_layout_kind(2) };
    assert!(!buffer.has_default_layout().unwrap());

    // Contiguous row-major Strides ([48, 16, 4] for [2, 3, 4] F32) -> true
    unsafe { fixture.set_layout_kind(3) };
    assert!(buffer.has_default_layout().unwrap());

    // Non-contiguous padded Strides ([64, 16, 4]) -> false
    unsafe { fixture.set_layout_kind(4) };
    assert!(!buffer.has_default_layout().unwrap());

    // Transposed Strides ([4, 8, 24]) -> false
    unsafe { fixture.set_layout_kind(5) };
    assert!(!buffer.has_default_layout().unwrap());

    // Wrong rank minor_to_major ([1, 0] for 3D) -> false
    unsafe { fixture.set_layout_kind(11) };
    assert!(!buffer.has_default_layout().unwrap());

    // OpenXLA-style uninitialized struct_size (0 / 1) for Tiled and Strides default row-major -> true
    unsafe { fixture.set_layout_kind(12) };
    assert!(buffer.has_default_layout().unwrap());
    unsafe { fixture.set_layout_kind(13) };
    assert!(buffer.has_default_layout().unwrap());

    // Scalar 0-D untiled layout -> true
    unsafe {
        fixture.set_layout_kind(0);
        fixture.set_shape_and_size(0, 4);
    }
    assert!(buffer.has_default_layout().unwrap());

    // Malformed outputs fail closed with InvalidOutput.
    unsafe { fixture.set_shape_and_size(3, 96) };
    for invalid_kind in [6, 10] {
        unsafe { fixture.set_layout_kind(invalid_kind) };
        assert!(
            matches!(
                buffer.has_default_layout(),
                Err(PjrtBufferError::InvalidOutput {
                    operation: "buffer_get_memory_layout",
                    ..
                })
            ),
            "expected InvalidOutput for layout kind {invalid_kind}"
        );
    }

    // Native error and deleted buffer checks.
    unsafe {
        fixture.set_layout_kind(0);
        fixture.set_mode(21);
    }
    assert!(matches!(
        buffer.has_default_layout(),
        Err(PjrtBufferError::Client(_))
    ));
    unsafe { fixture.set_mode(0) };
    buffer.delete().unwrap();
    assert!(matches!(
        buffer.has_default_layout(),
        Err(PjrtBufferError::Deleted {
            operation: "buffer_get_memory_layout"
        })
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_forbidden_after_delete_calls\0") },
        0
    );
    drop(buffer);
    drop(client);
    loader.close().unwrap();
}

#[test]
fn cpu_zero_copy_view_exposes_bytes_and_enforces_upstream_eligibility() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let expected: Vec<u8> = (0_u8..96).map(|i| i.wrapping_mul(3).wrapping_add(7)).collect();
    unsafe { fixture.set_bytes(&expected) };
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();

    // Eligible CPU F32 untiled row-major buffer returns Some(view) after awaiting readiness.
    let view = buffer.cpu_zero_copy_view().unwrap().unwrap();
    assert_eq!(view.len(), 96);
    assert!(!view.is_empty());
    assert_eq!(view.as_bytes(), expected.as_slice());
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_ready_event_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        1
    );

    // Dropping original buffer keeps view valid until view drops.
    drop(buffer);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        0
    );
    assert_eq!(view.as_bytes(), expected.as_slice());
    drop(view);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_destroy_saw_zero_external_ref\0") },
        1
    );

    // Eligible Pred (1-byte boolean) and Strides default row-major both succeed.
    unsafe { fixture.reset() };
    unsafe {
        fixture.set_bytes(&expected);
        fixture.set_element_type(PjrtBufferType::Pred);
    }
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let pred_view = buffer.cpu_zero_copy_view().unwrap().unwrap();
    assert_eq!(pred_view.as_bytes(), expected.as_slice());
    pred_view.release().unwrap();

    unsafe {
        fixture.set_element_type(PjrtBufferType::F32);
        fixture.set_layout_kind(3);
    }
    let strides_view = buffer.cpu_zero_copy_view().unwrap().unwrap();
    assert_eq!(strides_view.as_bytes(), expected.as_slice());
    drop(strides_view);

    // Empty 0-byte buffer permits null opaque data pointer and returns empty slice.
    unsafe {
        fixture.set_layout_kind(0);
        fixture.set_shape_and_size(0, 0);
        fixture.set_mode(25);
    }
    let empty_view = buffer.cpu_zero_copy_view().unwrap().unwrap();
    assert!(empty_view.is_empty());
    assert_eq!(empty_view.as_bytes(), &[]);
    drop(empty_view);

    // Non-empty buffer with null opaque data pointer fails closed and releases external ref.
    unsafe { fixture.set_shape_and_size(3, 96) };
    assert!(matches!(
        buffer.cpu_zero_copy_view(),
        Err(PjrtBufferError::InvalidOutput {
            operation: "buffer_opaque_device_memory_data_pointer",
            ..
        })
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        0
    );

    // Ineligible: !is_on_cpu() -> Ok(None) without acquiring external ref.
    unsafe { fixture.reset() };
    unsafe { fixture.set_is_on_cpu(false) };
    assert!(buffer.cpu_zero_copy_view().unwrap().is_none());
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_increase_external_ref_calls\0") },
        0
    );

    // Ineligible: sub-byte non-pred types + Token/Invalid -> Ok(None).
    unsafe { fixture.set_is_on_cpu(true) };
    for ineligible_ty in [
        PjrtBufferType::S1,
        PjrtBufferType::U1,
        PjrtBufferType::S2,
        PjrtBufferType::U2,
        PjrtBufferType::S4,
        PjrtBufferType::U4,
        PjrtBufferType::F4e2m1fn,
        PjrtBufferType::F6e2m3fn,
        PjrtBufferType::F6e3m2fn,
        PjrtBufferType::Token,
        PjrtBufferType::Invalid,
    ] {
        unsafe { fixture.set_element_type(ineligible_ty) };
        assert!(
            buffer.cpu_zero_copy_view().unwrap().is_none(),
            "expected None for element type {ineligible_ty:?}"
        );
    }
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_increase_external_ref_calls\0") },
        0
    );

    // Ineligible: non-default layouts (tiled, transposed, padded/transposed strides) -> Ok(None).
    unsafe { fixture.set_element_type(PjrtBufferType::F32) };
    for non_default_kind in [1, 2, 4, 5] {
        unsafe { fixture.set_layout_kind(non_default_kind) };
        assert!(
            buffer.cpu_zero_copy_view().unwrap().is_none(),
            "expected None for non-default layout kind {non_default_kind}"
        );
    }
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_increase_external_ref_calls\0") },
        0
    );

    drop(buffer);
    drop(client);
    loader.close().unwrap();
}

#[test]
fn zerocopy_slots_fail_closed_when_missing_or_null_without_raising_minimum_api_size() {
    // Table size ending right after IsDeleted still allows creating PjrtBuffer
    // and fails closed on IncreaseExternalReferenceCount / cpu_zero_copy_view.
    let fixture = Fixture::new();
    let legacy_size = PJRT_BUFFER_IS_DELETED_SLOT_OFFSET + 8;
    unsafe {
        fixture.reset();
        fixture.set_table_size(legacy_size);
    }
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    assert!(buffer.has_default_layout().unwrap());
    assert!(matches!(
        buffer.acquire_external_reference(),
        Err(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::IncreaseExternalReferenceCount,
            reported,
            required,
        })) if reported == legacy_size
            && required == PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET + 8
    ));
    drop(buffer);
    drop(client);
    loader.close().unwrap();

    // Table covering Increase but not Decrease must reject before calling Increase.
    let fixture = Fixture::new();
    let without_decrease = PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET;
    unsafe {
        fixture.reset();
        fixture.set_table_size(without_decrease);
    }
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    assert!(matches!(
        buffer.acquire_external_reference(),
        Err(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::DecreaseExternalReferenceCount,
            ..
        }))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_increase_external_ref_calls\0") },
        0
    );
    drop(buffer);
    drop(client);
    loader.close().unwrap();

    // Table covering Increase+Decrease but not OpaqueDeviceMemoryDataPointer.
    let fixture = Fixture::new();
    let without_opaque = PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_SLOT_OFFSET;
    unsafe {
        fixture.reset();
        fixture.set_table_size(without_opaque);
    }
    let (mut loader, client) = client_and_loader(&fixture);
    let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
    let ext_ref = buffer.acquire_external_reference().unwrap();
    assert!(matches!(
        ext_ref.opaque_device_memory_data_pointer(),
        Err(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::OpaqueDeviceMemoryDataPointer,
            ..
        }))
    ));
    drop(ext_ref);
    assert!(matches!(
        buffer.cpu_zero_copy_view(),
        Err(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
            slot: PjrtBufferSlot::OpaqueDeviceMemoryDataPointer,
            ..
        }))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
        0
    );
    drop(buffer);
    drop(client);
    loader.close().unwrap();

    // Null function pointers for each of the 4 slots fail closed with NullFunctionPointer.
    for (mask, expected_slot) in [
        (1, PjrtBufferSlot::GetMemoryLayout),
        (2, PjrtBufferSlot::IncreaseExternalReferenceCount),
        (4, PjrtBufferSlot::DecreaseExternalReferenceCount),
        (8, PjrtBufferSlot::OpaqueDeviceMemoryDataPointer),
    ] {
        let fixture = Fixture::new();
        unsafe {
            fixture.reset();
            fixture.set_null_zerocopy_slots(mask);
        }
        let (mut loader, client) = client_and_loader(&fixture);
        let buffer = unsafe { PjrtBuffer::from_raw(&client, fixture.buffer()) }.unwrap();
        let err = buffer.cpu_zero_copy_view().unwrap_err();
        assert!(
            matches!(
                err,
                PjrtBufferError::Api(PjrtBufferApiError::NullFunctionPointer { slot })
                if slot == expected_slot
            ),
            "mask {mask}: expected NullFunctionPointer({expected_slot:?}), got {err:?}"
        );
        assert_eq!(
            unsafe { fixture.count(b"pjrt_buffer_fixture_external_ref_count\0") },
            0
        );
        assert_eq!(
            unsafe { fixture.count(b"pjrt_buffer_fixture_increase_external_ref_calls\0") },
            0
        );
        drop(buffer);
        drop(client);
        loader.close().unwrap();
    }
}
