mod common;

use jaxlib::pjrt_client::create_pjrt_client;
use jaxlib::pjrt_event::*;
use jaxlib::pjrt_loader::{PjrtApiLoader, PjrtLoaderError};

struct Fixture(common::CFixture);

impl Fixture {
    fn new() -> Self {
        Self(common::CFixture::compile_and_open(
            "pjrt-event",
            "pjrt_event",
            &["-O0"],
        ))
    }

    unsafe fn function<T: Copy>(&self, name: &[u8]) -> T {
        unsafe { self.0.symbol(name) }
    }

    unsafe fn reset(&self) {
        type Reset = unsafe extern "C" fn();
        let reset: Reset = unsafe { self.function(b"pjrt_event_fixture_reset\0") };
        unsafe { reset() };
    }

    unsafe fn set_mode(&self, mode: i32) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_event_fixture_set_mode\0") };
        unsafe { set(mode) };
    }

    unsafe fn set_null_error(&self, enabled: bool) {
        type Set = unsafe extern "C" fn(i32);
        let set: Set = unsafe { self.function(b"pjrt_event_fixture_set_null_error\0") };
        unsafe { set(enabled as i32) };
    }

    unsafe fn event(&self) -> *mut PJRT_Event {
        type Get = unsafe extern "C" fn() -> *mut PJRT_Event;
        let get: Get = unsafe { self.function(b"pjrt_event_fixture_event\0") };
        unsafe { get() }
    }

    unsafe fn count(&self, name: &[u8]) -> i32 {
        type Count = unsafe extern "C" fn() -> i32;
        let count: Count = unsafe { self.function(name) };
        unsafe { count() }
    }
}

fn client_and_loader(fixture: &Fixture) -> (PjrtApiLoader, jaxlib::pjrt_client::PjrtClient) {
    let loader = unsafe { PjrtApiLoader::load(fixture.0.path()) }.unwrap();
    let api = loader.api().unwrap();
    let client = unsafe { create_pjrt_client(&api, &[], None) }.unwrap();
    (loader, client)
}

#[test]
fn event_probe_constants_match_pinned_header() {
    let fixture = Fixture::new();
    assert_eq!(PJRT_EVENT_DESTROY_ARGS_SIZE, 24);
    assert_eq!(PJRT_EVENT_IS_READY_ARGS_SIZE, 25);
    assert_eq!(PJRT_EVENT_ERROR_ARGS_SIZE, 24);
    assert_eq!(PJRT_EVENT_AWAIT_ARGS_SIZE, 24);
    unsafe {
        type Size = unsafe extern "C" fn() -> usize;
        for (name, value) in [
            (
                b"pjrt_event_fixture_event_destroy_slot_offset\0".as_slice(),
                PJRT_EVENT_DESTROY_SLOT_OFFSET,
            ),
            (
                b"pjrt_event_fixture_event_ready_slot_offset\0".as_slice(),
                PJRT_EVENT_IS_READY_SLOT_OFFSET,
            ),
            (
                b"pjrt_event_fixture_event_error_slot_offset\0".as_slice(),
                PJRT_EVENT_ERROR_SLOT_OFFSET,
            ),
            (
                b"pjrt_event_fixture_event_await_slot_offset\0".as_slice(),
                PJRT_EVENT_AWAIT_SLOT_OFFSET,
            ),
        ] {
            let probe: Size = fixture.function(name);
            assert_eq!(probe(), value);
        }
    }
}

#[test]
fn pending_error_is_not_called_and_await_blocks_to_ready() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (mut loader, client) = client_and_loader(&fixture);
    let raw_event = unsafe { fixture.event() };
    let event = unsafe { PjrtEvent::from_raw(&client, raw_event) }.unwrap();
    assert!(!event.is_ready().unwrap());
    assert!(matches!(event.error(), Err(PjrtEventError::Pending)));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_error_calls\0") },
        0
    );
    event.await_ready().unwrap();
    assert!(event.is_ready().unwrap());
    assert!(event.error().unwrap().is_none());
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_await_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_error_calls\0") },
        1
    );
    assert!(matches!(
        loader.close(),
        Err(PjrtLoaderError::ActiveLeases { .. })
    ));
    drop(event);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_destroy_calls\0") },
        1
    );
    drop(client);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_client_destroy_calls\0") },
        1
    );
    loader.close().unwrap();
}

#[test]
fn event_status_and_wait_errors_are_converted_and_cleaned() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_event = unsafe { fixture.event() };
    let event = unsafe { PjrtEvent::from_raw(&client, raw_event) }.unwrap();
    unsafe { fixture.set_mode(4) };
    assert!(matches!(
        event.await_ready(),
        Err(PjrtEventError::Client(_))
    ));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_error_calls\0") },
        0
    );
    unsafe { fixture.set_mode(3) };
    assert!(matches!(event.error(), Ok(Some(_))));
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_error_destroy_calls\0") },
        2
    );
}

#[test]
fn invalid_ready_bool_and_null_event_are_rejected() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_event = unsafe { fixture.event() };
    let event = unsafe { PjrtEvent::from_raw(&client, raw_event) }.unwrap();
    unsafe { fixture.set_mode(2) };
    assert!(matches!(
        event.is_ready(),
        Err(PjrtEventError::InvalidOutput {
            operation: "event_is_ready",
            ..
        })
    ));
    let error = unsafe { PjrtEvent::from_raw(&client, std::ptr::null_mut()) }.unwrap_err();
    assert!(matches!(error, PjrtEventError::NullEvent));
}

#[test]
fn pending_event_drops_without_waiting_or_querying_error() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_event = unsafe { fixture.event() };
    let event = unsafe { PjrtEvent::from_raw(&client, raw_event) }.unwrap();
    drop(event);
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_destroy_calls\0") },
        1
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_error_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_await_calls\0") },
        0
    );
    assert_eq!(
        unsafe { fixture.count(b"pjrt_event_fixture_forbidden_error_calls\0") },
        0
    );
}

#[test]
fn covered_null_event_slot_is_rejected_before_adoption() {
    let fixture = Fixture::new();
    unsafe { fixture.reset() };
    unsafe { fixture.set_null_error(true) };
    let (_loader, client) = client_and_loader(&fixture);
    let raw_event = unsafe { fixture.event() };
    let error = unsafe { PjrtEvent::from_raw(&client, raw_event) }.unwrap_err();
    assert!(matches!(
        error,
        PjrtEventError::Api(PjrtEventApiError::NullFunctionPointer {
            slot: PjrtEventSlot::Error,
        })
    ));
}
