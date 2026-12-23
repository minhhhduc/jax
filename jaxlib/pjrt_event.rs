//! Direct PJRT event ownership and status bindings.
//!
//! Events retain their creating client/API lease and remain deliberately
//! non-`Send`/non-`Sync`.  `PJRT_Event_Error` is only called after a native
//! readiness check; pending status is represented explicitly rather than as
//! a false-success result.

use core::fmt;
use core::marker::PhantomData;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use std::cell::Cell;

use crate::pjrt_c_api::PJRT_Api;
use crate::pjrt_client::{PjrtClient, PjrtClientError};
use crate::pjrt_error::{NativePjrtError, PJRT_Error, PJRT_Extension_Base};
use crate::pjrt_loader::PjrtApi;

/// Opaque native PJRT event.
#[repr(C)]
pub struct PJRT_Event {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Event_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Event_IsReady_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
    pub is_ready: u8,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Event_Error_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Event_Await_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}

type PjrtEventDestroy = unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error;
type PjrtEventIsReady = unsafe extern "C" fn(*mut PJRT_Event_IsReady_Args) -> *mut PJRT_Error;
type PjrtEventErrorFn = unsafe extern "C" fn(*mut PJRT_Event_Error_Args) -> *mut PJRT_Error;
type PjrtEventAwait = unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error;

pub const PJRT_EVENT_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_Event_Destroy_Args, event) + size_of::<*mut PJRT_Event>();
pub const PJRT_EVENT_IS_READY_ARGS_SIZE: usize =
    offset_of!(PJRT_Event_IsReady_Args, is_ready) + size_of::<u8>();
pub const PJRT_EVENT_ERROR_ARGS_SIZE: usize =
    offset_of!(PJRT_Event_Error_Args, event) + size_of::<*mut PJRT_Event>();
pub const PJRT_EVENT_AWAIT_ARGS_SIZE: usize =
    offset_of!(PJRT_Event_Await_Args, event) + size_of::<*mut PJRT_Event>();

const PJRT_EVENT_FIRST_SLOT_OFFSET: usize =
    crate::pjrt_c_api::PJRT_API_PREFIX_SIZE + 5 * size_of::<usize>();
pub const PJRT_EVENT_DESTROY_SLOT_OFFSET: usize = PJRT_EVENT_FIRST_SLOT_OFFSET;
pub const PJRT_EVENT_IS_READY_SLOT_OFFSET: usize =
    PJRT_EVENT_FIRST_SLOT_OFFSET + size_of::<usize>();
pub const PJRT_EVENT_ERROR_SLOT_OFFSET: usize =
    PJRT_EVENT_FIRST_SLOT_OFFSET + 2 * size_of::<usize>();
pub const PJRT_EVENT_AWAIT_SLOT_OFFSET: usize =
    PJRT_EVENT_FIRST_SLOT_OFFSET + 3 * size_of::<usize>();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PjrtEventSlot {
    Destroy,
    IsReady,
    Error,
    Await,
}

impl fmt::Display for PjrtEventSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Destroy => "PJRT_Event_Destroy",
            Self::IsReady => "PJRT_Event_IsReady",
            Self::Error => "PJRT_Event_Error",
            Self::Await => "PJRT_Event_Await",
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtEventApiError {
    SlotNotCovered {
        slot: PjrtEventSlot,
        reported: usize,
        required: usize,
    },
    NullFunctionPointer {
        slot: PjrtEventSlot,
    },
    MisalignedApiPointer {
        address: usize,
        alignment: usize,
    },
}

impl fmt::Display for PjrtEventApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SlotNotCovered {
                slot,
                reported,
                required,
            } => write!(
                f,
                "PJRT API struct_size {reported} does not cover {slot} (requires {required})"
            ),
            Self::NullFunctionPointer { slot } => write!(f, "{slot} function pointer is null"),
            Self::MisalignedApiPointer { address, alignment } => write!(
                f,
                "PJRT API pointer 0x{address:x} is not aligned to {alignment} bytes"
            ),
        }
    }
}

impl std::error::Error for PjrtEventApiError {}

#[derive(Debug)]
pub enum PjrtEventError {
    Api(PjrtEventApiError),
    Client(PjrtClientError),
    NullEvent,
    Pending,
    InvalidOutput {
        operation: &'static str,
        detail: &'static str,
    },
}

impl fmt::Display for PjrtEventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::Client(error) => error.fmt(f),
            Self::NullEvent => f.write_str("PJRT event pointer is null"),
            Self::Pending => f.write_str("PJRT event is not ready"),
            Self::InvalidOutput { operation, detail } => {
                write!(f, "PJRT {operation} returned malformed output: {detail}")
            }
        }
    }
}

impl std::error::Error for PjrtEventError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::Client(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtClientError> for PjrtEventError {
    fn from(error: PjrtClientError) -> Self {
        Self::Client(error)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PjrtEventOperations {
    destroy: PjrtEventDestroy,
    is_ready: PjrtEventIsReady,
    error: PjrtEventErrorFn,
    await_ready: PjrtEventAwait,
}

fn bind_event_operations(api: &PjrtApi<'static>) -> Result<PjrtEventOperations, PjrtEventError> {
    let pointer = api.as_ptr();
    let address = pointer as usize;
    let alignment = core::mem::align_of::<PJRT_Api>();
    if !address.is_multiple_of(alignment) {
        return Err(PjrtEventError::Api(
            PjrtEventApiError::MisalignedApiPointer { address, alignment },
        ));
    }
    let reported = api.metadata().reported_size;
    macro_rules! read_slot {
        ($offset:expr, $slot:expr, $ty:ty) => {{
            let required = $offset + size_of::<usize>();
            if reported < required {
                return Err(PjrtEventError::Api(PjrtEventApiError::SlotNotCovered {
                    slot: $slot,
                    reported,
                    required,
                }));
            }
            // SAFETY: The caller's trusted PJRT table contract covers this
            // individually size-checked function-pointer slot.
            let value =
                unsafe { ptr::read(pointer.cast::<u8>().add($offset).cast::<Option<$ty>>()) };
            value.ok_or(PjrtEventError::Api(
                PjrtEventApiError::NullFunctionPointer { slot: $slot },
            ))
        }};
    }
    Ok(PjrtEventOperations {
        destroy: read_slot!(
            PJRT_EVENT_DESTROY_SLOT_OFFSET,
            PjrtEventSlot::Destroy,
            PjrtEventDestroy
        )?,
        is_ready: read_slot!(
            PJRT_EVENT_IS_READY_SLOT_OFFSET,
            PjrtEventSlot::IsReady,
            PjrtEventIsReady
        )?,
        error: read_slot!(
            PJRT_EVENT_ERROR_SLOT_OFFSET,
            PjrtEventSlot::Error,
            PjrtEventErrorFn
        )?,
        await_ready: read_slot!(
            PJRT_EVENT_AWAIT_SLOT_OFFSET,
            PjrtEventSlot::Await,
            PjrtEventAwait
        )?,
    })
}

/// A non-`Send`, non-`Sync` PJRT event handle.
pub struct PjrtEvent {
    client: PjrtClient,
    operations: PjrtEventOperations,
    event: Cell<Option<NonNull<PJRT_Event>>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtEvent")
            .field("event", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl PjrtEvent {
    pub(crate) fn bind_operations(
        client: &PjrtClient,
    ) -> Result<PjrtEventOperations, PjrtEventError> {
        bind_event_operations(client.api_view())
    }

    /// Adopt a live event returned by the same native client.
    ///
    /// # Safety
    ///
    /// `event` must be live, owned by `client`, and not owned by another Rust
    /// handle. Ownership transfers only on `Ok`; on `Err`, the caller retains
    /// the raw pointer. The native implementation must not unwind through PJRT.
    pub unsafe fn from_raw(
        client: &PjrtClient,
        event: *mut PJRT_Event,
    ) -> Result<Self, PjrtEventError> {
        let event = NonNull::new(event).ok_or(PjrtEventError::NullEvent)?;
        let operations = Self::bind_operations(client)?;
        // SAFETY: The operation set was validated against the client's live
        // API table and the raw event ownership contract is forwarded.
        unsafe { Self::from_raw_with_operations(client, event.as_ptr(), operations) }
    }

    pub(crate) unsafe fn from_raw_with_operations(
        client: &PjrtClient,
        event: *mut PJRT_Event,
        operations: PjrtEventOperations,
    ) -> Result<Self, PjrtEventError> {
        let event = NonNull::new(event).ok_or(PjrtEventError::NullEvent)?;
        Ok(Self {
            client: client.clone_handle(),
            operations,
            event: Cell::new(Some(event)),
            _not_send_sync: PhantomData,
        })
    }

    /// Destroy a native event that could not be adopted into a Rust handle.
    /// The operation set must already have been validated for `client`.
    pub(crate) unsafe fn destroy_raw_with_operations(
        client: &PjrtClient,
        event: *mut PJRT_Event,
        operations: PjrtEventOperations,
    ) {
        let mut args = PJRT_Event_Destroy_Args {
            struct_size: PJRT_EVENT_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            event,
        };
        // SAFETY: The caller supplies a live event returned by this client's
        // API and the operation set was validated before the allocation.
        let raw = unsafe { (operations.destroy)(&mut args) };
        if let Err(error) = client.convert_operation_result(raw) {
            eprintln!("fatal PJRT_Event_Destroy error: {error}");
            std::process::abort();
        }
    }

    pub fn as_ptr(&self) -> *mut PJRT_Event {
        self.event.get().map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub fn is_ready(&self) -> Result<bool, PjrtEventError> {
        let mut args = PJRT_Event_IsReady_Args {
            struct_size: PJRT_EVENT_IS_READY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            event: self.as_ptr(),
            is_ready: 0,
        };
        self.client
            .call_operation(self.operations.is_ready, &mut args, "event_is_ready")?;
        match args.is_ready {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PjrtEventError::InvalidOutput {
                operation: "event_is_ready",
                detail: "boolean output is neither 0 nor 1",
            }),
        }
    }

    pub fn error(&self) -> Result<Option<Box<NativePjrtError>>, PjrtEventError> {
        if !self.is_ready()? {
            return Err(PjrtEventError::Pending);
        }
        let mut args = PJRT_Event_Error_Args {
            struct_size: PJRT_EVENT_ERROR_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            event: self.as_ptr(),
        };
        let raw = unsafe { (self.operations.error)(&mut args) };
        self.client
            .convert_operation_status(raw)
            .map_err(PjrtEventError::from)
    }

    /// Block in the native implementation until this event is ready.
    pub fn await_ready(&self) -> Result<(), PjrtEventError> {
        let mut args = PJRT_Event_Await_Args {
            struct_size: PJRT_EVENT_AWAIT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            event: self.as_ptr(),
        };
        self.client
            .call_operation(self.operations.await_ready, &mut args, "event_await")
            .map_err(PjrtEventError::from)
    }

    pub fn destroy(self) {
        drop(self);
    }
}

impl Drop for PjrtEvent {
    fn drop(&mut self) {
        let Some(event) = self.event.take() else {
            return;
        };
        let mut args = PJRT_Event_Destroy_Args {
            struct_size: PJRT_EVENT_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            event: event.as_ptr(),
        };
        // SAFETY: The event was adopted under the constructor contract and
        // the retained client/API lease remains live through this call.
        let raw = unsafe { (self.operations.destroy)(&mut args) };
        if let Err(error) = self.client.convert_operation_result(raw) {
            eprintln!("fatal PJRT_Event_Destroy error: {error}");
            std::process::abort();
        }
    }
}
