//! Direct bindings for the ownership and metadata operations on a PJRT buffer.
//!
//! A buffer is tied to its creating client.  The client retains the loader/API
//! lease and the buffer retains the client handle, so neither the API table nor
//! the native client can be destroyed while a buffer is live.  This module
//! intentionally exposes no `Send` or `Sync` implementation: the pinned header
//! does not establish thread-safe access to a buffer handle.

use core::ffi::c_void;
use core::fmt;
use core::marker::PhantomData;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use std::cell::Cell;

use crate::pjrt_c_api::PJRT_Api;
use crate::pjrt_client::{PJRT_Device, PjrtClient, PjrtClientError, PjrtClientSlot, PjrtDevice};
use crate::pjrt_error::PJRT_Extension_Base;
use crate::pjrt_event::{PJRT_Event, PjrtEvent, PjrtEventError};
use crate::pjrt_loader::PjrtApi;

/// Opaque PJRT buffer object owned by its client/runtime.
#[repr(C)]
pub struct PJRT_Buffer {
    _private: [u8; 0],
}

/// Opaque PJRT memory space passed to host-buffer creation.
#[repr(C)]
pub struct PJRT_Memory {
    _private: [u8; 0],
}

/// Opaque device-memory layout.  The native producer owns the pointed-to
/// layout; this raw adapter does not inspect or retain it.
#[repr(C)]
pub struct PJRT_Buffer_MemoryLayout {
    _private: [u8; 0],
}

/// Host-buffer lifetime policy from the pinned PJRT C ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum PjrtHostBufferSemantics {
    ImmutableOnlyDuringCall = 0,
    ImmutableUntilTransferCompletes = 1,
    ImmutableZeroCopy = 2,
    MutableZeroCopy = 3,
}

/// Raw PJRT element-type discriminants.  The C enum is represented as `i32`
/// until it has been checked against the pinned set of values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum PjrtBufferType {
    Invalid = 0,
    Pred = 1,
    S8 = 2,
    S16 = 3,
    S32 = 4,
    S64 = 5,
    U8 = 6,
    U16 = 7,
    U32 = 8,
    U64 = 9,
    F16 = 10,
    F32 = 11,
    F64 = 12,
    Bf16 = 13,
    C64 = 14,
    C128 = 15,
    F8e5m2 = 16,
    F8e4m3fn = 17,
    F8e4m3b11fnuz = 18,
    F8e5m2fnuz = 19,
    F8e4m3fnuz = 20,
    S4 = 21,
    U4 = 22,
    Token = 23,
    S2 = 24,
    U2 = 25,
    F8e4m3 = 26,
    F8e3m4 = 27,
    F8e8m0fn = 28,
    F4e2m1fn = 29,
    S1 = 30,
    U1 = 31,
    F6e2m3fn = 32,
    F6e3m2fn = 33,
}

impl PjrtBufferType {
    pub(crate) fn from_raw(raw: i32) -> Result<Self, PjrtBufferError> {
        let value = match raw {
            0 => Self::Invalid,
            1 => Self::Pred,
            2 => Self::S8,
            3 => Self::S16,
            4 => Self::S32,
            5 => Self::S64,
            6 => Self::U8,
            7 => Self::U16,
            8 => Self::U32,
            9 => Self::U64,
            10 => Self::F16,
            11 => Self::F32,
            12 => Self::F64,
            13 => Self::Bf16,
            14 => Self::C64,
            15 => Self::C128,
            16 => Self::F8e5m2,
            17 => Self::F8e4m3fn,
            18 => Self::F8e4m3b11fnuz,
            19 => Self::F8e5m2fnuz,
            20 => Self::F8e4m3fnuz,
            21 => Self::S4,
            22 => Self::U4,
            23 => Self::Token,
            24 => Self::S2,
            25 => Self::U2,
            26 => Self::F8e4m3,
            27 => Self::F8e3m4,
            28 => Self::F8e8m0fn,
            29 => Self::F4e2m1fn,
            30 => Self::S1,
            31 => Self::U1,
            32 => Self::F6e2m3fn,
            33 => Self::F6e3m2fn,
            _ => return Err(PjrtBufferError::InvalidElementType { raw }),
        };
        Ok(value)
    }
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_ElementType_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub element_type: i32,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_Dimensions_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub dims: *const i64,
    pub num_dims: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_OnDeviceSizeInBytes_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub on_device_size_in_bytes: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_Delete_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_IsDeleted_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub is_deleted: u8,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_ReadyEvent_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_IsOnCpu_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub is_on_cpu: u8,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_Device_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub device: *mut crate::pjrt_client::PJRT_Device,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_ToHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub src: *mut PJRT_Buffer,
    pub host_layout: *mut PJRT_Buffer_MemoryLayout,
    pub dst: *mut c_void,
    pub dst_size: usize,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_CopyToDevice_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub dst_device: *mut PJRT_Device,
    pub dst_buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_CopyToMemory_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub dst_memory: *mut PJRT_Memory,
    pub dst_buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_BufferFromHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut crate::pjrt_client::PJRT_Client,
    pub data: *const c_void,
    pub type_: i32,
    pub dims: *const i64,
    pub num_dims: usize,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
    pub host_buffer_semantics: PjrtHostBufferSemantics,
    pub device: *mut PJRT_Device,
    pub memory: *mut PJRT_Memory,
    pub device_layout: *mut PJRT_Buffer_MemoryLayout,
    pub done_with_host_buffer: *mut PJRT_Event,
    pub buffer: *mut PJRT_Buffer,
}

#[allow(non_camel_case_types)]
type PJRT_Buffer_Destroy =
    unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_ElementType =
    unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_Dimensions =
    unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_OnDeviceSizeInBytes = unsafe extern "C" fn(
    *mut PJRT_Buffer_OnDeviceSizeInBytes_Args,
) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_Delete =
    unsafe extern "C" fn(*mut PJRT_Buffer_Delete_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_IsDeleted =
    unsafe extern "C" fn(*mut PJRT_Buffer_IsDeleted_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_ReadyEvent =
    unsafe extern "C" fn(*mut PJRT_Buffer_ReadyEvent_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_IsOnCpu =
    unsafe extern "C" fn(*mut PJRT_Buffer_IsOnCpu_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_Device =
    unsafe extern "C" fn(*mut PJRT_Buffer_Device_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_ToHostBuffer =
    unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_CopyToDevice =
    unsafe extern "C" fn(*mut PJRT_Buffer_CopyToDevice_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Buffer_CopyToMemory =
    unsafe extern "C" fn(*mut PJRT_Buffer_CopyToMemory_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Client_BufferFromHostBuffer = unsafe extern "C" fn(
    *mut PJRT_Client_BufferFromHostBuffer_Args,
) -> *mut crate::pjrt_error::PJRT_Error;

pub const PJRT_BUFFER_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_Destroy_Args, buffer) + size_of::<*mut PJRT_Buffer>();
pub const PJRT_BUFFER_ELEMENT_TYPE_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_ElementType_Args, element_type) + size_of::<i32>();
pub const PJRT_BUFFER_DIMENSIONS_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_Dimensions_Args, num_dims) + size_of::<usize>();
pub const PJRT_BUFFER_ON_DEVICE_SIZE_ARGS_SIZE: usize = offset_of!(
    PJRT_Buffer_OnDeviceSizeInBytes_Args,
    on_device_size_in_bytes
) + size_of::<usize>();
pub const PJRT_BUFFER_DELETE_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_Delete_Args, buffer) + size_of::<*mut PJRT_Buffer>();
pub const PJRT_BUFFER_IS_DELETED_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_IsDeleted_Args, is_deleted) + size_of::<u8>();
pub const PJRT_BUFFER_READY_EVENT_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_ReadyEvent_Args, event) + size_of::<*mut PJRT_Event>();
pub const PJRT_BUFFER_IS_ON_CPU_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_IsOnCpu_Args, is_on_cpu) + size_of::<u8>();
pub const PJRT_BUFFER_DEVICE_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_Device_Args, device) + size_of::<*mut crate::pjrt_client::PJRT_Device>();
pub const PJRT_BUFFER_TO_HOST_BUFFER_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_ToHostBuffer_Args, event) + size_of::<*mut PJRT_Event>();
pub const PJRT_BUFFER_COPY_TO_DEVICE_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_CopyToDevice_Args, dst_buffer) + size_of::<*mut PJRT_Buffer>();
pub const PJRT_BUFFER_COPY_TO_MEMORY_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_CopyToMemory_Args, dst_buffer) + size_of::<*mut PJRT_Buffer>();
pub const PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_BufferFromHostBuffer_Args, buffer) + size_of::<*mut PJRT_Buffer>();

const PJRT_BUFFER_FIRST_SLOT_OFFSET: usize =
    crate::pjrt_c_api::PJRT_API_PREFIX_SIZE + 58 * size_of::<usize>();
pub const PJRT_BUFFER_DESTROY_SLOT_OFFSET: usize = PJRT_BUFFER_FIRST_SLOT_OFFSET;
pub const PJRT_BUFFER_ELEMENT_TYPE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + size_of::<usize>();
pub const PJRT_BUFFER_DIMENSIONS_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 2 * size_of::<usize>();
pub const PJRT_BUFFER_ON_DEVICE_SIZE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 6 * size_of::<usize>();
pub const PJRT_BUFFER_DELETE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 9 * size_of::<usize>();
pub const PJRT_BUFFER_IS_DELETED_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 10 * size_of::<usize>();
pub const PJRT_BUFFER_READY_EVENT_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 14 * size_of::<usize>();
pub const PJRT_BUFFER_IS_ON_CPU_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 13 * size_of::<usize>();
pub const PJRT_BUFFER_DEVICE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 7 * size_of::<usize>();
pub const PJRT_BUFFER_COPY_TO_DEVICE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 11 * size_of::<usize>();
pub const PJRT_BUFFER_COPY_TO_MEMORY_SLOT_OFFSET: usize =
    crate::pjrt_c_api::PJRT_API_PREFIX_SIZE + 92 * size_of::<usize>();
pub const PJRT_BUFFER_TO_HOST_BUFFER_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 12 * size_of::<usize>();
/// This slot is newer than the client constructor prefix and is validated on
/// each host-buffer call independently.
pub const PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_SLOT_OFFSET: usize =
    crate::pjrt_c_api::PJRT_API_PREFIX_SIZE + 22 * size_of::<usize>();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PjrtBufferSlot {
    Destroy,
    ElementType,
    Dimensions,
    OnDeviceSizeInBytes,
    Delete,
    IsDeleted,
    ReadyEvent,
    IsOnCpu,
    Device,
    CopyToDevice,
    CopyToMemory,
    ToHostBuffer,
}

impl fmt::Display for PjrtBufferSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Destroy => "PJRT_Buffer_Destroy",
            Self::ElementType => "PJRT_Buffer_ElementType",
            Self::Dimensions => "PJRT_Buffer_Dimensions",
            Self::OnDeviceSizeInBytes => "PJRT_Buffer_OnDeviceSizeInBytes",
            Self::Delete => "PJRT_Buffer_Delete",
            Self::IsDeleted => "PJRT_Buffer_IsDeleted",
            Self::ReadyEvent => "PJRT_Buffer_ReadyEvent",
            Self::IsOnCpu => "PJRT_Buffer_IsOnCpu",
            Self::Device => "PJRT_Buffer_Device",
            Self::CopyToDevice => "PJRT_Buffer_CopyToDevice",
            Self::CopyToMemory => "PJRT_Buffer_CopyToMemory",
            Self::ToHostBuffer => "PJRT_Buffer_ToHostBuffer",
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PjrtBufferApiError {
    SlotNotCovered {
        slot: PjrtBufferSlot,
        reported: usize,
        required: usize,
    },
    NullFunctionPointer {
        slot: PjrtBufferSlot,
    },
    MisalignedApiPointer {
        address: usize,
        alignment: usize,
    },
}

impl fmt::Display for PjrtBufferApiError {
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

impl std::error::Error for PjrtBufferApiError {}

#[derive(Debug)]
pub enum PjrtBufferError {
    Api(PjrtBufferApiError),
    Client(PjrtClientError),
    Event(PjrtEventError),
    NullBuffer,
    Deleted {
        operation: &'static str,
    },
    InvalidElementType {
        raw: i32,
    },
    InvalidOutput {
        operation: &'static str,
        detail: &'static str,
    },
    InvalidInput {
        operation: &'static str,
        detail: &'static str,
    },
}

impl fmt::Display for PjrtBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::Client(error) => error.fmt(f),
            Self::Event(error) => error.fmt(f),
            Self::NullBuffer => f.write_str("PJRT buffer pointer is null"),
            Self::Deleted { operation } => {
                write!(f, "PJRT buffer is deleted; {operation} is unavailable")
            }
            Self::InvalidElementType { raw } => {
                write!(f, "PJRT buffer returned unknown element type {raw}")
            }
            Self::InvalidOutput { operation, detail } => {
                write!(f, "PJRT {operation} returned malformed output: {detail}")
            }
            Self::InvalidInput { operation, detail } => {
                write!(f, "PJRT {operation} received invalid input: {detail}")
            }
        }
    }
}

impl std::error::Error for PjrtBufferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::Client(error) => Some(error),
            Self::Event(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtClientError> for PjrtBufferError {
    fn from(error: PjrtClientError) -> Self {
        Self::Client(error)
    }
}

impl From<PjrtEventError> for PjrtBufferError {
    fn from(error: PjrtEventError) -> Self {
        Self::Event(error)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PjrtBufferOperations {
    destroy: PJRT_Buffer_Destroy,
    element_type: PJRT_Buffer_ElementType,
    dimensions: PJRT_Buffer_Dimensions,
    on_device_size_in_bytes: PJRT_Buffer_OnDeviceSizeInBytes,
    delete: PJRT_Buffer_Delete,
    is_deleted: PJRT_Buffer_IsDeleted,
    ready_event: Result<Option<PJRT_Buffer_ReadyEvent>, PjrtBufferApiError>,
    is_on_cpu: Result<Option<PJRT_Buffer_IsOnCpu>, PjrtBufferApiError>,
    device: Result<Option<PJRT_Buffer_Device>, PjrtBufferApiError>,
    copy_to_device: Result<Option<PJRT_Buffer_CopyToDevice>, PjrtBufferApiError>,
    copy_to_memory: Result<Option<PJRT_Buffer_CopyToMemory>, PjrtBufferApiError>,
    to_host_buffer: Result<Option<PJRT_Buffer_ToHostBuffer>, PjrtBufferApiError>,
}

fn read_optional_slot<T>(
    pointer: *const crate::pjrt_c_api::PJRT_Api,
    reported: usize,
    offset: usize,
    slot: PjrtBufferSlot,
) -> Result<Option<T>, PjrtBufferApiError>
where
    T: Copy,
{
    let required = offset + size_of::<usize>();
    if reported < required {
        return Err(PjrtBufferApiError::SlotNotCovered {
            slot,
            reported,
            required,
        });
    }
    // SAFETY: The caller's trusted PJRT table contract covers this
    // individually size-checked function-pointer slot.
    let value = unsafe { ptr::read(pointer.cast::<u8>().add(offset).cast::<Option<T>>()) };
    value
        .map(Some)
        .ok_or(PjrtBufferApiError::NullFunctionPointer { slot })
}

fn bind_buffer_operations(api: &PjrtApi<'static>) -> Result<PjrtBufferOperations, PjrtBufferError> {
    let pointer = api.as_ptr();
    let address = pointer as usize;
    let alignment = core::mem::align_of::<PJRT_Api>();
    if !address.is_multiple_of(alignment) {
        return Err(PjrtBufferError::Api(
            PjrtBufferApiError::MisalignedApiPointer { address, alignment },
        ));
    }
    let reported = api.metadata().reported_size;
    macro_rules! read_slot {
        ($offset:expr, $slot:expr, $ty:ty) => {{
            let required = $offset
                .checked_add(size_of::<usize>())
                .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                    slot: $slot,
                    reported,
                    required: usize::MAX,
                }))?;
            if reported < required {
                return Err(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                    slot: $slot,
                    reported,
                    required,
                }));
            }
            // SAFETY: The caller's trusted PJRT table contract covers this
            // individually size-checked, aligned function-pointer slot.
            let value =
                unsafe { ptr::read(pointer.cast::<u8>().add($offset).cast::<Option<$ty>>()) };
            value.ok_or(PjrtBufferError::Api(
                PjrtBufferApiError::NullFunctionPointer { slot: $slot },
            ))
        }};
    }
    let ready_event = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_READY_EVENT_SLOT_OFFSET,
        PjrtBufferSlot::ReadyEvent,
    );
    let is_on_cpu = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_IS_ON_CPU_SLOT_OFFSET,
        PjrtBufferSlot::IsOnCpu,
    );
    let device = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_DEVICE_SLOT_OFFSET,
        PjrtBufferSlot::Device,
    );
    let copy_to_device = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_COPY_TO_DEVICE_SLOT_OFFSET,
        PjrtBufferSlot::CopyToDevice,
    );
    let copy_to_memory = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_COPY_TO_MEMORY_SLOT_OFFSET,
        PjrtBufferSlot::CopyToMemory,
    );
    let to_host_buffer = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_TO_HOST_BUFFER_SLOT_OFFSET,
        PjrtBufferSlot::ToHostBuffer,
    );
    Ok(PjrtBufferOperations {
        destroy: read_slot!(
            PJRT_BUFFER_DESTROY_SLOT_OFFSET,
            PjrtBufferSlot::Destroy,
            PJRT_Buffer_Destroy
        )?,
        element_type: read_slot!(
            PJRT_BUFFER_ELEMENT_TYPE_SLOT_OFFSET,
            PjrtBufferSlot::ElementType,
            PJRT_Buffer_ElementType
        )?,
        dimensions: read_slot!(
            PJRT_BUFFER_DIMENSIONS_SLOT_OFFSET,
            PjrtBufferSlot::Dimensions,
            PJRT_Buffer_Dimensions
        )?,
        on_device_size_in_bytes: read_slot!(
            PJRT_BUFFER_ON_DEVICE_SIZE_SLOT_OFFSET,
            PjrtBufferSlot::OnDeviceSizeInBytes,
            PJRT_Buffer_OnDeviceSizeInBytes
        )?,
        delete: read_slot!(
            PJRT_BUFFER_DELETE_SLOT_OFFSET,
            PjrtBufferSlot::Delete,
            PJRT_Buffer_Delete
        )?,
        is_deleted: read_slot!(
            PJRT_BUFFER_IS_DELETED_SLOT_OFFSET,
            PjrtBufferSlot::IsDeleted,
            PJRT_Buffer_IsDeleted
        )?,
        ready_event,
        is_on_cpu,
        device,
        copy_to_device,
        copy_to_memory,
        to_host_buffer,
    })
}

/// A non-`Send`, non-`Sync` handle to a native PJRT buffer.
pub struct PjrtBuffer {
    client: PjrtClient,
    operations: PjrtBufferOperations,
    buffer: Cell<Option<NonNull<PJRT_Buffer>>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtBuffer")
            .field("buffer", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl PjrtBuffer {
    pub(crate) fn bind_operations(
        client: &PjrtClient,
    ) -> Result<PjrtBufferOperations, PjrtBufferError> {
        bind_buffer_operations(client.api_view())
    }

    /// Adopt a buffer returned by the same native client.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live PJRT buffer owned by `client`, must not already
    /// be owned by another Rust handle, and must remain valid until this handle
    /// destroys it. Ownership transfers to the returned handle only on `Ok`;
    /// on `Err`, the caller retains ownership of the raw pointer. The native
    /// implementation must not unwind through PJRT.
    pub unsafe fn from_raw(
        client: &PjrtClient,
        buffer: *mut PJRT_Buffer,
    ) -> Result<Self, PjrtBufferError> {
        let buffer = NonNull::new(buffer).ok_or(PjrtBufferError::NullBuffer)?;
        let operations = Self::bind_operations(client)?;
        // SAFETY: The operation set was validated against the client's live
        // API table and the raw ownership contract is forwarded.
        unsafe { Self::from_raw_with_operations(client, buffer.as_ptr(), operations) }
    }

    pub(crate) unsafe fn from_raw_with_operations(
        client: &PjrtClient,
        buffer: *mut PJRT_Buffer,
        operations: PjrtBufferOperations,
    ) -> Result<Self, PjrtBufferError> {
        let buffer = NonNull::new(buffer).ok_or(PjrtBufferError::NullBuffer)?;
        Ok(Self {
            client: client.clone_handle(),
            operations,
            buffer: Cell::new(Some(buffer)),
            _not_send_sync: PhantomData,
        })
    }

    /// Destroy a native buffer that could not be adopted into a Rust handle.
    /// The operation set must already have been validated for `client`.
    pub(crate) unsafe fn destroy_raw_with_operations(
        client: &PjrtClient,
        buffer: *mut PJRT_Buffer,
        operations: PjrtBufferOperations,
    ) {
        let mut args = PJRT_Buffer_Destroy_Args {
            struct_size: PJRT_BUFFER_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer,
        };
        // SAFETY: The caller supplies a live buffer returned by this client's
        // API and the operation set was validated before the allocation.
        let raw = unsafe { (operations.destroy)(&mut args) };
        if let Err(error) = client.convert_operation_result(raw) {
            fatal_buffer_destroy(PjrtBufferError::Client(error));
        }
    }

    pub fn as_ptr(&self) -> *mut PJRT_Buffer {
        self.buffer.get().map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub fn destroy(self) {
        drop(self);
    }

    pub fn element_type(&self) -> Result<PjrtBufferType, PjrtBufferError> {
        self.ensure_live("buffer_element_type")?;
        let mut args = PJRT_Buffer_ElementType_Args {
            struct_size: PJRT_BUFFER_ELEMENT_TYPE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            element_type: -1,
        };
        self.client.call_operation(
            self.operations.element_type,
            &mut args,
            "buffer_element_type",
        )?;
        PjrtBufferType::from_raw(args.element_type)
    }

    pub fn dimensions(&self) -> Result<Vec<i64>, PjrtBufferError> {
        self.ensure_live("buffer_dimensions")?;
        let mut args = PJRT_Buffer_Dimensions_Args {
            struct_size: PJRT_BUFFER_DIMENSIONS_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            dims: ptr::null(),
            num_dims: 0,
        };
        self.client
            .call_operation(self.operations.dimensions, &mut args, "buffer_dimensions")?;
        copy_i64_output(args.dims, args.num_dims, "buffer_dimensions")
    }

    pub fn on_device_size_in_bytes(&self) -> Result<usize, PjrtBufferError> {
        self.ensure_live("buffer_on_device_size_in_bytes")?;
        let mut args = PJRT_Buffer_OnDeviceSizeInBytes_Args {
            struct_size: PJRT_BUFFER_ON_DEVICE_SIZE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            on_device_size_in_bytes: 0,
        };
        self.client.call_operation(
            self.operations.on_device_size_in_bytes,
            &mut args,
            "buffer_on_device_size_in_bytes",
        )?;
        Ok(args.on_device_size_in_bytes)
    }

    pub fn delete(&self) -> Result<(), PjrtBufferError> {
        if self.is_deleted()? {
            return Ok(());
        }
        let mut args = PJRT_Buffer_Delete_Args {
            struct_size: PJRT_BUFFER_DELETE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
        };
        self.client
            .call_operation(self.operations.delete, &mut args, "buffer_delete")?;
        Ok(())
    }

    /// Return the native event that signals this buffer's readiness.
    ///
    /// Unlike metadata access, the PJRT contract permits this operation after
    /// deletion; the returned event then reports the native terminal status.
    pub fn ready_event(&self) -> Result<PjrtEvent, PjrtBufferError> {
        let event_operations = PjrtEvent::bind_operations(&self.client)?;
        let operation = self
            .operations
            .ready_event
            .map_err(PjrtBufferError::Api)?
            .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                slot: PjrtBufferSlot::ReadyEvent,
                reported: 0,
                required: PJRT_BUFFER_READY_EVENT_SLOT_OFFSET + size_of::<usize>(),
            }))?;
        let mut args = PJRT_Buffer_ReadyEvent_Args {
            struct_size: PJRT_BUFFER_READY_EVENT_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            event: ptr::null_mut(),
        };
        self.client
            .call_operation(operation, &mut args, "buffer_ready_event")?;
        let event = NonNull::new(args.event).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_ready_event",
            detail: "null event output",
        })?;
        // SAFETY: Event slots were validated before the native call, and the
        // returned pointer is transferred into the event handle on success.
        unsafe {
            PjrtEvent::from_raw_with_operations(&self.client, event.as_ptr(), event_operations)
        }
        .map_err(Into::into)
    }

    pub fn is_on_cpu(&self) -> Result<bool, PjrtBufferError> {
        self.ensure_live("buffer_is_on_cpu")?;
        let operation = self
            .operations
            .is_on_cpu
            .map_err(PjrtBufferError::Api)?
            .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                slot: PjrtBufferSlot::IsOnCpu,
                reported: 0,
                required: PJRT_BUFFER_IS_ON_CPU_SLOT_OFFSET + size_of::<usize>(),
            }))?;
        let mut args = PJRT_Buffer_IsOnCpu_Args {
            struct_size: PJRT_BUFFER_IS_ON_CPU_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            is_on_cpu: 0,
        };
        self.client
            .call_operation(operation, &mut args, "buffer_is_on_cpu")?;
        match args.is_on_cpu {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PjrtBufferError::InvalidOutput {
                operation: "buffer_is_on_cpu",
                detail: "boolean output is neither 0 nor 1",
            }),
        }
    }

    pub fn device(&self) -> Result<PjrtDevice, PjrtBufferError> {
        self.ensure_live("buffer_device")?;
        let operation = self
            .operations
            .device
            .map_err(PjrtBufferError::Api)?
            .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                slot: PjrtBufferSlot::Device,
                reported: 0,
                required: PJRT_BUFFER_DEVICE_SLOT_OFFSET + size_of::<usize>(),
            }))?;
        let mut args = PJRT_Buffer_Device_Args {
            struct_size: PJRT_BUFFER_DEVICE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            device: ptr::null_mut(),
        };
        self.client
            .call_operation(operation, &mut args, "buffer_device")?;
        self.client
            .device_from_raw_handle(args.device, "buffer_device")
            .map_err(PjrtBufferError::from)
    }

    /// Asynchronously copy this buffer to a device owned by the same PJRT
    /// client and adopt the returned destination buffer.
    ///
    /// # Safety
    ///
    /// `dst_device` must be a live `PJRT_Device` from this buffer's client,
    /// and both native objects/API callbacks must remain valid for the
    /// operation. The raw adapter does not retain the destination device or
    /// prove client identity; the caller must uphold the pinned same-client
    /// contract. On native error, output fields are ignored. On success, the
    /// returned destination buffer is owned by the result and retains this
    /// buffer's client/API lease.
    pub unsafe fn copy_to_device_raw(
        &self,
        dst_device: *mut PJRT_Device,
    ) -> Result<PjrtBuffer, PjrtBufferError> {
        self.ensure_live("buffer_copy_to_device")?;
        if dst_device.is_null() {
            return Err(PjrtBufferError::InvalidInput {
                operation: "buffer_copy_to_device",
                detail: "null destination device pointer",
            });
        }
        let operation = self
            .operations
            .copy_to_device
            .map_err(PjrtBufferError::Api)?
            .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                slot: PjrtBufferSlot::CopyToDevice,
                reported: 0,
                required: PJRT_BUFFER_COPY_TO_DEVICE_SLOT_OFFSET + size_of::<usize>(),
            }))?;
        let mut args = PJRT_Buffer_CopyToDevice_Args {
            struct_size: PJRT_BUFFER_COPY_TO_DEVICE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            dst_device,
            dst_buffer: ptr::null_mut(),
        };
        let result = self
            .client
            .call_operation(operation, &mut args, "buffer_copy_to_device");
        if let Err(error) = result {
            // PJRT does not transfer output ownership on native failure.
            return Err(PjrtBufferError::Client(error));
        }
        let buffer = NonNull::new(args.dst_buffer).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_copy_to_device",
            detail: "successful copy returned a null destination buffer",
        })?;
        // SAFETY: The same-client contract and destroy slot were established
        // when this source buffer was adopted; success transfers the output.
        unsafe { Self::from_raw_with_operations(&self.client, buffer.as_ptr(), self.operations) }
    }

    /// Copy this buffer to a memory space owned by the same PJRT client and
    /// adopt the returned destination buffer.
    ///
    /// # Safety
    ///
    /// `dst_memory` must be a live `PJRT_Memory` from this buffer's client,
    /// and the native objects/API callbacks must remain valid for the
    /// operation. On native error, output fields are ignored. On success, the
    /// returned destination buffer is owned by the result and retains this
    /// buffer's client/API lease.
    pub unsafe fn copy_to_memory_raw(
        &self,
        dst_memory: *mut PJRT_Memory,
    ) -> Result<PjrtBuffer, PjrtBufferError> {
        self.ensure_live("buffer_copy_to_memory")?;
        if dst_memory.is_null() {
            return Err(PjrtBufferError::InvalidInput {
                operation: "buffer_copy_to_memory",
                detail: "null destination memory pointer",
            });
        }
        let operation = self
            .operations
            .copy_to_memory
            .map_err(PjrtBufferError::Api)?
            .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                slot: PjrtBufferSlot::CopyToMemory,
                reported: 0,
                required: PJRT_BUFFER_COPY_TO_MEMORY_SLOT_OFFSET + size_of::<usize>(),
            }))?;
        let mut args = PJRT_Buffer_CopyToMemory_Args {
            struct_size: PJRT_BUFFER_COPY_TO_MEMORY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            dst_memory,
            dst_buffer: ptr::null_mut(),
        };
        let result = self
            .client
            .call_operation(operation, &mut args, "buffer_copy_to_memory");
        if let Err(error) = result {
            return Err(PjrtBufferError::Client(error));
        }
        let buffer = NonNull::new(args.dst_buffer).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_copy_to_memory",
            detail: "successful copy returned a null destination buffer",
        })?;
        // SAFETY: The caller supplied the same-client memory and native
        // success transfers ownership of the returned buffer.
        unsafe { Self::from_raw_with_operations(&self.client, buffer.as_ptr(), self.operations) }
    }

    fn ensure_live(&self, operation: &'static str) -> Result<(), PjrtBufferError> {
        if self.is_deleted()? {
            return Err(PjrtBufferError::Deleted { operation });
        }
        Ok(())
    }

    pub fn is_deleted(&self) -> Result<bool, PjrtBufferError> {
        let mut args = PJRT_Buffer_IsDeleted_Args {
            struct_size: PJRT_BUFFER_IS_DELETED_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.as_ptr(),
            is_deleted: 0,
        };
        self.client
            .call_operation(self.operations.is_deleted, &mut args, "buffer_is_deleted")?;
        match args.is_deleted {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PjrtBufferError::InvalidOutput {
                operation: "buffer_is_deleted",
                detail: "boolean output is neither 0 nor 1",
            }),
        }
    }

    /// Copy this buffer to caller-provided host storage, or query the required
    /// byte count when `dst` is null.  A non-null destination remains borrowed
    /// by the native runtime until the returned event is ready; this raw API
    /// does not manufacture a Rust lifetime extension.
    ///
    /// # Safety
    ///
    /// `host_layout` must be a valid PJRT layout for the duration of the
    /// native call.  If `dst` is non-null, it must point to writable storage
    /// of at least `dst_size` bytes and remain valid until the returned event
    /// completes.  A null `dst` performs the documented size query and
    /// ignores the input `dst_size`; that form returns no event.
    pub unsafe fn to_host_buffer_raw(
        &self,
        host_layout: *mut PJRT_Buffer_MemoryLayout,
        dst: *mut c_void,
        dst_size: usize,
    ) -> Result<PjrtBufferToHostBufferResult, PjrtBufferError> {
        self.ensure_live("buffer_to_host_buffer")?;
        let operation = self
            .operations
            .to_host_buffer
            .map_err(PjrtBufferError::Api)?
            .ok_or(PjrtBufferError::Api(PjrtBufferApiError::SlotNotCovered {
                slot: PjrtBufferSlot::ToHostBuffer,
                reported: 0,
                required: PJRT_BUFFER_TO_HOST_BUFFER_SLOT_OFFSET + size_of::<usize>(),
            }))?;
        let event_operations = if dst.is_null() {
            None
        } else {
            Some(PjrtEvent::bind_operations(&self.client)?)
        };
        let mut args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: PJRT_BUFFER_TO_HOST_BUFFER_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            src: self.as_ptr(),
            host_layout,
            dst,
            dst_size,
            event: ptr::null_mut(),
        };
        let result = self
            .client
            .call_operation(operation, &mut args, "buffer_to_host_buffer");
        if let Err(error) = result {
            // PJRT transfers output ownership only on success.  Ignore any
            // partial event field on Err; it may be borrowed or stale.
            return Err(PjrtBufferError::Client(error));
        }
        let required_size = args.dst_size;
        if dst.is_null() {
            if !args.event.is_null() {
                return Err(PjrtBufferError::InvalidOutput {
                    operation: "buffer_to_host_buffer",
                    detail: "size query returned an event",
                });
            }
            return Ok(PjrtBufferToHostBufferResult {
                required_size,
                event: None,
            });
        }
        let event = NonNull::new(args.event).ok_or(PjrtBufferError::InvalidOutput {
            operation: "buffer_to_host_buffer",
            detail: "copy returned a null event",
        })?;
        // SAFETY: Event slots were validated before the native copy and the
        // successful output is transferred into this owner.
        let event = unsafe {
            PjrtEvent::from_raw_with_operations(
                &self.client,
                event.as_ptr(),
                event_operations.ok_or(PjrtBufferError::InvalidOutput {
                    operation: "buffer_to_host_buffer",
                    detail: "event operations were not prepared",
                })?,
            )
        }?;
        Ok(PjrtBufferToHostBufferResult {
            required_size,
            event: Some(event),
        })
    }
}

/// Result of [`PjrtBuffer::to_host_buffer_raw`].
#[derive(Debug)]
pub struct PjrtBufferToHostBufferResult {
    pub required_size: usize,
    /// `None` is the documented size-query form (`dst == null`).
    pub event: Option<PjrtEvent>,
}

/// Owned results of [`PjrtClient::buffer_from_host_buffer_raw`].
pub struct PjrtBufferFromHostBufferResult {
    pub buffer: PjrtBuffer,
    /// The runtime's completion signal.  The PJRT `out` field is required for
    /// this operation; the handle owns it and the caller must eventually drop
    /// it (or call [`PjrtEvent::destroy`]).
    pub done_with_host_buffer: PjrtEvent,
}

impl fmt::Debug for PjrtBufferFromHostBufferResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtBufferFromHostBufferResult")
            .field("buffer", &self.buffer)
            .field("done_with_host_buffer", &self.done_with_host_buffer)
            .finish()
    }
}

impl PjrtClient {
    /// Asynchronously create a device buffer from caller-owned host storage.
    ///
    /// This is intentionally a raw-pointer API.  The caller must guarantee
    /// that `data`, `dims`, `byte_strides`, and `device_layout` are valid for
    /// the native call.  In addition, the host-storage promise from
    /// `host_buffer_semantics` applies after return: for transfer-completion
    /// and zero-copy modes, `data` must remain alive and immutable or mutable
    /// exactly as specified by the PJRT header until the returned completion
    /// event fires (and for zero-copy buffers, until the buffer is released).
    /// This adapter does not create a Rust slice or extend that lifetime.
    ///
    /// Ownership of returned `buffer` and `done_with_host_buffer` transfers to
    /// the result only on `Ok`.  The native implementation must return both
    /// objects from this client and must not unwind through C.
    /// On `Err`, output fields are ignored because PJRT does not transfer
    /// ownership of partial outputs on a failed operation.  Native success
    /// with a malformed partial output is handled and cleaned up locally.
    ///
    /// # Safety
    ///
    /// All raw pointers and their pointed-to storage must satisfy the PJRT C
    /// ABI for the whole period promised by the selected host semantics.
    /// `device` and `memory`, when supplied, must be live objects belonging to
    /// this client.  The caller must not mutate `data` while the runtime may
    /// access it, including `MutableZeroCopy` (where mutation is performed by
    /// the runtime, not by the caller).
    /// `dims` and `byte_strides` must each point to `i64` arrays of their
    /// declared lengths (or be null when that length is zero).  A non-empty
    /// stride array must have exactly `num_dims` entries.  Negative strides
    /// and a data pointer into the interior of the host allocation are valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn buffer_from_host_buffer_raw(
        &self,
        data: *const c_void,
        element_type: PjrtBufferType,
        dims: *const i64,
        num_dims: usize,
        byte_strides: *const i64,
        num_byte_strides: usize,
        host_buffer_semantics: PjrtHostBufferSemantics,
        device: *mut PJRT_Device,
        memory: *mut PJRT_Memory,
        device_layout: *mut PJRT_Buffer_MemoryLayout,
    ) -> Result<PjrtBufferFromHostBufferResult, PjrtBufferError> {
        validate_i64_input(dims, num_dims, "dims")?;
        validate_i64_input(byte_strides, num_byte_strides, "byte_strides")?;
        if num_byte_strides != 0 && num_byte_strides != num_dims {
            return Err(PjrtBufferError::InvalidInput {
                operation: "client_buffer_from_host_buffer",
                detail: "byte_strides length must be zero or equal to num_dims",
            });
        }

        // Validate every operation which will own an output before entering
        // the foreign callback.  Thus a missing Destroy/Event slot cannot
        // leave a native allocation unowned after this call succeeds.
        let buffer_operations = PjrtBuffer::bind_operations(self)?;
        let event_operations = PjrtEvent::bind_operations(self)?;
        // SAFETY: The client retains the trusted API table for this call, and
        // this exact C function-pointer type matches the pinned header.
        let operation: PJRT_Client_BufferFromHostBuffer = unsafe {
            self.read_extra_slot(
                PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_SLOT_OFFSET,
                PjrtClientSlot::BufferFromHostBuffer,
            )
        }
        .map_err(PjrtBufferError::from)?;
        let mut args = PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            data,
            type_: element_type as i32,
            dims,
            num_dims,
            byte_strides,
            num_byte_strides,
            host_buffer_semantics,
            device,
            memory,
            device_layout,
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        // SAFETY: The caller's raw-pointer contract is forwarded unchanged;
        // all operation and output ownership guards were established above.
        let call_result =
            self.call_operation(operation, &mut args, "client_buffer_from_host_buffer");
        if let Err(error) = call_result {
            // PJRT output ownership transfers only after a successful native
            // operation.  Do not inspect or destroy partial fields on Err:
            // they may be stale, borrowed, or otherwise non-owned.
            return Err(PjrtBufferError::Client(error));
        }
        let buffer = NonNull::new(args.buffer).ok_or_else(|| {
            if !args.done_with_host_buffer.is_null() {
                // SAFETY: The event was returned by this client's operation
                // and its destroy slot was prevalidated.
                unsafe {
                    PjrtEvent::destroy_raw_with_operations(
                        self,
                        args.done_with_host_buffer,
                        event_operations,
                    )
                };
            }
            PjrtBufferError::InvalidOutput {
                operation: "client_buffer_from_host_buffer",
                detail: "null buffer output",
            }
        })?;
        let event = NonNull::new(args.done_with_host_buffer).ok_or_else(|| {
            // The buffer was returned alongside a malformed event output.
            // Destroy it before reporting the output contract violation.
            // SAFETY: Buffer operations were validated before allocation.
            unsafe {
                PjrtBuffer::destroy_raw_with_operations(self, buffer.as_ptr(), buffer_operations)
            };
            PjrtBufferError::InvalidOutput {
                operation: "client_buffer_from_host_buffer",
                detail: "null done_with_host_buffer output",
            }
        })?;
        // SAFETY: Event operations were validated before allocation and the
        // non-null pointer is transferred to this owner.
        let done_with_host_buffer =
            unsafe { PjrtEvent::from_raw_with_operations(self, event.as_ptr(), event_operations) }?;
        // SAFETY: Buffer operations were validated before allocation and the
        // non-null pointer is transferred to this owner.
        let buffer = unsafe {
            PjrtBuffer::from_raw_with_operations(self, buffer.as_ptr(), buffer_operations)
        }?;
        Ok(PjrtBufferFromHostBufferResult {
            buffer,
            done_with_host_buffer,
        })
    }
}

fn validate_i64_input(
    pointer: *const i64,
    length: usize,
    name: &'static str,
) -> Result<(), PjrtBufferError> {
    if length == 0 {
        return Ok(());
    }
    if pointer.is_null() {
        return Err(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: if name == "dims" {
                "nonzero num_dims with null dims"
            } else {
                "nonzero num_byte_strides with null byte_strides"
            },
        });
    }
    if !(pointer as usize).is_multiple_of(core::mem::align_of::<i64>()) {
        return Err(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension pointer is misaligned",
        });
    }
    let bytes = length
        .checked_mul(size_of::<i64>())
        .ok_or(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension length overflows byte range",
        })?;
    if bytes > isize::MAX as usize || length > isize::MAX as usize {
        return Err(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension length exceeds addressable range",
        });
    }
    (pointer as usize)
        .checked_add(bytes)
        .ok_or(PjrtBufferError::InvalidInput {
            operation: "client_buffer_from_host_buffer",
            detail: "dimension pointer range overflows address space",
        })?;
    Ok(())
}

pub(crate) fn copy_i64_output(
    pointer: *const i64,
    length: usize,
    operation: &'static str,
) -> Result<Vec<i64>, PjrtBufferError> {
    if length == 0 {
        return Ok(Vec::new());
    }
    if pointer.is_null() {
        return Err(PjrtBufferError::InvalidOutput {
            operation,
            detail: "nonzero length with null pointer",
        });
    }
    if !(pointer as usize).is_multiple_of(core::mem::align_of::<i64>()) {
        return Err(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output pointer is misaligned",
        });
    }
    let bytes = length
        .checked_mul(size_of::<i64>())
        .ok_or(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output length overflows byte range",
        })?;
    (pointer as usize)
        .checked_add(bytes)
        .ok_or(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output pointer range overflows address space",
        })?;
    if bytes > isize::MAX as usize || length > isize::MAX as usize {
        return Err(PjrtBufferError::InvalidOutput {
            operation,
            detail: "output length exceeds addressable range",
        });
    }
    // SAFETY: The exact PJRT call promises a client-owned array for the
    // buffer lifetime; null, alignment, and addressability are checked above.
    Ok(unsafe { std::slice::from_raw_parts(pointer, length) }.to_vec())
}

impl Drop for PjrtBuffer {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        let mut args = PJRT_Buffer_Destroy_Args {
            struct_size: PJRT_BUFFER_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            buffer: buffer.as_ptr(),
        };
        // SAFETY: The buffer was adopted under the constructor contract, and
        // the client/API lease is retained in `self.client` for this call.
        let result = unsafe { (self.operations.destroy)(&mut args) };
        if let Err(error) = self.client.convert_operation_result(result) {
            fatal_buffer_destroy(PjrtBufferError::Client(error));
        }
    }
}

fn fatal_buffer_destroy(error: PjrtBufferError) -> ! {
    eprintln!("fatal PJRT_Buffer_Destroy error: {error}");
    std::process::abort();
}
