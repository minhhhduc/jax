//! Typed, non-owning handles for PJRT memory spaces.
//!
//! PJRT memory objects have the lifetime of their owning device/client and do
//! not expose a destroy operation.  The Rust handle therefore retains the
//! device and API lease while copying only metadata returned by the runtime.

use core::ffi::c_char;
use core::fmt;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use std::sync::Arc;

use crate::pjrt_client::{
    PJRT_Device, PJRT_MEMORY_ADDRESSABLE_DEVICES_SLOT_OFFSET, PJRT_MEMORY_DEBUG_STRING_SLOT_OFFSET,
    PJRT_MEMORY_ID_SLOT_OFFSET, PJRT_MEMORY_KIND_SLOT_OFFSET, PJRT_MEMORY_TO_STRING_SLOT_OFFSET,
    PjrtClient, PjrtClientError, PjrtClientSlot, PjrtDevice,
};
use crate::pjrt_error::{PJRT_Error, PJRT_Extension_Base};

/// Opaque native memory-space object.  PJRT owns this object; callers do not
/// destroy it directly.
#[repr(C)]
pub struct PJRT_Memory {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Device_AddressableMemories_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub memories: *const *mut PJRT_Memory,
    pub num_memories: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Device_DefaultMemory_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub memory: *mut PJRT_Memory,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Memory_Id_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub id: i32,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Memory_Kind_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub kind: *const c_char,
    pub kind_size: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Memory_DebugString_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub debug_string: *const c_char,
    pub debug_string_size: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Memory_ToString_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub to_string: *const c_char,
    pub to_string_size: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Memory_AddressableByDevices_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub devices: *const *mut PJRT_Device,
    pub num_devices: usize,
}

#[allow(non_camel_case_types)]
pub type PJRT_Device_AddressableMemories =
    unsafe extern "C" fn(*mut PJRT_Device_AddressableMemories_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
pub type PJRT_Device_DefaultMemory =
    unsafe extern "C" fn(*mut PJRT_Device_DefaultMemory_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Memory_Id = unsafe extern "C" fn(*mut PJRT_Memory_Id_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Memory_Kind = unsafe extern "C" fn(*mut PJRT_Memory_Kind_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Memory_DebugString =
    unsafe extern "C" fn(*mut PJRT_Memory_DebugString_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Memory_ToString = unsafe extern "C" fn(*mut PJRT_Memory_ToString_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Memory_AddressableByDevices =
    unsafe extern "C" fn(*mut PJRT_Memory_AddressableByDevices_Args) -> *mut PJRT_Error;

pub const PJRT_DEVICE_ADDRESSABLE_MEMORIES_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_AddressableMemories_Args, num_memories) + size_of::<usize>();
pub const PJRT_DEVICE_DEFAULT_MEMORY_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_DefaultMemory_Args, memory) + size_of::<*mut PJRT_Memory>();
pub const PJRT_MEMORY_ID_ARGS_SIZE: usize = offset_of!(PJRT_Memory_Id_Args, id) + size_of::<i32>();
pub const PJRT_MEMORY_KIND_ARGS_SIZE: usize =
    offset_of!(PJRT_Memory_Kind_Args, kind_size) + size_of::<usize>();
pub const PJRT_MEMORY_DEBUG_STRING_ARGS_SIZE: usize =
    offset_of!(PJRT_Memory_DebugString_Args, debug_string_size) + size_of::<usize>();
pub const PJRT_MEMORY_TO_STRING_ARGS_SIZE: usize =
    offset_of!(PJRT_Memory_ToString_Args, to_string_size) + size_of::<usize>();
pub const PJRT_MEMORY_ADDRESSABLE_BY_DEVICES_ARGS_SIZE: usize =
    offset_of!(PJRT_Memory_AddressableByDevices_Args, num_devices) + size_of::<usize>();

pub(crate) struct PjrtMemoryInner {
    pub(crate) device: PjrtDevice,
    pub(crate) memory: NonNull<PJRT_Memory>,
}

// SAFETY: `memory` is an immutable non-owning PJRT memory-space pointer whose
// lifetime is tied to `device`'s live `PjrtClient` lease; PJRT memory metadata
// operations are thread-safe.
unsafe impl Send for PjrtMemoryInner {}
unsafe impl Sync for PjrtMemoryInner {}

/// A cached, non-owning PJRT memory-space handle.
#[derive(Clone)]
pub struct PjrtMemory {
    pub(crate) inner: Arc<PjrtMemoryInner>,
}

impl fmt::Debug for PjrtMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtMemory")
            .field("memory", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl PjrtMemory {
    pub fn as_ptr(&self) -> *mut PJRT_Memory {
        self.inner.memory.as_ptr()
    }

    pub fn device(&self) -> PjrtDevice {
        self.inner.device.clone()
    }

    pub fn client(&self) -> PjrtClient {
        self.inner.device.client()
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn id(&self) -> Result<i32, PjrtClientError> {
        let client = self.client();
        let operation: PJRT_Memory_Id = unsafe {
            client.read_extra_slot(PJRT_MEMORY_ID_SLOT_OFFSET, PjrtClientSlot::MemoryId)
        }?;
        let mut args = PJRT_Memory_Id_Args {
            struct_size: PJRT_MEMORY_ID_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            memory: self.as_ptr(),
            id: 0,
        };
        client.call_operation(operation, &mut args, "memory_id")?;
        Ok(args.id)
    }

    pub fn kind(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.string_value(
            PJRT_MEMORY_KIND_SLOT_OFFSET,
            PjrtClientSlot::MemoryKind,
            "memory_kind",
        )
    }

    pub fn debug_string(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.string_value(
            PJRT_MEMORY_DEBUG_STRING_SLOT_OFFSET,
            PjrtClientSlot::MemoryDebugString,
            "memory_debug_string",
        )
    }

    pub fn to_string(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.string_value(
            PJRT_MEMORY_TO_STRING_SLOT_OFFSET,
            PjrtClientSlot::MemoryToString,
            "memory_to_string",
        )
    }

    pub fn addressable_devices(&self) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        let client = self.client();
        let operation: PJRT_Memory_AddressableByDevices = unsafe {
            client.read_extra_slot(
                PJRT_MEMORY_ADDRESSABLE_DEVICES_SLOT_OFFSET,
                PjrtClientSlot::MemoryAddressableByDevices,
            )
        }?;
        let mut args = PJRT_Memory_AddressableByDevices_Args {
            struct_size: PJRT_MEMORY_ADDRESSABLE_BY_DEVICES_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            memory: self.as_ptr(),
            devices: ptr::null(),
            num_devices: 0,
        };
        client.call_operation(operation, &mut args, "memory_addressable_by_devices")?;
        client.device_handles_from_raw(
            args.devices,
            args.num_devices,
            "memory_addressable_by_devices",
        )
    }

    fn string_value(
        &self,
        offset: usize,
        slot: PjrtClientSlot,
        operation_name: &'static str,
    ) -> Result<Vec<u8>, PjrtClientError> {
        let client = self.client();
        let (pointer, size) = match slot {
            PjrtClientSlot::MemoryKind => {
                let operation: PJRT_Memory_Kind = unsafe { client.read_extra_slot(offset, slot) }?;
                let mut args = PJRT_Memory_Kind_Args {
                    struct_size: PJRT_MEMORY_KIND_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    memory: self.as_ptr(),
                    kind: ptr::null(),
                    kind_size: 0,
                };
                client.call_operation(operation, &mut args, operation_name)?;
                (args.kind, args.kind_size)
            }
            PjrtClientSlot::MemoryDebugString => {
                let operation: PJRT_Memory_DebugString =
                    unsafe { client.read_extra_slot(offset, slot) }?;
                let mut args = PJRT_Memory_DebugString_Args {
                    struct_size: PJRT_MEMORY_DEBUG_STRING_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    memory: self.as_ptr(),
                    debug_string: ptr::null(),
                    debug_string_size: 0,
                };
                client.call_operation(operation, &mut args, operation_name)?;
                (args.debug_string, args.debug_string_size)
            }
            PjrtClientSlot::MemoryToString => {
                let operation: PJRT_Memory_ToString =
                    unsafe { client.read_extra_slot(offset, slot) }?;
                let mut args = PJRT_Memory_ToString_Args {
                    struct_size: PJRT_MEMORY_TO_STRING_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    memory: self.as_ptr(),
                    to_string: ptr::null(),
                    to_string_size: 0,
                };
                client.call_operation(operation, &mut args, operation_name)?;
                (args.to_string, args.to_string_size)
            }
            _ => unreachable!("non-string memory slot"),
        };
        crate::pjrt_client::copy_bytes(pointer, size, operation_name)
    }
}
