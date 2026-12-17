//! Direct PJRT client creation, ownership, and bounded device operations.
//!
//! This module binds the pinned client/device prefix through local hardware
//! IDs. It does not select a backend or reproduce the native plugin registry.

use core::ffi::{c_char, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};
use core::ptr::{self, NonNull};
use std::alloc::{Layout, alloc, dealloc};
use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::{Rc, Weak};
use std::sync::Arc;

use crate::pjrt_c_api::{PJRT_API_PREFIX_SIZE, PJRT_Api};
use crate::pjrt_error::{
    NativePjrtError, NativePjrtErrorCode, PJRT_Error, PJRT_Extension_Base, PjrtErrorApiError,
    PjrtErrorConversionError, PjrtKnownErrorCode, error_api,
};
use crate::pjrt_loader::PjrtApi;
use crate::pjrt_memory::{
    PJRT_Device_AddressableMemories_Args, PJRT_Device_DefaultMemory_Args, PJRT_Memory, PjrtMemory,
    PjrtMemoryInner,
};
use crate::pjrt_plugin::{
    PJRT_NAMED_VALUE_SIZE, PJRT_NamedValue, PJRT_NamedValue_Union, PjrtNamedValueInput,
    PjrtNamedValueValue,
};

/// Opaque native client object.
#[repr(C)]
pub struct PJRT_Client {
    _private: [u8; 0],
}

/// Opaque native device and device-description objects.  Both are owned by
/// the client and must never be destroyed by this adapter.
#[repr(C)]
pub struct PJRT_Device {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PJRT_DeviceDescription {
    _private: [u8; 0],
}

/// Callback error factory supplied by the native client.
#[allow(non_camel_case_types)]
pub type PJRT_CallbackError = unsafe extern "C" fn(i32, *const c_char, usize) -> *mut PJRT_Error;

/// Native key-value get value deleter ABI.
#[allow(non_camel_case_types)]
pub type PJRT_KeyValueGetCallback_ValueDeleter = unsafe extern "C" fn(*mut c_char);

/// Native key-value try-get value deleter ABI.
#[allow(non_camel_case_types)]
pub type PJRT_KeyValueTryGetCallback_ValueDeleter = unsafe extern "C" fn(*mut c_char);

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_KeyValueGetCallback_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub key: *const c_char,
    pub key_size: usize,
    pub timeout_in_ms: i32,
    pub callback_error: *mut PJRT_CallbackError,
    pub user_arg: *mut c_void,
    pub value: *mut c_char,
    pub value_size: usize,
    pub value_deleter_callback: Option<PJRT_KeyValueGetCallback_ValueDeleter>,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_KeyValueTryGetCallback_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub key: *const c_char,
    pub key_size: usize,
    pub callback_error: *mut PJRT_CallbackError,
    pub user_arg: *mut c_void,
    pub value: *mut c_char,
    pub value_size: usize,
    pub value_deleter_callback: Option<PJRT_KeyValueTryGetCallback_ValueDeleter>,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_KeyValuePutCallback_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub key: *const c_char,
    pub key_size: usize,
    pub value: *const c_char,
    pub value_size: usize,
    pub callback_error: *mut PJRT_CallbackError,
    pub user_arg: *mut c_void,
}

#[allow(non_camel_case_types)]
pub type PJRT_KeyValueGetCallback =
    unsafe extern "C" fn(*mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
pub type PJRT_KeyValueTryGetCallback =
    unsafe extern "C" fn(*mut PJRT_KeyValueTryGetCallback_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
pub type PJRT_KeyValuePutCallback =
    unsafe extern "C" fn(*mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error;

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub create_options: *const PJRT_NamedValue,
    pub num_options: usize,
    pub kv_get_callback: Option<PJRT_KeyValueGetCallback>,
    pub kv_get_user_arg: *mut c_void,
    pub kv_put_callback: Option<PJRT_KeyValuePutCallback>,
    pub kv_put_user_arg: *mut c_void,
    pub client: *mut PJRT_Client,
    pub kv_try_get_callback: Option<PJRT_KeyValueTryGetCallback>,
    pub kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
}

macro_rules! client_string_args {
    ($name:ident, $field:ident, $size:ident) => {
        #[repr(C)]
        #[derive(Debug)]
        pub struct $name {
            pub struct_size: usize,
            pub extension_start: *mut PJRT_Extension_Base,
            pub client: *mut PJRT_Client,
            pub $field: *const c_char,
            pub $size: usize,
        }
    };
}

client_string_args!(
    PJRT_Client_PlatformName_Args,
    platform_name,
    platform_name_size
);
client_string_args!(
    PJRT_Client_PlatformVersion_Args,
    platform_version,
    platform_version_size
);

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_ProcessIndex_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub process_index: i32,
}
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_Devices_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub devices: *const *mut PJRT_Device,
    pub num_devices: usize,
}
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_AddressableDevices_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub addressable_devices: *const *mut PJRT_Device,
    pub num_addressable_devices: usize,
}
macro_rules! client_lookup_args {
    ($name:ident, $input:ident, $output:ident) => {
        #[repr(C)]
        #[derive(Debug)]
        pub struct $name {
            pub struct_size: usize,
            pub extension_start: *mut PJRT_Extension_Base,
            pub client: *mut PJRT_Client,
            pub $input: i32,
            pub $output: *mut PJRT_Device,
        }
    };
}
client_lookup_args!(PJRT_Client_LookupDevice_Args, id, device);
client_lookup_args!(
    PJRT_Client_LookupAddressableDevice_Args,
    local_hardware_id,
    addressable_device
);

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_DeviceDescription_Id_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device_description: *mut PJRT_DeviceDescription,
    pub id: i32,
}
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_DeviceDescription_ProcessIndex_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device_description: *mut PJRT_DeviceDescription,
    pub process_index: i32,
}
macro_rules! description_string_args {
    ($name:ident, $field:ident, $size:ident) => {
        #[repr(C)]
        #[derive(Debug)]
        pub struct $name {
            pub struct_size: usize,
            pub extension_start: *mut PJRT_Extension_Base,
            pub device_description: *mut PJRT_DeviceDescription,
            pub $field: *const c_char,
            pub $size: usize,
        }
    };
}
description_string_args!(
    PJRT_DeviceDescription_Kind_Args,
    device_kind,
    device_kind_size
);
description_string_args!(
    PJRT_DeviceDescription_DebugString_Args,
    debug_string,
    debug_string_size
);
description_string_args!(
    PJRT_DeviceDescription_ToString_Args,
    to_string,
    to_string_size
);

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Device_GetDescription_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub device_description: *mut PJRT_DeviceDescription,
}
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Device_IsAddressable_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub is_addressable: bool,
}
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Device_LocalHardwareId_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub local_hardware_id: i32,
}

#[allow(non_camel_case_types)]
pub type PJRT_Device_AddressableMemories =
    unsafe extern "C" fn(*mut PJRT_Device_AddressableMemories_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
pub type PJRT_Device_DefaultMemory =
    unsafe extern "C" fn(*mut PJRT_Device_DefaultMemory_Args) -> *mut PJRT_Error;

#[allow(non_camel_case_types)]
pub type PJRT_Client_Create = unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
pub type PJRT_Client_Destroy =
    unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error;

macro_rules! operation_type {
    ($name:ident, $args:ty) => {
        #[allow(non_camel_case_types)]
        pub type $name = unsafe extern "C" fn(*mut $args) -> *mut PJRT_Error;
    };
}
operation_type!(PJRT_Client_PlatformName, PJRT_Client_PlatformName_Args);
operation_type!(PJRT_Client_ProcessIndex, PJRT_Client_ProcessIndex_Args);
operation_type!(
    PJRT_Client_PlatformVersion,
    PJRT_Client_PlatformVersion_Args
);
operation_type!(PJRT_Client_Devices, PJRT_Client_Devices_Args);
operation_type!(
    PJRT_Client_AddressableDevices,
    PJRT_Client_AddressableDevices_Args
);
operation_type!(PJRT_Client_LookupDevice, PJRT_Client_LookupDevice_Args);
operation_type!(
    PJRT_Client_LookupAddressableDevice,
    PJRT_Client_LookupAddressableDevice_Args
);
operation_type!(PJRT_DeviceDescription_Id, PJRT_DeviceDescription_Id_Args);
operation_type!(
    PJRT_DeviceDescription_ProcessIndex,
    PJRT_DeviceDescription_ProcessIndex_Args
);
operation_type!(
    PJRT_DeviceDescription_Kind,
    PJRT_DeviceDescription_Kind_Args
);
operation_type!(
    PJRT_DeviceDescription_DebugString,
    PJRT_DeviceDescription_DebugString_Args
);
operation_type!(
    PJRT_DeviceDescription_ToString,
    PJRT_DeviceDescription_ToString_Args
);
operation_type!(PJRT_Device_GetDescription, PJRT_Device_GetDescription_Args);
operation_type!(PJRT_Device_IsAddressable, PJRT_Device_IsAddressable_Args);
operation_type!(
    PJRT_Device_LocalHardwareId,
    PJRT_Device_LocalHardwareId_Args
);

pub const PJRT_KEY_VALUE_GET_ARGS_SIZE: usize =
    offset_of!(PJRT_KeyValueGetCallback_Args, value_deleter_callback)
        + size_of::<Option<PJRT_KeyValueGetCallback_ValueDeleter>>();
pub const PJRT_KEY_VALUE_TRY_GET_ARGS_SIZE: usize =
    offset_of!(PJRT_KeyValueTryGetCallback_Args, value_deleter_callback)
        + size_of::<Option<PJRT_KeyValueTryGetCallback_ValueDeleter>>();
pub const PJRT_KEY_VALUE_PUT_ARGS_SIZE: usize =
    offset_of!(PJRT_KeyValuePutCallback_Args, user_arg) + size_of::<*mut c_void>();
pub const PJRT_CLIENT_CREATE_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_Create_Args, kv_try_get_user_arg) + size_of::<*mut c_void>();
pub const PJRT_CLIENT_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_Destroy_Args, client) + size_of::<*mut PJRT_Client>();
pub const PJRT_CLIENT_PLATFORM_NAME_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_PlatformName_Args, platform_name_size) + size_of::<usize>();
pub const PJRT_CLIENT_PROCESS_INDEX_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_ProcessIndex_Args, process_index) + size_of::<i32>();
pub const PJRT_CLIENT_PLATFORM_VERSION_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_PlatformVersion_Args, platform_version_size) + size_of::<usize>();
pub const PJRT_CLIENT_DEVICES_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_Devices_Args, num_devices) + size_of::<usize>();
pub const PJRT_CLIENT_ADDRESSABLE_DEVICES_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_AddressableDevices_Args, num_addressable_devices) + size_of::<usize>();
pub const PJRT_CLIENT_LOOKUP_DEVICE_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_LookupDevice_Args, device) + size_of::<*mut PJRT_Device>();
pub const PJRT_CLIENT_LOOKUP_ADDRESSABLE_DEVICE_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_LookupAddressableDevice_Args, addressable_device)
        + size_of::<*mut PJRT_Device>();
pub const PJRT_DEVICE_DESCRIPTION_ID_ARGS_SIZE: usize =
    offset_of!(PJRT_DeviceDescription_Id_Args, id) + size_of::<i32>();
pub const PJRT_DEVICE_DESCRIPTION_PROCESS_INDEX_ARGS_SIZE: usize =
    offset_of!(PJRT_DeviceDescription_ProcessIndex_Args, process_index) + size_of::<i32>();
pub const PJRT_DEVICE_DESCRIPTION_KIND_ARGS_SIZE: usize =
    offset_of!(PJRT_DeviceDescription_Kind_Args, device_kind_size) + size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_DEBUG_STRING_ARGS_SIZE: usize =
    offset_of!(PJRT_DeviceDescription_DebugString_Args, debug_string_size) + size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_TO_STRING_ARGS_SIZE: usize =
    offset_of!(PJRT_DeviceDescription_ToString_Args, to_string_size) + size_of::<usize>();
pub const PJRT_DEVICE_GET_DESCRIPTION_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_GetDescription_Args, device_description)
        + size_of::<*mut PJRT_DeviceDescription>();
pub const PJRT_DEVICE_IS_ADDRESSABLE_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_IsAddressable_Args, is_addressable) + size_of::<bool>();
pub const PJRT_DEVICE_LOCAL_HARDWARE_ID_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_LocalHardwareId_Args, local_hardware_id) + size_of::<i32>();
pub const PJRT_DEVICE_ADDRESSABLE_MEMORIES_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_AddressableMemories_Args, num_memories) + size_of::<usize>();
pub const PJRT_DEVICE_DEFAULT_MEMORY_ARGS_SIZE: usize =
    offset_of!(PJRT_Device_DefaultMemory_Args, memory) + size_of::<*mut PJRT_Memory>();

pub const PJRT_CLIENT_CREATE_SLOT_OFFSET: usize = PJRT_API_PREFIX_SIZE + 10 * size_of::<usize>();
pub const PJRT_CLIENT_DESTROY_SLOT_OFFSET: usize =
    PJRT_CLIENT_CREATE_SLOT_OFFSET + size_of::<PJRT_Client_Create>();
pub const PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET: usize =
    PJRT_CLIENT_DESTROY_SLOT_OFFSET + size_of::<PJRT_Client_Destroy>();
pub const PJRT_CLIENT_PROCESS_INDEX_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + size_of::<usize>();
pub const PJRT_CLIENT_PLATFORM_VERSION_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 2 * size_of::<usize>();
pub const PJRT_CLIENT_DEVICES_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 3 * size_of::<usize>();
pub const PJRT_CLIENT_ADDRESSABLE_DEVICES_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 4 * size_of::<usize>();
pub const PJRT_CLIENT_LOOKUP_DEVICE_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 5 * size_of::<usize>();
pub const PJRT_CLIENT_LOOKUP_ADDRESSABLE_DEVICE_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 6 * size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_ID_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 11 * size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_PROCESS_INDEX_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 12 * size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_KIND_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 14 * size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_DEBUG_STRING_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 15 * size_of::<usize>();
pub const PJRT_DEVICE_DESCRIPTION_TO_STRING_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 16 * size_of::<usize>();
pub const PJRT_DEVICE_GET_DESCRIPTION_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 17 * size_of::<usize>();
pub const PJRT_DEVICE_IS_ADDRESSABLE_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 18 * size_of::<usize>();
pub const PJRT_DEVICE_LOCAL_HARDWARE_ID_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 19 * size_of::<usize>();
pub const PJRT_DEVICE_ADDRESSABLE_MEMORIES_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 20 * size_of::<usize>();
pub const PJRT_DEVICE_DEFAULT_MEMORY_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 21 * size_of::<usize>();

pub const PJRT_MEMORY_ID_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 23 * size_of::<usize>();
pub const PJRT_MEMORY_KIND_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 24 * size_of::<usize>();
pub const PJRT_MEMORY_DEBUG_STRING_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 25 * size_of::<usize>();
pub const PJRT_MEMORY_TO_STRING_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 26 * size_of::<usize>();
pub const PJRT_MEMORY_ADDRESSABLE_DEVICES_SLOT_OFFSET: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 27 * size_of::<usize>();
pub const PJRT_CLIENT_DEVICES_API_END: usize =
    PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 20 * size_of::<usize>();
/// End of the physically readable prefix required by this implementation.
pub const PJRT_CLIENT_API_END: usize = PJRT_CLIENT_DEVICES_API_END;

const _: () = assert!(PJRT_NAMED_VALUE_SIZE == 56);
const _: () = assert!(PJRT_CLIENT_CREATE_ARGS_SIZE == 88);
const _: () = assert!(PJRT_CLIENT_DESTROY_ARGS_SIZE == 24);
const _: () = assert!(PJRT_CLIENT_DEVICES_API_END == 296);

/// A callback-provider failure copied into the native callback error factory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjrtKeyValueError {
    code: i32,
    message: Vec<u8>,
}

impl PjrtKeyValueError {
    /// Construct a provider failure. PJRT code zero denotes success and the
    /// pinned callback enum has no values outside 0 through 16; invalid input
    /// is rejected before it can reach the foreign callback factory.
    pub fn new(
        code: i32,
        message: impl Into<Vec<u8>>,
    ) -> Result<Self, PjrtKeyValueErrorConstructionError> {
        let message = message.into();
        if !(1..=16).contains(&code) {
            return Err(if code == 0 {
                PjrtKeyValueErrorConstructionError::SuccessCode { message }
            } else {
                PjrtKeyValueErrorConstructionError::InvalidCode { code, message }
            });
        }
        Ok(Self { code, message })
    }

    pub fn code(&self) -> i32 {
        self.code
    }

    pub fn message(&self) -> &[u8] {
        &self.message
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtKeyValueErrorConstructionError {
    SuccessCode { message: Vec<u8> },
    InvalidCode { code: i32, message: Vec<u8> },
}

impl fmt::Display for PjrtKeyValueErrorConstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SuccessCode { .. } => {
                f.write_str("PJRT key-value provider error code 0 is success")
            }
            Self::InvalidCode { code, .. } => {
                write!(
                    f,
                    "PJRT key-value provider error code {code} is outside 1..=16"
                )
            }
        }
    }
}

impl PjrtKeyValueErrorConstructionError {
    pub fn code(&self) -> i32 {
        match self {
            Self::SuccessCode { .. } => 0,
            Self::InvalidCode { code, .. } => *code,
        }
    }

    pub fn message(&self) -> &[u8] {
        match self {
            Self::SuccessCode { message } => message,
            Self::InvalidCode { message, .. } => message,
        }
    }

    pub fn invalid_code(&self) -> Option<i32> {
        match self {
            Self::SuccessCode { .. } => None,
            Self::InvalidCode { code, .. } => Some(*code),
        }
    }
}

impl std::error::Error for PjrtKeyValueErrorConstructionError {}

/// Thread-safe key-value provider retained through native client destruction.
pub trait PjrtKeyValueStore: Send + Sync {
    fn get(&self, key: &[u8], timeout_in_ms: i32) -> Result<Vec<u8>, PjrtKeyValueError>;
    fn try_get(&self, key: &[u8]) -> Result<Vec<u8>, PjrtKeyValueError>;
    fn put(&self, key: &[u8], value: &[u8]) -> Result<(), PjrtKeyValueError>;
}

/// Failure while encoding input options or binding/executing the client call.
#[derive(Debug)]
pub enum PjrtClientError {
    Api(PjrtClientApiError),
    Options(PjrtNamedValueEncodeError),
    ErrorConversion(PjrtErrorConversionError),
    Native(Box<NativePjrtError>),
    NullClient,
    InvalidOutput {
        operation: &'static str,
        detail: &'static str,
    },
}

impl fmt::Display for PjrtClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::Options(error) => error.fmt(f),
            Self::ErrorConversion(error) => error.fmt(f),
            Self::Native(error) => error.fmt(f),
            Self::NullClient => {
                f.write_str("PJRT_Client_Create returned success with a null client")
            }
            Self::InvalidOutput { operation, detail } => {
                write!(f, "PJRT {operation} returned malformed output: {detail}")
            }
        }
    }
}

impl std::error::Error for PjrtClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::Options(error) => Some(error),
            Self::ErrorConversion(error) => Some(error),
            Self::Native(error) => Some(error),
            Self::NullClient => None,
            Self::InvalidOutput { .. } => None,
        }
    }
}

impl From<PjrtClientApiError> for PjrtClientError {
    fn from(error: PjrtClientApiError) -> Self {
        Self::Api(error)
    }
}
impl From<PjrtErrorApiError> for PjrtClientError {
    fn from(error: PjrtErrorApiError) -> Self {
        Self::Api(PjrtClientApiError::ErrorApi(error))
    }
}
impl From<PjrtNamedValueEncodeError> for PjrtClientError {
    fn from(error: PjrtNamedValueEncodeError) -> Self {
        Self::Options(error)
    }
}
impl From<PjrtErrorConversionError> for PjrtClientError {
    fn from(error: PjrtErrorConversionError) -> Self {
        Self::ErrorConversion(error)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PjrtClientSlot {
    Create,
    Destroy,
    PlatformName,
    ProcessIndex,
    PlatformVersion,
    Devices,
    AddressableDevices,
    LookupDevice,
    LookupAddressableDevice,
    DeviceDescriptionId,
    DeviceDescriptionProcessIndex,
    DeviceDescriptionKind,
    DeviceDescriptionDebugString,
    DeviceDescriptionToString,
    DeviceGetDescription,
    DeviceIsAddressable,
    DeviceLocalHardwareId,
    DeviceAddressableMemories,
    DeviceDefaultMemory,
    MemoryId,
    MemoryKind,
    MemoryDebugString,
    MemoryToString,
    MemoryAddressableByDevices,
    BufferFromHostBuffer,
    Compile,
    ExecutableDestroy,
    ExecutableNumReplicas,
    ExecutableNumPartitions,
    ExecutableNumOutputs,
    ExecutableOutputElementTypes,
    ExecutableOutputDimensions,
    ExecutableSerialize,
    ExecutableDeserializeAndLoad,
    LoadedExecutableDestroy,
    LoadedExecutableGetExecutable,
    LoadedExecutableAddressableDevices,
    LoadedExecutableExecute,
}

impl fmt::Display for PjrtClientSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Create => "PJRT_Client_Create",
            Self::Destroy => "PJRT_Client_Destroy",
            Self::PlatformName => "PJRT_Client_PlatformName",
            Self::ProcessIndex => "PJRT_Client_ProcessIndex",
            Self::PlatformVersion => "PJRT_Client_PlatformVersion",
            Self::Devices => "PJRT_Client_Devices",
            Self::AddressableDevices => "PJRT_Client_AddressableDevices",
            Self::LookupDevice => "PJRT_Client_LookupDevice",
            Self::LookupAddressableDevice => "PJRT_Client_LookupAddressableDevice",
            Self::DeviceDescriptionId => "PJRT_DeviceDescription_Id",
            Self::DeviceDescriptionProcessIndex => "PJRT_DeviceDescription_ProcessIndex",
            Self::DeviceDescriptionKind => "PJRT_DeviceDescription_Kind",
            Self::DeviceDescriptionDebugString => "PJRT_DeviceDescription_DebugString",
            Self::DeviceDescriptionToString => "PJRT_DeviceDescription_ToString",
            Self::DeviceGetDescription => "PJRT_Device_GetDescription",
            Self::DeviceIsAddressable => "PJRT_Device_IsAddressable",
            Self::DeviceLocalHardwareId => "PJRT_Device_LocalHardwareId",
            Self::DeviceAddressableMemories => "PJRT_Device_AddressableMemories",
            Self::DeviceDefaultMemory => "PJRT_Device_DefaultMemory",
            Self::MemoryId => "PJRT_Memory_Id",
            Self::MemoryKind => "PJRT_Memory_Kind",
            Self::MemoryDebugString => "PJRT_Memory_DebugString",
            Self::MemoryToString => "PJRT_Memory_ToString",
            Self::MemoryAddressableByDevices => "PJRT_Memory_AddressableByDevices",
            Self::BufferFromHostBuffer => "PJRT_Client_BufferFromHostBuffer",
            Self::Compile => "PJRT_Client_Compile",
            Self::ExecutableDestroy => "PJRT_Executable_Destroy",
            Self::ExecutableNumReplicas => "PJRT_Executable_NumReplicas",
            Self::ExecutableNumPartitions => "PJRT_Executable_NumPartitions",
            Self::ExecutableNumOutputs => "PJRT_Executable_NumOutputs",
            Self::ExecutableOutputElementTypes => "PJRT_Executable_OutputElementTypes",
            Self::ExecutableOutputDimensions => "PJRT_Executable_OutputDimensions",
            Self::ExecutableSerialize => "PJRT_Executable_Serialize",
            Self::ExecutableDeserializeAndLoad => "PJRT_Executable_DeserializeAndLoad",
            Self::LoadedExecutableDestroy => "PJRT_LoadedExecutable_Destroy",
            Self::LoadedExecutableGetExecutable => "PJRT_LoadedExecutable_GetExecutable",
            Self::LoadedExecutableAddressableDevices => "PJRT_LoadedExecutable_AddressableDevices",
            Self::LoadedExecutableExecute => "PJRT_LoadedExecutable_Execute",
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtClientApiError {
    MisalignedApiPointer {
        address: usize,
        alignment: usize,
    },
    SlotNotCovered {
        slot: PjrtClientSlot,
        reported: usize,
        required: usize,
    },
    NullFunctionPointer {
        slot: PjrtClientSlot,
    },
    ErrorApi(PjrtErrorApiError),
}

impl fmt::Display for PjrtClientApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MisalignedApiPointer { address, alignment } => write!(
                f,
                "PJRT API pointer 0x{address:x} is not aligned to {alignment} bytes"
            ),
            Self::SlotNotCovered {
                slot,
                reported,
                required,
            } => write!(
                f,
                "PJRT API struct_size {reported} does not cover {slot} (requires {required})"
            ),
            Self::NullFunctionPointer { slot } => write!(f, "{slot} function pointer is null"),
            Self::ErrorApi(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for PjrtClientApiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ErrorApi(error) => Some(error),
            _ => None,
        }
    }
}
impl From<PjrtErrorApiError> for PjrtClientApiError {
    fn from(error: PjrtErrorApiError) -> Self {
        Self::ErrorApi(error)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtNamedValueEncodeError {
    Allocation { context: &'static str },
}
impl fmt::Display for PjrtNamedValueEncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allocation { context } => write!(f, "failed to allocate PJRT option {context}"),
        }
    }
}
impl std::error::Error for PjrtNamedValueEncodeError {}

/// Bind the error, create, and destroy slots. The caller must provide the
/// stronger physical-readability and exact-C-signature contract documented on
/// [`PjrtClient`].
///
/// ```compile_fail
/// # use jaxlib::pjrt_client::client_api;
/// # use jaxlib::pjrt_loader::PjrtApiLoader;
/// let mut loader = unsafe { PjrtApiLoader::load("plugin.dll") }.unwrap();
/// let api = loader.api().unwrap();
/// let bound = unsafe { client_api(&api) }.unwrap();
/// let _ = loader.close();
/// let _ = bound;
/// ```
///
/// # Safety
///
/// `api` must point to a trusted pinned PJRT table physically readable through
/// [`PJRT_CLIENT_API_END`], and the create/destroy/error slots must contain
/// exact non-unwinding C function pointers for the returned view's lifetime.
pub unsafe fn client_api<'api, 'owner>(
    api: &'api PjrtApi<'owner>,
) -> Result<PjrtClientApi<'api, 'owner>, PjrtClientApiError> {
    let pointer = api.as_ptr();
    let address = pointer as usize;
    if !address.is_multiple_of(align_of::<PJRT_Api>()) {
        return Err(PjrtClientApiError::MisalignedApiPointer {
            address,
            alignment: align_of::<PJRT_Api>(),
        });
    }
    let reported = api.metadata().reported_size;
    if reported < PJRT_CLIENT_API_END {
        return Err(PjrtClientApiError::SlotNotCovered {
            slot: PjrtClientSlot::DeviceLocalHardwareId,
            reported,
            required: PJRT_CLIENT_API_END,
        });
    }
    // SAFETY: The caller's stronger contract covers the existing error slots.
    let errors = unsafe { error_api(api) }?;
    // SAFETY: The same contract covers these two aligned function-pointer
    // slots and their exact pinned C ABIs.
    let create = unsafe {
        ptr::read(
            pointer
                .cast::<u8>()
                .add(PJRT_CLIENT_CREATE_SLOT_OFFSET)
                .cast::<Option<PJRT_Client_Create>>(),
        )
    }
    .ok_or(PjrtClientApiError::NullFunctionPointer {
        slot: PjrtClientSlot::Create,
    })?;
    // SAFETY: See the create-slot read above.
    let destroy = unsafe {
        ptr::read(
            pointer
                .cast::<u8>()
                .add(PJRT_CLIENT_DESTROY_SLOT_OFFSET)
                .cast::<Option<PJRT_Client_Destroy>>(),
        )
    }
    .ok_or(PjrtClientApiError::NullFunctionPointer {
        slot: PjrtClientSlot::Destroy,
    })?;
    macro_rules! read_slot {
        ($ty:ty, $offset:expr, $slot:expr) => {
            unsafe { ptr::read(pointer.cast::<u8>().add($offset).cast::<Option<$ty>>()) }
                .ok_or(PjrtClientApiError::NullFunctionPointer { slot: $slot })?
        };
    }
    let platform_name = read_slot!(
        PJRT_Client_PlatformName,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET,
        PjrtClientSlot::PlatformName
    );
    let process_index = read_slot!(
        PJRT_Client_ProcessIndex,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + size_of::<usize>(),
        PjrtClientSlot::ProcessIndex
    );
    let platform_version = read_slot!(
        PJRT_Client_PlatformVersion,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 2 * size_of::<usize>(),
        PjrtClientSlot::PlatformVersion
    );
    let devices = read_slot!(
        PJRT_Client_Devices,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 3 * size_of::<usize>(),
        PjrtClientSlot::Devices
    );
    let addressable_devices = read_slot!(
        PJRT_Client_AddressableDevices,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 4 * size_of::<usize>(),
        PjrtClientSlot::AddressableDevices
    );
    let lookup_device = read_slot!(
        PJRT_Client_LookupDevice,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 5 * size_of::<usize>(),
        PjrtClientSlot::LookupDevice
    );
    let lookup_addressable_device = read_slot!(
        PJRT_Client_LookupAddressableDevice,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 6 * size_of::<usize>(),
        PjrtClientSlot::LookupAddressableDevice
    );
    let description_id = read_slot!(
        PJRT_DeviceDescription_Id,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 11 * size_of::<usize>(),
        PjrtClientSlot::DeviceDescriptionId
    );
    let description_process_index = read_slot!(
        PJRT_DeviceDescription_ProcessIndex,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 12 * size_of::<usize>(),
        PjrtClientSlot::DeviceDescriptionProcessIndex
    );
    let description_kind = read_slot!(
        PJRT_DeviceDescription_Kind,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 14 * size_of::<usize>(),
        PjrtClientSlot::DeviceDescriptionKind
    );
    let description_debug_string = read_slot!(
        PJRT_DeviceDescription_DebugString,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 15 * size_of::<usize>(),
        PjrtClientSlot::DeviceDescriptionDebugString
    );
    let description_to_string = read_slot!(
        PJRT_DeviceDescription_ToString,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 16 * size_of::<usize>(),
        PjrtClientSlot::DeviceDescriptionToString
    );
    let device_get_description = read_slot!(
        PJRT_Device_GetDescription,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 17 * size_of::<usize>(),
        PjrtClientSlot::DeviceGetDescription
    );
    let device_is_addressable = read_slot!(
        PJRT_Device_IsAddressable,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 18 * size_of::<usize>(),
        PjrtClientSlot::DeviceIsAddressable
    );
    let device_local_hardware_id = read_slot!(
        PJRT_Device_LocalHardwareId,
        PJRT_CLIENT_PLATFORM_NAME_SLOT_OFFSET + 19 * size_of::<usize>(),
        PjrtClientSlot::DeviceLocalHardwareId
    );
    Ok(PjrtClientApi {
        create,
        destroy,
        platform_name,
        process_index,
        platform_version,
        devices,
        addressable_devices,
        lookup_device,
        lookup_addressable_device,
        description_id,
        description_process_index,
        description_kind,
        description_debug_string,
        description_to_string,
        device_get_description,
        device_is_addressable,
        device_local_hardware_id,
        errors,
        _owner: PhantomData,
        _not_send_sync: PhantomData,
    })
}

pub struct PjrtClientApi<'api, 'owner> {
    create: PJRT_Client_Create,
    destroy: PJRT_Client_Destroy,
    platform_name: PJRT_Client_PlatformName,
    process_index: PJRT_Client_ProcessIndex,
    platform_version: PJRT_Client_PlatformVersion,
    devices: PJRT_Client_Devices,
    addressable_devices: PJRT_Client_AddressableDevices,
    lookup_device: PJRT_Client_LookupDevice,
    lookup_addressable_device: PJRT_Client_LookupAddressableDevice,
    description_id: PJRT_DeviceDescription_Id,
    description_process_index: PJRT_DeviceDescription_ProcessIndex,
    description_kind: PJRT_DeviceDescription_Kind,
    description_debug_string: PJRT_DeviceDescription_DebugString,
    description_to_string: PJRT_DeviceDescription_ToString,
    device_get_description: PJRT_Device_GetDescription,
    device_is_addressable: PJRT_Device_IsAddressable,
    device_local_hardware_id: PJRT_Device_LocalHardwareId,
    errors: crate::pjrt_error::PjrtErrorApi<'api, 'owner>,
    _owner: PhantomData<&'api PjrtApi<'owner>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtClientApi<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtClientApi").finish_non_exhaustive()
    }
}

/// A cheap handle to a shared native client owner. Device handles clone the
/// same owner, so dropping this handle does not invalidate them.
pub struct PjrtClient {
    inner: Rc<PjrtClientInner>,
}

struct PjrtClientInner {
    api: PjrtApi<'static>,
    destroy: PJRT_Client_Destroy,
    client: Cell<Option<NonNull<PJRT_Client>>>,
    callbacks: Option<Box<CallbackState>>,
    operations: PjrtOperations,
    devices: std::cell::RefCell<HashMap<NonNull<PJRT_Device>, Weak<PjrtDeviceInner>>>,
    _not_send_sync: PhantomData<*mut ()>,
}

#[derive(Clone, Copy)]
struct PjrtOperations {
    platform_name: PJRT_Client_PlatformName,
    process_index: PJRT_Client_ProcessIndex,
    platform_version: PJRT_Client_PlatformVersion,
    devices: PJRT_Client_Devices,
    addressable_devices: PJRT_Client_AddressableDevices,
    lookup_device: PJRT_Client_LookupDevice,
    lookup_addressable_device: PJRT_Client_LookupAddressableDevice,
    description_id: PJRT_DeviceDescription_Id,
    description_process_index: PJRT_DeviceDescription_ProcessIndex,
    description_kind: PJRT_DeviceDescription_Kind,
    description_debug_string: PJRT_DeviceDescription_DebugString,
    description_to_string: PJRT_DeviceDescription_ToString,
    device_get_description: PJRT_Device_GetDescription,
    device_is_addressable: PJRT_Device_IsAddressable,
    device_local_hardware_id: PJRT_Device_LocalHardwareId,
}

struct PjrtDeviceInner {
    client: Rc<PjrtClientInner>,
    device: NonNull<PJRT_Device>,
    memories: std::cell::RefCell<HashMap<NonNull<PJRT_Memory>, Weak<PjrtMemoryInner>>>,
}

/// A device pointer owned by its shared [`PjrtClient`] owner.
#[derive(Clone)]
pub struct PjrtDevice {
    inner: Rc<PjrtDeviceInner>,
}

impl fmt::Debug for PjrtDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtDevice")
            .field("device", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for PjrtClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtClient")
            .field("client", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl PjrtClient {
    /// Create one native client. The native error is converted before
    /// `args.client` is inspected; on error the output pointer is deliberately
    /// ignored to match `WrapClientAroundCApi`.
    ///
    /// # Safety
    ///
    /// `api` must come from a trusted pinned PJRT table physically readable
    /// through [`PJRT_CLIENT_API_END`], with callable non-unwinding callbacks.
    /// The plugin must have been initialized and must not retain option
    /// pointers after this call. Any provider must be thread-safe and must not
    /// unwind through C.
    pub unsafe fn create(
        api: &PjrtApi<'_>,
        options: &[PjrtNamedValueInput],
        provider: Option<Arc<dyn PjrtKeyValueStore>>,
    ) -> Result<Self, PjrtClientError> {
        // SAFETY: Forwarded to this function's trusted-table contract.
        let bound = unsafe { client_api(api) }?;
        // SAFETY: Same contract; the operation only uses the exact copied
        // callbacks and the caller's live loader/API view.
        unsafe { bound.create(api, options, provider) }
    }

    /// Return the opaque native client pointer for subsequent audited PJRT
    /// operations.
    pub fn as_ptr(&self) -> *mut PJRT_Client {
        self.inner
            .client
            .get()
            .map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub(crate) fn api_view(&self) -> &PjrtApi<'static> {
        &self.inner.api
    }

    pub(crate) fn clone_handle(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }

    pub(crate) fn call_operation<A>(
        &self,
        operation: unsafe extern "C" fn(*mut A) -> *mut PJRT_Error,
        args: &mut A,
        name: &'static str,
    ) -> Result<(), PjrtClientError> {
        self.inner.call(operation, args, name)
    }

    pub(crate) fn convert_operation_result(
        &self,
        raw: *mut PJRT_Error,
    ) -> Result<(), PjrtClientError> {
        self.convert_operation_status(raw).map(|_| ())
    }

    pub(crate) fn convert_operation_status(
        &self,
        raw: *mut PJRT_Error,
    ) -> Result<Option<Box<NativePjrtError>>, PjrtClientError> {
        let errors = unsafe { error_api(&self.inner.api) }.map_err(PjrtClientError::from)?;
        match unsafe { errors.convert_result(raw) }? {
            None => Ok(None),
            Some(error) => Ok(Some(Box::new(error))),
        }
    }

    pub(crate) fn device_from_raw_handle(
        &self,
        raw: *mut PJRT_Device,
        operation: &'static str,
    ) -> Result<PjrtDevice, PjrtClientError> {
        self.inner.device_from_raw(raw, operation)
    }

    pub(crate) fn device_handles_from_raw(
        &self,
        pointers: *const *mut PJRT_Device,
        count: usize,
        operation: &'static str,
    ) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        self.inner
            .device_handles_from_raw(pointers, count, operation)
    }

    /// Read an independently size-checked operation from the append-only API
    /// table without changing the client constructor's minimum prefix.
    pub(crate) unsafe fn read_extra_slot<T: Copy>(
        &self,
        offset: usize,
        slot: PjrtClientSlot,
    ) -> Result<T, PjrtClientError> {
        let reported = self.inner.api.metadata().reported_size;
        let required = offset
            .checked_add(size_of::<usize>())
            .ok_or(PjrtClientError::Api(PjrtClientApiError::SlotNotCovered {
                slot,
                reported,
                required: usize::MAX,
            }))?;
        if reported < required {
            return Err(PjrtClientError::Api(PjrtClientApiError::SlotNotCovered {
                slot,
                reported,
                required,
            }));
        }
        // SAFETY: The caller has selected a pinned, individually covered API
        // slot and supplies the exact function-pointer type for that slot.
        let value = unsafe {
            ptr::read(
                self.inner
                    .api
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<Option<T>>(),
            )
        };
        value.ok_or(PjrtClientError::Api(
            PjrtClientApiError::NullFunctionPointer { slot },
        ))
    }

    /// Relinquish this client handle. Native destruction is deferred when a
    /// device handle still retains the shared owner.
    pub fn destroy(self) {
        drop(self);
    }

    pub fn raw_platform_name(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.inner
            .client_string(self.inner.operations.platform_name, "platform_name")
    }

    pub fn platform(&self) -> Result<String, PjrtClientError> {
        let raw = self.raw_platform_name()?;
        let normalized = match raw.as_slice() {
            b"cuda" | b"rocm" | b"oneapi" => b"gpu".as_slice(),
            _ => raw.as_slice(),
        };
        String::from_utf8(normalized.to_vec()).map_err(|_| PjrtClientError::InvalidOutput {
            operation: "platform_name",
            detail: "platform name is not UTF-8",
        })
    }

    pub fn platform_version(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.inner.platform_version()
    }

    pub fn process_index(&self) -> Result<i32, PjrtClientError> {
        let mut args = PJRT_Client_ProcessIndex_Args {
            struct_size: PJRT_CLIENT_PROCESS_INDEX_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            process_index: 0,
        };
        self.inner.call(
            self.inner.operations.process_index,
            &mut args,
            "process_index",
        )?;
        Ok(args.process_index)
    }

    pub fn devices(&self) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        self.inner.client_devices(ClientDevicesOp::All)
    }

    pub fn addressable_devices(&self) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        self.inner.client_devices(ClientDevicesOp::Addressable)
    }

    pub fn lookup_device(&self, id: i32) -> Result<PjrtDevice, PjrtClientError> {
        let mut args = PJRT_Client_LookupDevice_Args {
            struct_size: PJRT_CLIENT_LOOKUP_DEVICE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            id,
            device: ptr::null_mut(),
        };
        self.inner.call(
            self.inner.operations.lookup_device,
            &mut args,
            "lookup_device",
        )?;
        self.inner.device_from_raw(args.device, "lookup_device")
    }

    pub fn lookup_addressable_device(
        &self,
        local_hardware_id: i32,
    ) -> Result<PjrtDevice, PjrtClientError> {
        let mut args = PJRT_Client_LookupAddressableDevice_Args {
            struct_size: PJRT_CLIENT_LOOKUP_ADDRESSABLE_DEVICE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            local_hardware_id,
            addressable_device: ptr::null_mut(),
        };
        self.inner.call(
            self.inner.operations.lookup_addressable_device,
            &mut args,
            "lookup_addressable_device",
        )?;
        self.inner
            .device_from_raw(args.addressable_device, "lookup_addressable_device")
    }
}

impl Drop for PjrtClientInner {
    fn drop(&mut self) {
        let Some(client) = self.client.take() else {
            return;
        };
        let mut args = PJRT_Client_Destroy_Args {
            struct_size: PJRT_CLIENT_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: client.as_ptr(),
        };
        // SAFETY: The API lease and callback state remain live for this exact
        // foreign call; the fixture/native contract forbids C unwinding.
        let raw = unsafe { (self.destroy)(&mut args) };
        // SAFETY: The error callbacks came from the same leased API table and
        // the returned error is owned by this call.
        // SAFETY: the API lease remains live for this final conversion.
        let errors =
            unsafe { error_api(&self.api) }.unwrap_or_else(|error| fatal_destroy_conversion(error));
        match unsafe { errors.convert_result(raw) } {
            Ok(None) => self.callbacks = None,
            Ok(Some(error))
                if error.code() == NativePjrtErrorCode::Known(PjrtKnownErrorCode::Ok) =>
            {
                self.callbacks = None;
            }
            Ok(Some(error)) => fatal_destroy_error(error),
            Err(error) => fatal_destroy_conversion(error),
        }
    }
}

/// Create one client through the pinned PJRT table.
///
/// # Safety
///
/// The combined safety requirements of [`client_api`] and
/// [`PjrtClient::create`] apply.
pub unsafe fn create_pjrt_client(
    api: &PjrtApi<'_>,
    options: &[PjrtNamedValueInput],
    provider: Option<Arc<dyn PjrtKeyValueStore>>,
) -> Result<PjrtClient, PjrtClientError> {
    // SAFETY: Forwarded to the caller's trusted-table/native-state contract.
    unsafe { PjrtClient::create(api, options, provider) }
}

fn fatal_destroy_error(error: NativePjrtError) -> ! {
    eprintln!("fatal PJRT_Client_Destroy error: {error}");
    std::process::abort();
}

fn fatal_destroy_conversion(error: impl fmt::Display) -> ! {
    eprintln!("fatal PJRT_Client_Destroy error conversion failure: {error}");
    std::process::abort();
}

impl<'api, 'owner> PjrtClientApi<'api, 'owner> {
    unsafe fn create(
        &self,
        api: &PjrtApi<'owner>,
        options: &[PjrtNamedValueInput],
        provider: Option<Arc<dyn PjrtKeyValueStore>>,
    ) -> Result<PjrtClient, PjrtClientError> {
        let encoded = EncodedNamedValues::new(options)?;
        let mut callbacks = provider.map(|provider| Box::new(CallbackState { provider }));
        let (get, get_arg, put, put_arg, try_get, try_get_arg) = callbacks.as_deref_mut().map_or(
            (
                None,
                ptr::null_mut(),
                None,
                ptr::null_mut(),
                None,
                ptr::null_mut(),
            ),
            |state| {
                let user_arg = state as *mut CallbackState as *mut c_void;
                (
                    Some(kv_get_callback as PJRT_KeyValueGetCallback),
                    user_arg,
                    Some(kv_put_callback as PJRT_KeyValuePutCallback),
                    user_arg,
                    Some(kv_try_get_callback as PJRT_KeyValueTryGetCallback),
                    user_arg,
                )
            },
        );
        let mut args = PJRT_Client_Create_Args {
            struct_size: PJRT_CLIENT_CREATE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            create_options: if encoded.records.is_empty() {
                ptr::null()
            } else {
                encoded.records.as_ptr()
            },
            num_options: encoded.records.len(),
            kv_get_callback: get,
            kv_get_user_arg: get_arg,
            kv_put_callback: put,
            kv_put_user_arg: put_arg,
            client: ptr::null_mut(),
            kv_try_get_callback: try_get,
            kv_try_get_user_arg: try_get_arg,
        };
        // SAFETY: `self.create` is an audited exact PJRT C callback and all
        // records/optional fields are initialized and stable for the call.
        let raw = unsafe { (self.create)(&mut args) };
        if !raw.is_null() {
            // SAFETY: The raw error belongs to this exact API table. Do not
            // inspect `args.client` on this branch.
            return match unsafe { self.errors.convert_result(raw) }? {
                Some(error) => Err(PjrtClientError::Native(Box::new(error))),
                None => Err(PjrtClientError::ErrorConversion(
                    PjrtErrorConversionError::NullPrimaryError,
                )),
            };
        }
        let client = NonNull::new(args.client).ok_or(PjrtClientError::NullClient)?;
        let owned_api = api.owned();
        // SAFETY: `owned_api` is a leased copy of the validated table and its
        // error slots remain live for the inner owner's whole lifetime.
        let operations = PjrtOperations {
            platform_name: self.platform_name,
            process_index: self.process_index,
            platform_version: self.platform_version,
            devices: self.devices,
            addressable_devices: self.addressable_devices,
            lookup_device: self.lookup_device,
            lookup_addressable_device: self.lookup_addressable_device,
            description_id: self.description_id,
            description_process_index: self.description_process_index,
            description_kind: self.description_kind,
            description_debug_string: self.description_debug_string,
            description_to_string: self.description_to_string,
            device_get_description: self.device_get_description,
            device_is_addressable: self.device_is_addressable,
            device_local_hardware_id: self.device_local_hardware_id,
        };
        Ok(PjrtClient {
            inner: Rc::new(PjrtClientInner {
                api: owned_api,
                destroy: self.destroy,
                client: Cell::new(Some(client)),
                callbacks,
                operations,
                devices: std::cell::RefCell::new(HashMap::new()),
                _not_send_sync: PhantomData,
            }),
        })
    }
}

impl PjrtClientInner {
    fn call<A>(
        &self,
        operation: unsafe extern "C" fn(*mut A) -> *mut PJRT_Error,
        args: &mut A,
        _name: &'static str,
    ) -> Result<(), PjrtClientError> {
        // SAFETY: Each caller builds the exact pinned argument record and the
        // inner owner keeps the table and error callbacks leased.
        let raw = unsafe { operation(args) };
        // SAFETY: `raw` belongs to this operation and exact API table.
        let errors = unsafe { error_api(&self.api) }.map_err(PjrtClientError::from)?;
        match unsafe { errors.convert_result(raw) }? {
            None => Ok(()),
            Some(error) => Err(PjrtClientError::Native(Box::new(error))),
        }
    }

    fn client_string(
        &self,
        operation: unsafe extern "C" fn(*mut PJRT_Client_PlatformName_Args) -> *mut PJRT_Error,
        name: &'static str,
    ) -> Result<Vec<u8>, PjrtClientError> {
        let mut args = PJRT_Client_PlatformName_Args {
            struct_size: PJRT_CLIENT_PLATFORM_NAME_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.client.get().map_or(ptr::null_mut(), NonNull::as_ptr),
            platform_name: ptr::null(),
            platform_name_size: 0,
        };
        self.call(operation, &mut args, name)?;
        copy_bytes(args.platform_name, args.platform_name_size, name)
    }

    fn platform_version(&self) -> Result<Vec<u8>, PjrtClientError> {
        let mut args = PJRT_Client_PlatformVersion_Args {
            struct_size: PJRT_CLIENT_PLATFORM_VERSION_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.client.get().map_or(ptr::null_mut(), NonNull::as_ptr),
            platform_version: ptr::null(),
            platform_version_size: 0,
        };
        self.call(
            self.operations.platform_version,
            &mut args,
            "platform_version",
        )?;
        copy_bytes(
            args.platform_version,
            args.platform_version_size,
            "platform_version",
        )
    }

    fn client_devices(
        self: &Rc<Self>,
        kind: ClientDevicesOp,
    ) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        let (pointers, count, operation) = match kind {
            ClientDevicesOp::All => {
                let mut args = PJRT_Client_Devices_Args {
                    struct_size: PJRT_CLIENT_DEVICES_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    client: self.client.get().map_or(ptr::null_mut(), NonNull::as_ptr),
                    devices: ptr::null(),
                    num_devices: 0,
                };
                self.call(self.operations.devices, &mut args, "devices")?;
                (args.devices, args.num_devices, "devices")
            }
            ClientDevicesOp::Addressable => {
                let mut args = PJRT_Client_AddressableDevices_Args {
                    struct_size: PJRT_CLIENT_ADDRESSABLE_DEVICES_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    client: self.client.get().map_or(ptr::null_mut(), NonNull::as_ptr),
                    addressable_devices: ptr::null(),
                    num_addressable_devices: 0,
                };
                self.call(
                    self.operations.addressable_devices,
                    &mut args,
                    "addressable_devices",
                )?;
                (
                    args.addressable_devices,
                    args.num_addressable_devices,
                    "addressable_devices",
                )
            }
        };
        self.device_handles_from_raw(pointers, count, operation)
    }

    fn device_handles_from_raw(
        self: &Rc<Self>,
        pointers: *const *mut PJRT_Device,
        count: usize,
        operation: &'static str,
    ) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if pointers.is_null() {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "nonzero count with null array",
            });
        }
        let bytes = count
            .checked_mul(size_of::<*mut PJRT_Device>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or(PjrtClientError::InvalidOutput {
                operation,
                detail: "device array size exceeds addressable range",
            })?;
        let address = pointers as usize;
        if !address.is_multiple_of(align_of::<*mut PJRT_Device>()) {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "device array pointer is misaligned",
            });
        }
        if address.checked_add(bytes).is_none() {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "device array address range overflows",
            });
        }
        // SAFETY: The native operation succeeded and returned a non-null,
        // aligned range within the addressable limit. PJRT owns this array;
        // only its pointer values are copied into cached Rust handles.
        let pointers = unsafe { std::slice::from_raw_parts(pointers, count) };
        pointers
            .iter()
            .map(|&raw| self.device_from_raw(raw, operation))
            .collect()
    }

    fn device_from_raw(
        self: &Rc<Self>,
        raw: *mut PJRT_Device,
        operation: &'static str,
    ) -> Result<PjrtDevice, PjrtClientError> {
        let Some(device) = NonNull::new(raw) else {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "null device output",
            });
        };
        let existing = {
            let cache = self.devices.borrow();
            cache.get(&device).and_then(Weak::upgrade)
        };
        if let Some(existing) = existing {
            return Ok(PjrtDevice { inner: existing });
        }
        let inner = Rc::new(PjrtDeviceInner {
            client: Rc::clone(self),
            device,
            memories: std::cell::RefCell::new(HashMap::new()),
        });
        self.devices
            .borrow_mut()
            .insert(device, Rc::downgrade(&inner));
        Ok(PjrtDevice { inner })
    }
}

pub(crate) fn copy_bytes(
    pointer: *const c_char,
    size: usize,
    operation: &'static str,
) -> Result<Vec<u8>, PjrtClientError> {
    if size == 0 {
        return Ok(Vec::new());
    }
    if size > isize::MAX as usize {
        return Err(PjrtClientError::InvalidOutput {
            operation,
            detail: "string size exceeds addressable range",
        });
    }
    if pointer.is_null() {
        return Err(PjrtClientError::InvalidOutput {
            operation,
            detail: "nonzero size with null pointer",
        });
    }
    let _ = (pointer as usize)
        .checked_add(size)
        .ok_or(PjrtClientError::InvalidOutput {
            operation,
            detail: "string range overflow",
        })?;
    // SAFETY: PJRT promises the returned byte range remains client-owned;
    // null and arithmetic overflow are rejected above.
    Ok(unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), size) }.to_vec())
}

impl PjrtDevice {
    pub fn as_ptr(&self) -> *mut PJRT_Device {
        self.inner.device.as_ptr()
    }
    pub fn client(&self) -> PjrtClient {
        PjrtClient {
            inner: Rc::clone(&self.inner.client),
        }
    }
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    fn description(&self) -> Result<NonNull<PJRT_DeviceDescription>, PjrtClientError> {
        let mut args = PJRT_Device_GetDescription_Args {
            struct_size: PJRT_DEVICE_GET_DESCRIPTION_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            device_description: ptr::null_mut(),
        };
        self.inner.client.call(
            self.inner.client.operations.device_get_description,
            &mut args,
            "device_get_description",
        )?;
        NonNull::new(args.device_description).ok_or(PjrtClientError::InvalidOutput {
            operation: "device_get_description",
            detail: "null description output",
        })
    }
    pub fn id(&self) -> Result<i32, PjrtClientError> {
        let mut args = PJRT_DeviceDescription_Id_Args {
            struct_size: PJRT_DEVICE_DESCRIPTION_ID_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device_description: self.description()?.as_ptr(),
            id: 0,
        };
        self.inner.client.call(
            self.inner.client.operations.description_id,
            &mut args,
            "device_description_id",
        )?;
        Ok(args.id)
    }
    pub fn process_index(&self) -> Result<i32, PjrtClientError> {
        let mut args = PJRT_DeviceDescription_ProcessIndex_Args {
            struct_size: PJRT_DEVICE_DESCRIPTION_PROCESS_INDEX_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device_description: self.description()?.as_ptr(),
            process_index: 0,
        };
        self.inner.client.call(
            self.inner.client.operations.description_process_index,
            &mut args,
            "device_description_process_index",
        )?;
        Ok(args.process_index)
    }
    fn description_string(&self, kind: DescriptionString) -> Result<Vec<u8>, PjrtClientError> {
        let description = self.description()?.as_ptr();
        match kind {
            DescriptionString::Kind => {
                let mut a = PJRT_DeviceDescription_Kind_Args {
                    struct_size: PJRT_DEVICE_DESCRIPTION_KIND_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    device_description: description,
                    device_kind: ptr::null(),
                    device_kind_size: 0,
                };
                self.inner.client.call(
                    self.inner.client.operations.description_kind,
                    &mut a,
                    "device_kind",
                )?;
                copy_bytes(a.device_kind, a.device_kind_size, "device_kind")
            }
            DescriptionString::Debug => {
                let mut a = PJRT_DeviceDescription_DebugString_Args {
                    struct_size: PJRT_DEVICE_DESCRIPTION_DEBUG_STRING_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    device_description: description,
                    debug_string: ptr::null(),
                    debug_string_size: 0,
                };
                self.inner.client.call(
                    self.inner.client.operations.description_debug_string,
                    &mut a,
                    "debug_string",
                )?;
                copy_bytes(a.debug_string, a.debug_string_size, "debug_string")
            }
            DescriptionString::ToString => {
                let mut a = PJRT_DeviceDescription_ToString_Args {
                    struct_size: PJRT_DEVICE_DESCRIPTION_TO_STRING_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    device_description: description,
                    to_string: ptr::null(),
                    to_string_size: 0,
                };
                self.inner.client.call(
                    self.inner.client.operations.description_to_string,
                    &mut a,
                    "to_string",
                )?;
                copy_bytes(a.to_string, a.to_string_size, "to_string")
            }
        }
    }
    pub fn device_kind(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.description_string(DescriptionString::Kind)
    }
    pub fn debug_string(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.description_string(DescriptionString::Debug)
    }
    pub fn to_string(&self) -> Result<Vec<u8>, PjrtClientError> {
        self.description_string(DescriptionString::ToString)
    }
    pub fn platform(&self) -> Result<String, PjrtClientError> {
        self.client().platform()
    }
    pub fn is_addressable(&self) -> Result<bool, PjrtClientError> {
        let mut a = PJRT_Device_IsAddressable_Args {
            struct_size: PJRT_DEVICE_IS_ADDRESSABLE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            is_addressable: false,
        };
        self.inner.client.call(
            self.inner.client.operations.device_is_addressable,
            &mut a,
            "is_addressable",
        )?;
        Ok(a.is_addressable)
    }
    pub fn local_hardware_id(&self) -> Result<Option<i32>, PjrtClientError> {
        if !self.is_addressable()? {
            return Ok(None);
        }
        let mut a = PJRT_Device_LocalHardwareId_Args {
            struct_size: PJRT_DEVICE_LOCAL_HARDWARE_ID_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            local_hardware_id: -1,
        };
        self.inner.client.call(
            self.inner.client.operations.device_local_hardware_id,
            &mut a,
            "local_hardware_id",
        )?;
        Ok((a.local_hardware_id != -1).then_some(a.local_hardware_id))
    }

    /// Return the memory spaces addressable by this device.  PJRT owns the
    /// returned array and memory objects; Rust copies handles while retaining
    /// this device's client lease.
    pub fn addressable_memories(&self) -> Result<Vec<PjrtMemory>, PjrtClientError> {
        let client = self.client();
        let operation: PJRT_Device_AddressableMemories = unsafe {
            client.read_extra_slot(
                PJRT_DEVICE_ADDRESSABLE_MEMORIES_SLOT_OFFSET,
                PjrtClientSlot::DeviceAddressableMemories,
            )
        }?;
        let mut args = PJRT_Device_AddressableMemories_Args {
            struct_size: PJRT_DEVICE_ADDRESSABLE_MEMORIES_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            memories: ptr::null(),
            num_memories: 0,
        };
        client.call_operation(operation, &mut args, "device_addressable_memories")?;
        self.memory_handles_from_raw(
            args.memories,
            args.num_memories,
            "device_addressable_memories",
        )
    }

    /// Return this device's default memory space.
    pub fn default_memory(&self) -> Result<PjrtMemory, PjrtClientError> {
        let client = self.client();
        let operation: PJRT_Device_DefaultMemory = unsafe {
            client.read_extra_slot(
                PJRT_DEVICE_DEFAULT_MEMORY_SLOT_OFFSET,
                PjrtClientSlot::DeviceDefaultMemory,
            )
        }?;
        let mut args = PJRT_Device_DefaultMemory_Args {
            struct_size: PJRT_DEVICE_DEFAULT_MEMORY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            device: self.as_ptr(),
            memory: ptr::null_mut(),
        };
        client.call_operation(operation, &mut args, "device_default_memory")?;
        self.memory_from_raw(args.memory, "device_default_memory")
    }

    fn memory_handles_from_raw(
        &self,
        pointers: *const *mut PJRT_Memory,
        count: usize,
        operation: &'static str,
    ) -> Result<Vec<PjrtMemory>, PjrtClientError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if pointers.is_null() {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "nonzero count with null memory array",
            });
        }
        let bytes = count
            .checked_mul(size_of::<*mut PJRT_Memory>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or(PjrtClientError::InvalidOutput {
                operation,
                detail: "memory array size exceeds addressable range",
            })?;
        let address = pointers as usize;
        if !address.is_multiple_of(align_of::<*mut PJRT_Memory>()) {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "memory array pointer is misaligned",
            });
        }
        if address.checked_add(bytes).is_none() {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "memory array address range overflows",
            });
        }
        // SAFETY: The native call returned a non-null, aligned range within
        // the addressable limit; PJRT owns the array and its handle values.
        let pointers = unsafe { std::slice::from_raw_parts(pointers, count) };
        pointers
            .iter()
            .map(|&raw| self.memory_from_raw(raw, operation))
            .collect()
    }

    fn memory_from_raw(
        &self,
        raw: *mut PJRT_Memory,
        operation: &'static str,
    ) -> Result<PjrtMemory, PjrtClientError> {
        let Some(memory) = NonNull::new(raw) else {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "null memory output",
            });
        };
        if let Some(existing) = self
            .inner
            .memories
            .borrow()
            .get(&memory)
            .and_then(Weak::upgrade)
        {
            return Ok(PjrtMemory { inner: existing });
        }
        let inner = Rc::new(PjrtMemoryInner {
            device: self.clone(),
            memory,
        });
        self.inner
            .memories
            .borrow_mut()
            .insert(memory, Rc::downgrade(&inner));
        Ok(PjrtMemory { inner })
    }
}

enum DescriptionString {
    Kind,
    Debug,
    ToString,
}
enum ClientDevicesOp {
    All,
    Addressable,
}

struct CallbackState {
    provider: Arc<dyn PjrtKeyValueStore>,
}

fn callback_error(
    callback_error: *mut PJRT_CallbackError,
    code: i32,
    message: &[u8],
) -> *mut PJRT_Error {
    if callback_error.is_null() {
        fatal_callback_failure("native callback-error pointer is null");
    }
    // SAFETY: Native callback args provide a live pointer to a function
    // pointer for the duration of this callback. Reading it as Option first
    // makes a malformed null function pointer non-UB.
    let callback = unsafe { ptr::read(callback_error.cast::<Option<PJRT_CallbackError>>()) };
    let Some(callback) = callback else {
        fatal_callback_failure("native callback-error function pointer is null");
    };
    // SAFETY: The native callback-error ABI copies the message during this
    // call; the provider bytes remain live until it returns.
    let error = unsafe { callback(code, message.as_ptr().cast(), message.len()) };
    if error.is_null() {
        fatal_callback_failure("native callback-error factory returned null");
    }
    error
}

fn fatal_callback_failure(reason: &str) -> ! {
    eprintln!("fatal PJRT key-value callback failure: {reason}");
    std::process::abort();
}

unsafe extern "C" fn kv_get_callback(args: *mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error {
    catch_unwind(AssertUnwindSafe(|| unsafe { kv_get_callback_inner(args) }))
        .unwrap_or_else(|_| fatal_callback_failure("PJRT KV get callback panicked"))
}

unsafe fn kv_get_callback_inner(args: *mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error {
    if args.is_null() {
        fatal_callback_failure("PJRT KV get received a null argument record");
    }
    // SAFETY: The callback contract requires a readable known prefix. Check
    // it before reading any later field.
    if unsafe { (*args).struct_size } < PJRT_KEY_VALUE_GET_ARGS_SIZE {
        fatal_callback_failure("PJRT KV get received a short argument record");
    }
    let (key, provider) =
        unsafe { callback_context((*args).key, (*args).key_size, (*args).user_arg) };
    let (key, provider) = match (key, provider) {
        (Some(key), Some(provider)) => (key, provider),
        _ => {
            return callback_error(
                unsafe { (*args).callback_error },
                3,
                b"invalid PJRT KV get arguments",
            );
        }
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        provider.get(&key, unsafe { (*args).timeout_in_ms })
    }));
    match result {
        Ok(Ok(value)) => {
            let Some(pointer) = allocate_callback_value(&value) else {
                return callback_error(
                    unsafe { (*args).callback_error },
                    8,
                    b"PJRT KV get allocation failed",
                );
            };
            unsafe {
                (*args).value = pointer;
                (*args).value_size = value.len();
                (*args).value_deleter_callback = Some(callback_value_deleter);
            }
            ptr::null_mut()
        }
        Ok(Err(error)) => callback_error(
            unsafe { (*args).callback_error },
            error.code(),
            error.message(),
        ),
        Err(_) => callback_error(
            unsafe { (*args).callback_error },
            13,
            b"PJRT KV get provider panicked",
        ),
    }
}

unsafe extern "C" fn kv_try_get_callback(
    args: *mut PJRT_KeyValueTryGetCallback_Args,
) -> *mut PJRT_Error {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        kv_try_get_callback_inner(args)
    }))
    .unwrap_or_else(|_| fatal_callback_failure("PJRT KV try-get callback panicked"))
}

unsafe fn kv_try_get_callback_inner(
    args: *mut PJRT_KeyValueTryGetCallback_Args,
) -> *mut PJRT_Error {
    if args.is_null() {
        fatal_callback_failure("PJRT KV try-get received a null argument record");
    }
    if unsafe { (*args).struct_size } < PJRT_KEY_VALUE_TRY_GET_ARGS_SIZE {
        fatal_callback_failure("PJRT KV try-get received a short argument record");
    }
    let (key, provider) =
        unsafe { callback_context((*args).key, (*args).key_size, (*args).user_arg) };
    let (key, provider) = match (key, provider) {
        (Some(key), Some(provider)) => (key, provider),
        _ => {
            return callback_error(
                unsafe { (*args).callback_error },
                3,
                b"invalid PJRT KV try-get arguments",
            );
        }
    };
    match catch_unwind(AssertUnwindSafe(|| provider.try_get(&key))) {
        Ok(Ok(value)) => {
            let Some(pointer) = allocate_callback_value(&value) else {
                return callback_error(
                    unsafe { (*args).callback_error },
                    8,
                    b"PJRT KV try-get allocation failed",
                );
            };
            unsafe {
                (*args).value = pointer;
                (*args).value_size = value.len();
                (*args).value_deleter_callback = Some(callback_value_deleter);
            }
            ptr::null_mut()
        }
        Ok(Err(error)) => callback_error(
            unsafe { (*args).callback_error },
            error.code(),
            error.message(),
        ),
        Err(_) => callback_error(
            unsafe { (*args).callback_error },
            13,
            b"PJRT KV try-get provider panicked",
        ),
    }
}

unsafe extern "C" fn kv_put_callback(args: *mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error {
    catch_unwind(AssertUnwindSafe(|| unsafe { kv_put_callback_inner(args) }))
        .unwrap_or_else(|_| fatal_callback_failure("PJRT KV put callback panicked"))
}

unsafe fn kv_put_callback_inner(args: *mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error {
    if args.is_null() {
        fatal_callback_failure("PJRT KV put received a null argument record");
    }
    if unsafe { (*args).struct_size } < PJRT_KEY_VALUE_PUT_ARGS_SIZE {
        fatal_callback_failure("PJRT KV put received a short argument record");
    }
    let (key, provider) =
        unsafe { callback_context((*args).key, (*args).key_size, (*args).user_arg) };
    let Some(provider) = provider else {
        return callback_error(
            unsafe { (*args).callback_error },
            3,
            b"invalid PJRT KV put arguments",
        );
    };
    let Some(value) = (unsafe { copy_borrowed((*args).value, (*args).value_size) }) else {
        return callback_error(
            unsafe { (*args).callback_error },
            3,
            b"invalid PJRT KV put value",
        );
    };
    let Some(key) = key else {
        return callback_error(
            unsafe { (*args).callback_error },
            3,
            b"invalid PJRT KV put key",
        );
    };
    match catch_unwind(AssertUnwindSafe(|| provider.put(&key, &value))) {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(error)) => callback_error(
            unsafe { (*args).callback_error },
            error.code(),
            error.message(),
        ),
        Err(_) => callback_error(
            unsafe { (*args).callback_error },
            13,
            b"PJRT KV put provider panicked",
        ),
    }
}

unsafe fn callback_context(
    key: *const c_char,
    key_size: usize,
    user_arg: *mut c_void,
) -> (Option<Vec<u8>>, Option<Arc<dyn PjrtKeyValueStore>>) {
    let key = unsafe { copy_borrowed(key, key_size) };
    if user_arg.is_null() {
        return (key, None);
    }
    // SAFETY: user_arg is the stable Box allocation retained by PjrtClient.
    let state = unsafe { &*(user_arg.cast::<CallbackState>()) };
    (key, Some(Arc::clone(&state.provider)))
}

unsafe fn copy_borrowed(pointer: *const c_char, length: usize) -> Option<Vec<u8>> {
    if length == 0 {
        return Some(Vec::new());
    }
    if pointer.is_null() || length > isize::MAX as usize {
        return None;
    }
    // SAFETY: Native callback contract supplies this borrowed byte range for
    // the duration of the callback.
    let source = unsafe { core::slice::from_raw_parts(pointer.cast::<u8>(), length) };
    let mut value = Vec::new();
    value.try_reserve_exact(length).ok()?;
    value.extend_from_slice(source);
    Some(value)
}

fn allocate_callback_value(value: &[u8]) -> Option<*mut c_char> {
    let header = size_of::<usize>();
    let size = header.checked_add(value.len())?;
    let layout = Layout::from_size_align(size.max(header), align_of::<usize>()).ok()?;
    // SAFETY: `layout` is valid and the null result is checked.
    let base = unsafe { alloc(layout) };
    if base.is_null() {
        return None;
    }
    // SAFETY: The allocation contains the header and requested payload.
    unsafe {
        ptr::write(base.cast::<usize>(), value.len());
        ptr::copy_nonoverlapping(value.as_ptr(), base.add(header), value.len());
    }
    Some(base.wrapping_add(header).cast())
}

unsafe extern "C" fn callback_value_deleter(value: *mut c_char) {
    if value.is_null() {
        return;
    }
    let header = size_of::<usize>();
    // SAFETY: Only pointers returned by allocate_callback_value reach this
    // deleter under the trusted callback contract.
    let base = unsafe { value.cast::<u8>().sub(header) };
    let length = unsafe { ptr::read(base.cast::<usize>()) };
    let size = match header.checked_add(length) {
        Some(size) => size,
        None => return,
    };
    let Ok(layout) = Layout::from_size_align(size.max(header), align_of::<usize>()) else {
        return;
    };
    // SAFETY: `base` and `layout` are the exact pair allocated above.
    unsafe { dealloc(base, layout) };
}

struct EncodedNamedValues {
    records: Vec<PJRT_NamedValue>,
    _names: Vec<Box<[u8]>>,
    _strings: Vec<Box<[u8]>>,
    _lists: Vec<Box<[i64]>>,
}

impl EncodedNamedValues {
    fn new(inputs: &[PjrtNamedValueInput]) -> Result<Self, PjrtNamedValueEncodeError> {
        let mut records = Vec::new();
        records
            .try_reserve_exact(inputs.len())
            .map_err(|_| PjrtNamedValueEncodeError::Allocation { context: "records" })?;
        let mut names = Vec::new();
        names
            .try_reserve_exact(inputs.len())
            .map_err(|_| PjrtNamedValueEncodeError::Allocation { context: "names" })?;
        let mut strings = Vec::new();
        let mut lists = Vec::new();
        for input in inputs {
            let name = owned_bytes(&input.name, "name")?;
            let name_ptr = name.as_ptr().cast();
            let (type_, value, value_size) = match &input.value {
                PjrtNamedValueValue::String(value) => {
                    let value = owned_bytes(value, "string")?;
                    let pointer = value.as_ptr().cast();
                    let size = value.len();
                    strings.push(value);
                    (
                        0,
                        PJRT_NamedValue_Union {
                            string_value: pointer,
                        },
                        size,
                    )
                }
                PjrtNamedValueValue::Int64(value) => (
                    1,
                    PJRT_NamedValue_Union {
                        int64_value: *value,
                    },
                    1,
                ),
                PjrtNamedValueValue::Int64List(value) => {
                    let mut copied = Vec::new();
                    copied.try_reserve_exact(value.len()).map_err(|_| {
                        PjrtNamedValueEncodeError::Allocation {
                            context: "int64 list",
                        }
                    })?;
                    copied.extend_from_slice(value);
                    let value = copied.into_boxed_slice();
                    let pointer = value.as_ptr();
                    let size = value.len();
                    lists.push(value);
                    (
                        2,
                        PJRT_NamedValue_Union {
                            int64_array_value: pointer,
                        },
                        size,
                    )
                }
                PjrtNamedValueValue::Float(value) => (
                    3,
                    PJRT_NamedValue_Union {
                        float_value: *value,
                    },
                    1,
                ),
                PjrtNamedValueValue::Bool(value) => (
                    4,
                    PJRT_NamedValue_Union {
                        bool_value_raw: u8::from(*value),
                    },
                    1,
                ),
            };
            names.push(name);
            records.push(PJRT_NamedValue {
                struct_size: PJRT_NAMED_VALUE_SIZE,
                extension_start: ptr::null_mut(),
                name: name_ptr,
                name_size: input.name.len(),
                type_,
                value,
                value_size,
            });
        }
        Ok(Self {
            records,
            _names: names,
            _strings: strings,
            _lists: lists,
        })
    }
}

fn owned_bytes(
    value: &[u8],
    context: &'static str,
) -> Result<Box<[u8]>, PjrtNamedValueEncodeError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(value.len())
        .map_err(|_| PjrtNamedValueEncodeError::Allocation { context })?;
    output.extend_from_slice(value);
    Ok(output.into_boxed_slice())
}
