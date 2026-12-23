use super::*;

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
    pub(super) create: PJRT_Client_Create,
    pub(super) destroy: PJRT_Client_Destroy,
    pub(super) platform_name: PJRT_Client_PlatformName,
    pub(super) process_index: PJRT_Client_ProcessIndex,
    pub(super) platform_version: PJRT_Client_PlatformVersion,
    pub(super) devices: PJRT_Client_Devices,
    pub(super) addressable_devices: PJRT_Client_AddressableDevices,
    pub(super) lookup_device: PJRT_Client_LookupDevice,
    pub(super) lookup_addressable_device: PJRT_Client_LookupAddressableDevice,
    pub(super) description_id: PJRT_DeviceDescription_Id,
    pub(super) description_process_index: PJRT_DeviceDescription_ProcessIndex,
    pub(super) description_kind: PJRT_DeviceDescription_Kind,
    pub(super) description_debug_string: PJRT_DeviceDescription_DebugString,
    pub(super) description_to_string: PJRT_DeviceDescription_ToString,
    pub(super) device_get_description: PJRT_Device_GetDescription,
    pub(super) device_is_addressable: PJRT_Device_IsAddressable,
    pub(super) device_local_hardware_id: PJRT_Device_LocalHardwareId,
    pub(super) errors: crate::pjrt_error::PjrtErrorApi<'api, 'owner>,
    _owner: PhantomData<&'api PjrtApi<'owner>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtClientApi<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtClientApi").finish_non_exhaustive()
    }
}
