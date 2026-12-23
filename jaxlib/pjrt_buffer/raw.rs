//! Raw PJRT buffer ABI declarations and slot binding.

use core::ffi::c_void;
use core::fmt;
use core::mem::{offset_of, size_of};
use core::ptr;

use crate::pjrt_c_api::PJRT_Api;
use crate::pjrt_client::PJRT_Device;
use crate::pjrt_error::PJRT_Extension_Base;
use crate::pjrt_event::PJRT_Event;
use crate::pjrt_loader::PjrtApi;

use super::PjrtBufferError;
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

/// Memory layout discriminant from the pinned PJRT C ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum PjrtBufferMemoryLayoutType {
    Tiled = 0,
    Strides = 1,
}

impl PjrtBufferMemoryLayoutType {
    pub(crate) fn from_raw(raw: i32) -> Result<Self, PjrtBufferError> {
        match raw {
            0 => Ok(Self::Tiled),
            1 => Ok(Self::Strides),
            _ => Err(PjrtBufferError::InvalidOutput {
                operation: "buffer_get_memory_layout",
                detail: "unknown memory layout type",
            }),
        }
    }
}

/// Tiled memory layout from the pinned PJRT C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PJRT_Buffer_MemoryLayout_Tiled {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub minor_to_major: *const i64,
    pub minor_to_major_size: usize,
    pub tile_dims: *const i64,
    pub tile_dim_sizes: *const usize,
    pub num_tiles: usize,
}

/// Strided memory layout from the pinned PJRT C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PJRT_Buffer_MemoryLayout_Strides {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
}

/// Anonymous layout payload union inside [`PJRT_Buffer_MemoryLayout`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union PJRT_Buffer_MemoryLayout_Union {
    pub tiled: PJRT_Buffer_MemoryLayout_Tiled,
    pub strides: PJRT_Buffer_MemoryLayout_Strides,
}

/// Device-memory layout from the pinned PJRT C ABI.
///
/// When returned by `PJRT_Buffer_GetMemoryLayout`, referenced slice pointers
/// are owned by and have the lifetime of the buffer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PJRT_Buffer_MemoryLayout {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub layout: PJRT_Buffer_MemoryLayout_Union,
    pub type_: i32,
}

impl PJRT_Buffer_MemoryLayout {
    pub(crate) fn zeroed_invalid() -> Self {
        Self {
            struct_size: 0,
            extension_start: ptr::null_mut(),
            layout: PJRT_Buffer_MemoryLayout_Union {
                tiled: PJRT_Buffer_MemoryLayout_Tiled {
                    struct_size: 0,
                    extension_start: ptr::null_mut(),
                    minor_to_major: ptr::null(),
                    minor_to_major_size: 0,
                    tile_dims: ptr::null(),
                    tile_dim_sizes: ptr::null(),
                    num_tiles: 0,
                },
            },
            type_: -1,
        }
    }
}

impl fmt::Debug for PJRT_Buffer_MemoryLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PJRT_Buffer_MemoryLayout")
            .field("struct_size", &self.struct_size)
            .field("type_", &self.type_)
            .finish_non_exhaustive()
    }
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

    /// Returns `true` for sub-byte non-predicate element types (`< 8` bits),
    /// matching `xla::primitive_util::IsSubByteNonPredType`.
    pub const fn is_sub_byte_non_pred(self) -> bool {
        matches!(
            self,
            Self::S1
                | Self::U1
                | Self::S2
                | Self::U2
                | Self::S4
                | Self::U4
                | Self::F4e2m1fn
                | Self::F6e2m3fn
                | Self::F6e3m2fn
        )
    }

    /// Returns the element size in bytes for byte-addressable array element
    /// types (`>= 8` bits, including `Pred` = 1 byte), or `None` for sub-byte,
    /// `Token`, and `Invalid` types.
    pub const fn byte_size(self) -> Option<usize> {
        match self {
            Self::Pred
            | Self::S8
            | Self::U8
            | Self::F8e5m2
            | Self::F8e4m3fn
            | Self::F8e4m3b11fnuz
            | Self::F8e5m2fnuz
            | Self::F8e4m3fnuz
            | Self::F8e4m3
            | Self::F8e3m4
            | Self::F8e8m0fn => Some(1),
            Self::S16 | Self::U16 | Self::F16 | Self::Bf16 => Some(2),
            Self::S32 | Self::U32 | Self::F32 => Some(4),
            Self::S64 | Self::U64 | Self::F64 | Self::C64 => Some(8),
            Self::C128 => Some(16),
            Self::Invalid
            | Self::Token
            | Self::S1
            | Self::U1
            | Self::S2
            | Self::U2
            | Self::S4
            | Self::U4
            | Self::F4e2m1fn
            | Self::F6e2m3fn
            | Self::F6e3m2fn => None,
        }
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
pub struct PJRT_Buffer_GetMemoryLayout_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub layout: PJRT_Buffer_MemoryLayout,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_IncreaseExternalReferenceCount_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_DecreaseExternalReferenceCount_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub device_memory_ptr: *mut c_void,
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
pub(crate) type PJRT_Buffer_Destroy =
    unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_ElementType =
    unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_Dimensions =
    unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_OnDeviceSizeInBytes =
    unsafe extern "C" fn(
        *mut PJRT_Buffer_OnDeviceSizeInBytes_Args,
    ) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_Delete =
    unsafe extern "C" fn(*mut PJRT_Buffer_Delete_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_IsDeleted =
    unsafe extern "C" fn(*mut PJRT_Buffer_IsDeleted_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_ReadyEvent =
    unsafe extern "C" fn(*mut PJRT_Buffer_ReadyEvent_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_IsOnCpu =
    unsafe extern "C" fn(*mut PJRT_Buffer_IsOnCpu_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_Device =
    unsafe extern "C" fn(*mut PJRT_Buffer_Device_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_ToHostBuffer =
    unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_CopyToDevice =
    unsafe extern "C" fn(*mut PJRT_Buffer_CopyToDevice_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_CopyToMemory =
    unsafe extern "C" fn(*mut PJRT_Buffer_CopyToMemory_Args) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_GetMemoryLayout = unsafe extern "C" fn(
    *mut PJRT_Buffer_GetMemoryLayout_Args,
) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_IncreaseExternalReferenceCount =
    unsafe extern "C" fn(
        *mut PJRT_Buffer_IncreaseExternalReferenceCount_Args,
    ) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_DecreaseExternalReferenceCount =
    unsafe extern "C" fn(
        *mut PJRT_Buffer_DecreaseExternalReferenceCount_Args,
    ) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
    unsafe extern "C" fn(
        *mut PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args,
    ) -> *mut crate::pjrt_error::PJRT_Error;
#[allow(non_camel_case_types)]
pub(crate) type PJRT_Client_BufferFromHostBuffer =
    unsafe extern "C" fn(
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
pub const PJRT_BUFFER_MEMORY_LAYOUT_TILED_STRUCT_SIZE: usize =
    offset_of!(PJRT_Buffer_MemoryLayout_Tiled, num_tiles) + size_of::<usize>();
pub const PJRT_BUFFER_MEMORY_LAYOUT_STRIDES_STRUCT_SIZE: usize =
    offset_of!(PJRT_Buffer_MemoryLayout_Strides, num_byte_strides) + size_of::<usize>();
pub const PJRT_BUFFER_MEMORY_LAYOUT_STRUCT_SIZE: usize =
    offset_of!(PJRT_Buffer_MemoryLayout, type_) + size_of::<i32>();
pub const PJRT_BUFFER_GET_MEMORY_LAYOUT_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_GetMemoryLayout_Args, layout) + size_of::<PJRT_Buffer_MemoryLayout>();
pub const PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_IncreaseExternalReferenceCount_Args, buffer)
        + size_of::<*mut PJRT_Buffer>();
pub const PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_ARGS_SIZE: usize =
    offset_of!(PJRT_Buffer_DecreaseExternalReferenceCount_Args, buffer)
        + size_of::<*mut PJRT_Buffer>();
pub const PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_ARGS_SIZE: usize = offset_of!(
    PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args,
    device_memory_ptr
) + size_of::<*mut c_void>();
pub const PJRT_CLIENT_BUFFER_FROM_HOST_BUFFER_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_BufferFromHostBuffer_Args, buffer) + size_of::<*mut PJRT_Buffer>();

const PJRT_BUFFER_FIRST_SLOT_OFFSET: usize =
    crate::pjrt_c_api::PJRT_API_PREFIX_SIZE + 58 * size_of::<usize>();
pub const PJRT_BUFFER_DESTROY_SLOT_OFFSET: usize = PJRT_BUFFER_FIRST_SLOT_OFFSET;
pub const PJRT_BUFFER_ELEMENT_TYPE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + size_of::<usize>();
pub const PJRT_BUFFER_DIMENSIONS_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 2 * size_of::<usize>();
pub const PJRT_BUFFER_GET_MEMORY_LAYOUT_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 5 * size_of::<usize>();
pub const PJRT_BUFFER_ON_DEVICE_SIZE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 6 * size_of::<usize>();
pub const PJRT_BUFFER_DELETE_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 9 * size_of::<usize>();
pub const PJRT_BUFFER_IS_DELETED_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 10 * size_of::<usize>();
pub const PJRT_BUFFER_READY_EVENT_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 14 * size_of::<usize>();
pub const PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 16 * size_of::<usize>();
pub const PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 17 * size_of::<usize>();
pub const PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_SLOT_OFFSET: usize =
    PJRT_BUFFER_FIRST_SLOT_OFFSET + 18 * size_of::<usize>();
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
    GetMemoryLayout,
    IncreaseExternalReferenceCount,
    DecreaseExternalReferenceCount,
    OpaqueDeviceMemoryDataPointer,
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
            Self::GetMemoryLayout => "PJRT_Buffer_GetMemoryLayout",
            Self::IncreaseExternalReferenceCount => "PJRT_Buffer_IncreaseExternalReferenceCount",
            Self::DecreaseExternalReferenceCount => "PJRT_Buffer_DecreaseExternalReferenceCount",
            Self::OpaqueDeviceMemoryDataPointer => "PJRT_Buffer_OpaqueDeviceMemoryDataPointer",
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

#[derive(Clone, Copy)]
pub(crate) struct PjrtBufferOperations {
    pub(crate) destroy: PJRT_Buffer_Destroy,
    pub(crate) element_type: PJRT_Buffer_ElementType,
    pub(crate) dimensions: PJRT_Buffer_Dimensions,
    pub(crate) on_device_size_in_bytes: PJRT_Buffer_OnDeviceSizeInBytes,
    pub(crate) delete: PJRT_Buffer_Delete,
    pub(crate) is_deleted: PJRT_Buffer_IsDeleted,
    pub(crate) ready_event: Result<Option<PJRT_Buffer_ReadyEvent>, PjrtBufferApiError>,
    pub(crate) is_on_cpu: Result<Option<PJRT_Buffer_IsOnCpu>, PjrtBufferApiError>,
    pub(crate) device: Result<Option<PJRT_Buffer_Device>, PjrtBufferApiError>,
    pub(crate) copy_to_device: Result<Option<PJRT_Buffer_CopyToDevice>, PjrtBufferApiError>,
    pub(crate) copy_to_memory: Result<Option<PJRT_Buffer_CopyToMemory>, PjrtBufferApiError>,
    pub(crate) to_host_buffer: Result<Option<PJRT_Buffer_ToHostBuffer>, PjrtBufferApiError>,
    pub(crate) get_memory_layout: Result<Option<PJRT_Buffer_GetMemoryLayout>, PjrtBufferApiError>,
    pub(crate) increase_external_reference_count:
        Result<Option<PJRT_Buffer_IncreaseExternalReferenceCount>, PjrtBufferApiError>,
    pub(crate) decrease_external_reference_count:
        Result<Option<PJRT_Buffer_DecreaseExternalReferenceCount>, PjrtBufferApiError>,
    pub(crate) opaque_device_memory_data_pointer:
        Result<Option<PJRT_Buffer_OpaqueDeviceMemoryDataPointer>, PjrtBufferApiError>,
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

pub(crate) fn bind_buffer_operations(
    api: &PjrtApi<'static>,
) -> Result<PjrtBufferOperations, PjrtBufferError> {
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
    let get_memory_layout = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_GET_MEMORY_LAYOUT_SLOT_OFFSET,
        PjrtBufferSlot::GetMemoryLayout,
    );
    let increase_external_reference_count = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_INCREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET,
        PjrtBufferSlot::IncreaseExternalReferenceCount,
    );
    let decrease_external_reference_count = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_DECREASE_EXTERNAL_REFERENCE_COUNT_SLOT_OFFSET,
        PjrtBufferSlot::DecreaseExternalReferenceCount,
    );
    let opaque_device_memory_data_pointer = read_optional_slot(
        pointer,
        reported,
        PJRT_BUFFER_OPAQUE_DEVICE_MEMORY_DATA_POINTER_SLOT_OFFSET,
        PjrtBufferSlot::OpaqueDeviceMemoryDataPointer,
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
        get_memory_layout,
        increase_external_reference_count,
        decrease_external_reference_count,
        opaque_device_memory_data_pointer,
    })
}
