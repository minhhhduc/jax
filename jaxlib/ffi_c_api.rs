//! Rust mirrors of the XLA FFI C API structures used by CPU custom-call handlers.
//!
//! These layouts correspond to the pinned `xla/ffi/api/c_api.h` (see
//! `jaxlib/include/xla/ffi/api/c_api.h` in the installed jaxlib). Only the parts
//! needed by the CPU kernels (`call frame`, buffers, attributes, errors) are
//! modelled; every struct keeps the C field order and `struct_size` word so the
//! ABI matches when XLA passes pointers into our handlers.

#![allow(non_camel_case_types)]
use core::ffi::{c_char, c_void};

/// Opaque XLA FFI error handle. Returning null means success.
pub enum XLA_FFI_Error {}
pub enum XLA_FFI_InternalApi {}
pub enum XLA_FFI_InvokeContext {}
pub enum XLA_FFI_Future {}

/// `XLA_FFI_DataType` values (the subset kernels use).
pub const DTYPE_INVALID: i32 = 0;
pub const DTYPE_PRED: i32 = 1;
pub const DTYPE_S8: i32 = 2;
pub const DTYPE_S16: i32 = 3;
pub const DTYPE_S32: i32 = 4;
pub const DTYPE_S64: i32 = 5;
pub const DTYPE_U8: i32 = 6;
pub const DTYPE_U16: i32 = 7;
pub const DTYPE_U32: i32 = 8;
pub const DTYPE_U64: i32 = 9;
pub const DTYPE_F16: i32 = 10;
pub const DTYPE_F32: i32 = 11;
pub const DTYPE_F64: i32 = 12;
pub const DTYPE_C64: i32 = 15;
pub const DTYPE_C128: i32 = 18;

pub const ERR_OK: i32 = 0;
pub const ERR_UNKNOWN: i32 = 2;
pub const ERR_INVALID_ARGUMENT: i32 = 3;
pub const ERR_UNIMPLEMENTED: i32 = 12;
pub const ERR_INTERNAL: i32 = 13;

/// `XLA_FFI_ArgType` / `XLA_FFI_RetType`: buffers are the only payload type.
pub const ARG_BUFFER: i32 = 1;
pub const RET_BUFFER: i32 = 1;

/// `XLA_FFI_AttrType`.
pub const ATTR_ARRAY: i32 = 1;
pub const ATTR_DICTIONARY: i32 = 2;
pub const ATTR_SCALAR: i32 = 3;
pub const ATTR_STRING: i32 = 4;

/// `XLA_FFI_ExecutionStage`.
pub const STAGE_EXECUTE: i32 = 3;

#[repr(C)]
pub struct XLA_FFI_ByteSpan {
    pub ptr: *const c_char,
    pub len: usize,
}

#[repr(C)]
pub struct XLA_FFI_Scalar {
    pub dtype: i32,
    pub value: *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Array {
    pub dtype: i32,
    pub size: usize,
    pub data: *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Buffer {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub dtype: i32,
    pub data: *mut c_void,
    pub rank: i64,
    pub dims: *mut i64,
}

#[repr(C)]
pub struct XLA_FFI_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *const i32,
    pub args: *const *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Rets {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *const i32,
    pub rets: *const *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Attrs {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *const i32,
    pub names: *const *mut XLA_FFI_ByteSpan,
    pub attrs: *const *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_CallFrame {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub api: *const XLA_FFI_Api,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub stage: i32,
    pub args: XLA_FFI_Args,
    pub rets: XLA_FFI_Rets,
    pub attrs: XLA_FFI_Attrs,
    pub future: *mut XLA_FFI_Future,
}

/// `XLA_FFI_Extension_Metadata` extension type used by metadata queries.
const EXTENSION_METADATA: i32 = 1;
/// XLA FFI API version implemented by this shim (`xla/ffi/api/c_api.h`).
const XLA_FFI_API_MAJOR: i32 = 0;
const XLA_FFI_API_MINOR: i32 = 5;

#[repr(C)]
pub struct XLA_FFI_InternalExtension {
    pub struct_size: usize,
    pub type_id: i32,
    pub next: *mut XLA_FFI_InternalExtension,
}

#[repr(C)]
pub struct XLA_FFI_Metadata {
    pub struct_size: usize,
    pub api_version: XLA_FFI_Api_Version,
    pub traits: u32,
    pub state_type_id: i64,
}

#[repr(C)]
pub struct XLA_FFI_Metadata_Extension {
    pub extension_base: XLA_FFI_InternalExtension,
    pub metadata: *mut XLA_FFI_Metadata,
}

/// Fill handler metadata when XLA invokes a handler to query its FFI API version
/// (`PrepareMetadataCallFrame` in `xla/ffi/invoke.cc`). Returns `true` when the
/// call was a metadata query and the handler must return success without
/// touching arguments.
pub unsafe fn answer_metadata_query(frame: &XLA_FFI_CallFrame) -> bool {
    if frame.extension_start.is_null() {
        return false;
    }
    let head = unsafe { &*(frame.extension_start as *const XLA_FFI_InternalExtension) };
    if head.type_id != EXTENSION_METADATA {
        return false;
    }
    let extension =
        unsafe { &*(frame.extension_start as *const XLA_FFI_Metadata_Extension) };
    if !extension.metadata.is_null() {
        let metadata = unsafe { &mut *extension.metadata };
        metadata.api_version.major_version = XLA_FFI_API_MAJOR;
        metadata.api_version.minor_version = XLA_FFI_API_MINOR;
    }
    true
}

/// `XLA_FFI_Handler`: every typed FFI entry point has this signature.
pub type XLA_FFI_Handler = unsafe extern "C" fn(*mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error;

#[repr(C)]
pub struct XLA_FFI_Api_Version {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub major_version: i32,
    pub minor_version: i32,
}

#[repr(C)]
pub struct XLA_FFI_Error_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub message: *const c_char,
    pub errc: i32,
}

pub type XLA_FFI_Error_Create =
    unsafe extern "C" fn(*mut XLA_FFI_Error_Create_Args) -> *mut XLA_FFI_Error;

/// The prefix of `XLA_FFI_Api` needed to construct errors from handlers.
#[repr(C)]
pub struct XLA_FFI_Api {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub api_version: XLA_FFI_Api_Version,
    pub internal_api: *const XLA_FFI_InternalApi,
    pub error_create: Option<XLA_FFI_Error_Create>,
}

/// Create an `XLA_FFI_Error` through the running XLA FFI API (null on success).
pub unsafe fn error_create(
    api: *const XLA_FFI_Api,
    code: i32,
    message: &std::ffi::CString,
) -> *mut XLA_FFI_Error {
    let Some(api_ref) = (unsafe { api.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let Some(create) = api_ref.error_create else {
        return std::ptr::null_mut();
    };
    let mut args = XLA_FFI_Error_Create_Args {
        struct_size: core::mem::size_of::<XLA_FFI_Error_Create_Args>(),
        extension_start: std::ptr::null_mut(),
        message: message.as_ptr(),
        errc: code,
    };
    unsafe { create(&mut args) }
}

/// Error returned from handlers: null means success.
pub type FfiResult = *mut XLA_FFI_Error;

/// Look up an attribute by name from the call frame (the array is sorted by name).
pub unsafe fn find_attr<'a>(
    frame: &'a XLA_FFI_CallFrame,
    name: &str,
) -> Option<(i32, *mut c_void)> {
    unsafe {
    let attrs = &frame.attrs;
    if attrs.size <= 0 || attrs.names.is_null() || attrs.attrs.is_null() {
        return None;
    }
    for index in 0..attrs.size as usize {
        let span_ptr = *attrs.names.add(index);
        if span_ptr.is_null() {
            continue;
        }
        let span = &*span_ptr;
        if span.ptr.is_null() {
            continue;
        }
        let bytes = std::slice::from_raw_parts(span.ptr as *const u8, span.len);
        if bytes == name.as_bytes() {
            let ty = if attrs.types.is_null() {
                0
            } else {
                *attrs.types.add(index)
            };
            let value = *attrs.attrs.add(index);
            return Some((ty, value));
        }
    }
    None
}}

/// Decode a char/enum attribute stored as `ui8` (scalar or 1-element array).
pub unsafe fn attr_u8(
    frame: &XLA_FFI_CallFrame,
    name: &str,
    default: u8,
) -> u8 {
    unsafe {
    let Some((ty, value)) = find_attr(frame, name) else {
        return default;
    };
    if value.is_null() {
        return default;
    }
    if ty == ATTR_SCALAR {
        let scalar = &*(value as *const XLA_FFI_Scalar);
        if scalar.dtype == DTYPE_U8 && !scalar.value.is_null() {
            return *(scalar.value as *const u8);
        }
        if scalar.dtype == DTYPE_S8 && !scalar.value.is_null() {
            return *(scalar.value as *const i8) as u8;
        }
        if scalar.dtype == DTYPE_S32 && !scalar.value.is_null() {
            return *(scalar.value as *const i32) as u8;
        }
        if scalar.dtype == DTYPE_U32 && !scalar.value.is_null() {
            return *(scalar.value as *const u32) as u8;
        }
    }
    if ty == ATTR_ARRAY {
        let array = &*(value as *const XLA_FFI_Array);
        if array.size > 0 && !array.data.is_null() {
            if array.dtype == DTYPE_U8 {
                return *(array.data as *const u8);
            }
            if array.dtype == DTYPE_S8 {
                return *(array.data as *const i8) as u8;
            }
            if array.dtype == DTYPE_S32 {
                return *(array.data as *const i32) as u8;
            }
        }
    }
    default
}}

/// Read the operand buffer at `index` from the call frame.
pub unsafe fn arg_buffer(frame: &XLA_FFI_CallFrame, index: usize) -> Option<*mut XLA_FFI_Buffer> {
    unsafe {
    if index as i64 >= frame.args.size || frame.args.args.is_null() {
        return None;
    }
    let ptr = *frame.args.args.add(index);
    if ptr.is_null() {
        None
    } else {
        Some(ptr as *mut XLA_FFI_Buffer)
    }
}}

/// Read the result buffer at `index` from the call frame.
pub unsafe fn ret_buffer(frame: &XLA_FFI_CallFrame, index: usize) -> Option<*mut XLA_FFI_Buffer> {
    unsafe {
    if index as i64 >= frame.rets.size || frame.rets.rets.is_null() {
        return None;
    }
    let ptr = *frame.rets.rets.add(index);
    if ptr.is_null() {
        None
    } else {
        Some(ptr as *mut XLA_FFI_Buffer)
    }
}}

/// Number of elements in a buffer.
pub unsafe fn buffer_numel(buffer: &XLA_FFI_Buffer) -> usize {
    unsafe {
    if buffer.rank <= 0 {
        return 1;
    }
    let dims = std::slice::from_raw_parts(buffer.dims, buffer.rank as usize);
    dims.iter().map(|&d| d.max(0) as usize).product()
}}

/// Dimensions of a buffer as a vector.
pub unsafe fn buffer_dims(buffer: &XLA_FFI_Buffer) -> Vec<usize> {
    unsafe {
    if buffer.rank <= 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts(buffer.dims, buffer.rank as usize)
        .iter()
        .map(|&d| d.max(0) as usize)
        .collect()
}}

