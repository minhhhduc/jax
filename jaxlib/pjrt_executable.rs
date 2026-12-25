//! Raw PJRT compilation and loaded-executable ownership bindings.
//!
//! This module forwards caller-provided program and serialized compile-option
//! bytes without constructing protobufs or selecting a compiler backend.

use core::ffi::{c_char, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::OnceLock;

use crate::pjrt_buffer::{
    PJRT_Buffer, PjrtBuffer, PjrtBufferError, PjrtBufferOperations, PjrtBufferType, copy_i64_output,
};
use crate::pjrt_c_api::PJRT_API_PREFIX_SIZE;
use crate::pjrt_client::{PJRT_Client, PjrtClient, PjrtClientError, PjrtClientSlot, PjrtDevice};
use crate::pjrt_error::{PJRT_Error, PJRT_Extension_Base};
use crate::pjrt_event::{PJRT_Event, PjrtEvent, PjrtEventError, PjrtEventOperations};
use crate::pjrt_plugin::PJRT_NamedValue;

use crate::pjrt_client::PJRT_Device;

/// Opaque PJRT callback records whose layouts are owned by the native API.
#[repr(C)]
pub struct PJRT_SendCallbackInfo {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PJRT_RecvCallbackInfo {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PJRT_HloOutputCallbackInfo {
    _private: [u8; 0],
}
#[repr(C)]
pub struct PJRT_MultiSlice_Config {
    _private: [u8; 0],
}

/// Opaque loaded executable owned by a PJRT client.
#[repr(C)]
pub struct PJRT_LoadedExecutable {
    _private: [u8; 0],
}

/// Opaque executable metadata object returned by a loaded executable.
#[repr(C)]
pub struct PJRT_Executable {
    _private: [u8; 0],
}

/// Opaque serialized executable storage owned by the PJRT producer.
#[repr(C)]
pub struct PJRT_SerializedExecutable {
    _private: [u8; 0],
}

/// Serialized program supplied by the caller to `PJRT_Client_Compile`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Program {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub code: *mut c_char,
    pub code_size: usize,
    pub format: *const c_char,
    pub format_size: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_Compile_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub program: *const PJRT_Program,
    pub compile_options: *const c_char,
    pub compile_options_size: usize,
    pub executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_LoadedExecutable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub executable: *mut PJRT_Executable,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_LoadedExecutable_AddressableDevices_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
    pub addressable_devices: *const *mut PJRT_Device,
    pub num_addressable_devices: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Executable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Executable_Serialize_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *const PJRT_Executable,
    pub serialized_bytes: *const c_char,
    pub serialized_bytes_size: usize,
    pub serialized_executable: *mut PJRT_SerializedExecutable,
    pub serialized_executable_deleter: Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Executable_DeserializeAndLoad_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub serialized_executable: *const c_char,
    pub serialized_executable_size: usize,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub overridden_serialized_compile_options: *const c_char,
    pub overridden_serialized_compile_options_size: usize,
    pub load_options: *mut c_void,
}

macro_rules! executable_metadata_args {
    ($name:ident, $field:ident) => {
        #[repr(C)]
        #[derive(Debug)]
        pub struct $name {
            pub struct_size: usize,
            pub extension_start: *mut PJRT_Extension_Base,
            pub executable: *mut PJRT_Executable,
            pub $field: usize,
        }
    };
}

executable_metadata_args!(PJRT_Executable_NumReplicas_Args, num_replicas);
executable_metadata_args!(PJRT_Executable_NumPartitions_Args, num_partitions);
executable_metadata_args!(PJRT_Executable_NumOutputs_Args, num_outputs);

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Executable_OutputElementTypes_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
    pub output_types: *mut i32,
    pub num_output_types: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Executable_OutputDimensions_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
    pub num_outputs: usize,
    pub dims: *const i64,
    pub dim_sizes: *const usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_ExecuteOptions {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub send_callbacks: *mut *mut PJRT_SendCallbackInfo,
    pub recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
    pub num_send_ops: usize,
    pub num_recv_ops: usize,
    pub launch_id: i32,
    pub non_donatable_input_indices: *const i64,
    pub num_non_donatable_input_indices: usize,
    pub context: *mut PJRT_ExecuteContext,
    pub call_location: *const c_char,
    pub num_tasks: usize,
    pub task_ids: *mut i32,
    pub incarnation_ids: *mut i64,
    pub multi_slice_config: *mut PJRT_MultiSlice_Config,
    pub use_major_to_minor_data_layout_for_callbacks: u8,
    pub hlo_output_callbacks: *mut PJRT_HloOutputCallbackInfo,
    pub num_hlo_output_callbacks: usize,
    pub custom_options: *const PJRT_NamedValue,
    pub num_custom_options: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PJRT_LoadedExecutable_Execute_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
    pub options: *mut PJRT_ExecuteOptions,
    pub argument_lists: *const *const *mut PJRT_Buffer,
    pub num_devices: usize,
    pub num_args: usize,
    pub output_lists: *mut *mut *mut PJRT_Buffer,
    pub device_complete_events: *mut *mut PJRT_Event,
    pub execute_device: *mut PJRT_Device,
}

/// Opaque execution context supplied by a PJRT extension.
#[repr(C)]
pub struct PJRT_ExecuteContext {
    _private: [u8; 0],
}

#[allow(non_camel_case_types)]
type PJRT_Client_Compile = unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_LoadedExecutable_Destroy =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_LoadedExecutable_GetExecutable =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_LoadedExecutable_AddressableDevices =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_AddressableDevices_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_Destroy =
    unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_Serialize =
    unsafe extern "C" fn(*mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_DeserializeAndLoad =
    unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_NumReplicas =
    unsafe extern "C" fn(*mut PJRT_Executable_NumReplicas_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_NumPartitions =
    unsafe extern "C" fn(*mut PJRT_Executable_NumPartitions_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_NumOutputs =
    unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_OutputElementTypes =
    unsafe extern "C" fn(*mut PJRT_Executable_OutputElementTypes_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_Executable_OutputDimensions =
    unsafe extern "C" fn(*mut PJRT_Executable_OutputDimensions_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_LoadedExecutable_Execute =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error;

pub const PJRT_PROGRAM_STRUCT_SIZE: usize =
    offset_of!(PJRT_Program, format_size) + size_of::<usize>();
pub const PJRT_CLIENT_COMPILE_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_Compile_Args, executable) + size_of::<*mut PJRT_LoadedExecutable>();
pub const PJRT_LOADED_EXECUTABLE_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_LoadedExecutable_Destroy_Args, executable)
        + size_of::<*mut PJRT_LoadedExecutable>();
pub const PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_ARGS_SIZE: usize =
    offset_of!(PJRT_LoadedExecutable_GetExecutable_Args, executable)
        + size_of::<*mut PJRT_Executable>();
pub const PJRT_LOADED_EXECUTABLE_ADDRESSABLE_DEVICES_ARGS_SIZE: usize = offset_of!(
    PJRT_LoadedExecutable_AddressableDevices_Args,
    num_addressable_devices
) + size_of::<usize>();
pub const PJRT_EXECUTABLE_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_Destroy_Args, executable) + size_of::<*mut PJRT_Executable>();
pub const PJRT_EXECUTABLE_SERIALIZE_ARGS_SIZE: usize =
    offset_of!(
        PJRT_Executable_Serialize_Args,
        serialized_executable_deleter
    ) + size_of::<Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>>();
pub const PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_DeserializeAndLoad_Args, load_options) + size_of::<*mut c_void>();
pub const PJRT_EXECUTABLE_NUM_REPLICAS_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_NumReplicas_Args, num_replicas) + size_of::<usize>();
pub const PJRT_EXECUTABLE_NUM_PARTITIONS_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_NumPartitions_Args, num_partitions) + size_of::<usize>();
pub const PJRT_EXECUTABLE_NUM_OUTPUTS_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_NumOutputs_Args, num_outputs) + size_of::<usize>();
pub const PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_OutputElementTypes_Args, num_output_types) + size_of::<usize>();
pub const PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_ARGS_SIZE: usize =
    offset_of!(PJRT_Executable_OutputDimensions_Args, dim_sizes) + size_of::<*const usize>();
pub const PJRT_EXECUTE_OPTIONS_SIZE: usize =
    offset_of!(PJRT_ExecuteOptions, num_custom_options) + size_of::<usize>();
pub const PJRT_LOADED_EXECUTABLE_EXECUTE_ARGS_SIZE: usize =
    offset_of!(PJRT_LoadedExecutable_Execute_Args, execute_device) + size_of::<*mut PJRT_Device>();

pub const PJRT_CLIENT_COMPILE_SLOT_OFFSET: usize = PJRT_API_PREFIX_SIZE + 20 * size_of::<usize>();
pub const PJRT_LOADED_EXECUTABLE_DESTROY_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 50 * size_of::<usize>();
pub const PJRT_EXECUTABLE_DESTROY_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 40 * size_of::<usize>();
pub const PJRT_EXECUTABLE_NUM_REPLICAS_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 42 * size_of::<usize>();
pub const PJRT_EXECUTABLE_NUM_PARTITIONS_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 43 * size_of::<usize>();
pub const PJRT_EXECUTABLE_NUM_OUTPUTS_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 44 * size_of::<usize>();
pub const PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 90 * size_of::<usize>();
pub const PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 91 * size_of::<usize>();
pub const PJRT_EXECUTABLE_SERIALIZE_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 49 * size_of::<usize>();
pub const PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 56 * size_of::<usize>();
pub const PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 51 * size_of::<usize>();
pub const PJRT_LOADED_EXECUTABLE_ADDRESSABLE_DEVICES_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 52 * size_of::<usize>();
pub const PJRT_LOADED_EXECUTABLE_EXECUTE_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 55 * size_of::<usize>();

#[derive(Debug)]
pub enum PjrtExecutableError {
    Client(PjrtClientError),
    Buffer(PjrtBufferError),
    Event(PjrtEventError),
    NullLoadedExecutable,
    InvalidInput {
        operation: &'static str,
        detail: &'static str,
    },
    InvalidOutput {
        operation: &'static str,
        detail: &'static str,
    },
}

impl fmt::Display for PjrtExecutableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Client(error) => error.fmt(f),
            Self::Buffer(error) => error.fmt(f),
            Self::Event(error) => error.fmt(f),
            Self::NullLoadedExecutable => f.write_str("PJRT loaded executable pointer is null"),
            Self::InvalidInput { operation, detail } => {
                write!(f, "PJRT {operation} received invalid input: {detail}")
            }
            Self::InvalidOutput { operation, detail } => {
                write!(f, "PJRT {operation} returned malformed output: {detail}")
            }
        }
    }
}

impl std::error::Error for PjrtExecutableError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Client(error) => Some(error),
            Self::Buffer(error) => Some(error),
            Self::Event(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtClientError> for PjrtExecutableError {
    fn from(error: PjrtClientError) -> Self {
        Self::Client(error)
    }
}
impl From<PjrtBufferError> for PjrtExecutableError {
    fn from(error: PjrtBufferError) -> Self {
        Self::Buffer(error)
    }
}
impl From<PjrtEventError> for PjrtExecutableError {
    fn from(error: PjrtEventError) -> Self {
        Self::Event(error)
    }
}

/// A non-`Send`, non-`Sync` loaded executable retaining its client/API lease.
pub struct PjrtLoadedExecutable {
    client: PjrtClient,
    destroy: PJRT_LoadedExecutable_Destroy,
    executable: Cell<Option<NonNull<PJRT_LoadedExecutable>>>,
    cached_num_outputs: OnceLock<usize>,
    cached_execute: OnceLock<PJRT_LoadedExecutable_Execute>,
    cached_buffer_ops: OnceLock<PjrtBufferOperations>,
    cached_event_ops: OnceLock<PjrtEventOperations>,
    _not_send_sync: PhantomData<*mut ()>,
}

/// A non-`Send`, non-`Sync` executable metadata handle retaining its client/API lease.
pub struct PjrtExecutable {
    client: PjrtClient,
    destroy: PJRT_Executable_Destroy,
    executable: Cell<Option<NonNull<PJRT_Executable>>>,
    _not_send_sync: PhantomData<*mut ()>,
}

/// Owned outputs returned by one successful PJRT execution.
#[derive(Debug)]
pub struct PjrtExecuteResult {
    pub outputs: Vec<Vec<PjrtBuffer>>,
    pub device_complete_events: Option<Vec<PjrtEvent>>,
}

impl fmt::Debug for PjrtLoadedExecutable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtLoadedExecutable")
            .field("executable", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for PjrtExecutable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtExecutable")
            .field("executable", &self.as_ptr())
            .finish_non_exhaustive()
    }
}

impl PjrtExecutable {
    fn validate_foreign_array<T>(
        pointer: *const T,
        length: usize,
        operation: &'static str,
        null_detail: &'static str,
    ) -> Result<(), PjrtExecutableError> {
        if length == 0 {
            return Ok(());
        }
        if pointer.is_null() {
            return Err(PjrtExecutableError::InvalidOutput {
                operation,
                detail: null_detail,
            });
        }
        let address = pointer as usize;
        if !address.is_multiple_of(core::mem::align_of::<T>()) {
            return Err(PjrtExecutableError::InvalidOutput {
                operation,
                detail: "foreign output pointer is misaligned",
            });
        }
        let bytes =
            length
                .checked_mul(size_of::<T>())
                .ok_or(PjrtExecutableError::InvalidOutput {
                    operation,
                    detail: "foreign output length overflows byte range",
                })?;
        if bytes > isize::MAX as usize || length > isize::MAX as usize {
            return Err(PjrtExecutableError::InvalidOutput {
                operation,
                detail: "foreign output length exceeds addressable range",
            });
        }
        address
            .checked_add(bytes)
            .ok_or(PjrtExecutableError::InvalidOutput {
                operation,
                detail: "foreign output pointer range overflows address space",
            })?;
        Ok(())
    }

    fn bind_destroy(client: &PjrtClient) -> Result<PJRT_Executable_Destroy, PjrtExecutableError> {
        unsafe {
            client
                .read_extra_slot(
                    PJRT_EXECUTABLE_DESTROY_SLOT_OFFSET,
                    PjrtClientSlot::ExecutableDestroy,
                )
                .map_err(Into::into)
        }
    }

    unsafe fn from_raw_with_destroy(
        client: &PjrtClient,
        executable: *mut PJRT_Executable,
        destroy: PJRT_Executable_Destroy,
    ) -> Result<Self, PjrtExecutableError> {
        let executable = NonNull::new(executable).ok_or(PjrtExecutableError::InvalidOutput {
            operation: "loaded_executable_get_executable",
            detail: "null executable output",
        })?;
        Ok(Self {
            client: client.clone_handle(),
            destroy,
            executable: Cell::new(Some(executable)),
            _not_send_sync: PhantomData,
        })
    }

    pub fn as_ptr(&self) -> *mut PJRT_Executable {
        self.executable
            .get()
            .map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub fn destroy(self) {
        drop(self);
    }

    fn ensure_live(&self, operation: &'static str) -> Result<(), PjrtExecutableError> {
        if self.as_ptr().is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation,
                detail: "executable has already been destroyed",
            });
        }
        Ok(())
    }

    fn metadata<T>(
        &self,
        operation_fn: unsafe extern "C" fn(*mut T) -> *mut PJRT_Error,
        operation: &'static str,
        build: impl FnOnce(*mut PJRT_Executable) -> T,
        read: impl FnOnce(&T) -> usize,
    ) -> Result<usize, PjrtExecutableError> {
        let executable = self.as_ptr();
        if executable.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation,
                detail: "executable has already been destroyed",
            });
        }
        let mut args = build(executable);
        self.client
            .call_operation(operation_fn, &mut args, operation)
            .map_err(PjrtExecutableError::Client)?;
        Ok(read(&args))
    }

    pub fn num_replicas(&self) -> Result<usize, PjrtExecutableError> {
        self.ensure_live("executable_num_replicas")?;
        let operation: PJRT_Executable_NumReplicas = unsafe {
            self.client.read_extra_slot(
                PJRT_EXECUTABLE_NUM_REPLICAS_SLOT_OFFSET,
                PjrtClientSlot::ExecutableNumReplicas,
            )
        }?;
        self.metadata(
            operation,
            "executable_num_replicas",
            |executable| PJRT_Executable_NumReplicas_Args {
                struct_size: PJRT_EXECUTABLE_NUM_REPLICAS_ARGS_SIZE,
                extension_start: ptr::null_mut(),
                executable,
                num_replicas: 0,
            },
            |args| args.num_replicas,
        )
    }

    pub fn num_partitions(&self) -> Result<usize, PjrtExecutableError> {
        self.ensure_live("executable_num_partitions")?;
        let operation: PJRT_Executable_NumPartitions = unsafe {
            self.client.read_extra_slot(
                PJRT_EXECUTABLE_NUM_PARTITIONS_SLOT_OFFSET,
                PjrtClientSlot::ExecutableNumPartitions,
            )
        }?;
        self.metadata(
            operation,
            "executable_num_partitions",
            |executable| PJRT_Executable_NumPartitions_Args {
                struct_size: PJRT_EXECUTABLE_NUM_PARTITIONS_ARGS_SIZE,
                extension_start: ptr::null_mut(),
                executable,
                num_partitions: 0,
            },
            |args| args.num_partitions,
        )
    }

    pub fn num_outputs(&self) -> Result<usize, PjrtExecutableError> {
        self.ensure_live("executable_num_outputs")?;
        let operation: PJRT_Executable_NumOutputs = unsafe {
            self.client.read_extra_slot(
                PJRT_EXECUTABLE_NUM_OUTPUTS_SLOT_OFFSET,
                PjrtClientSlot::ExecutableNumOutputs,
            )
        }?;
        self.metadata(
            operation,
            "executable_num_outputs",
            |executable| PJRT_Executable_NumOutputs_Args {
                struct_size: PJRT_EXECUTABLE_NUM_OUTPUTS_ARGS_SIZE,
                extension_start: ptr::null_mut(),
                executable,
                num_outputs: 0,
            },
            |args| args.num_outputs,
        )
    }

    /// Copy the output element-type metadata while the foreign executable is
    /// live.  The PJRT producer owns the returned array, so no foreign pointer
    /// is retained by the Rust result.
    pub fn output_element_types(&self) -> Result<Vec<PjrtBufferType>, PjrtExecutableError> {
        self.ensure_live("executable_output_element_types")?;
        let operation: PJRT_Executable_OutputElementTypes = unsafe {
            self.client.read_extra_slot(
                PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_SLOT_OFFSET,
                PjrtClientSlot::ExecutableOutputElementTypes,
            )
        }?;
        let executable = self.as_ptr();
        let mut args = PJRT_Executable_OutputElementTypes_Args {
            struct_size: PJRT_EXECUTABLE_OUTPUT_ELEMENT_TYPES_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable,
            output_types: ptr::null_mut(),
            num_output_types: 0,
        };
        self.client
            .call_operation(operation, &mut args, "executable_output_element_types")
            .map_err(PjrtExecutableError::Client)?;
        if args.num_output_types == 0 {
            return Ok(Vec::new());
        }
        Self::validate_foreign_array(
            args.output_types,
            args.num_output_types,
            "executable_output_element_types",
            "null output type array",
        )?;
        let mut output_types = Vec::new();
        output_types
            .try_reserve_exact(args.num_output_types)
            .map_err(|_| PjrtExecutableError::InvalidOutput {
                operation: "executable_output_element_types",
                detail: "output type count cannot be allocated",
            })?;
        // SAFETY: PJRT success guarantees `output_types` points to at least
        // `num_output_types` enum values for the duration of this call. The
        // values are copied immediately and each discriminant is checked.
        let raw_types =
            unsafe { std::slice::from_raw_parts(args.output_types, args.num_output_types) };
        for &raw in raw_types {
            output_types.push(PjrtBufferType::from_raw(raw)?);
        }
        Ok(output_types)
    }

    /// Copy output shapes, retaining dynamic dimensions as signed PJRT values.
    pub fn output_dimensions(&self) -> Result<Vec<Vec<i64>>, PjrtExecutableError> {
        self.ensure_live("executable_output_dimensions")?;
        let operation: PJRT_Executable_OutputDimensions = unsafe {
            self.client.read_extra_slot(
                PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_SLOT_OFFSET,
                PjrtClientSlot::ExecutableOutputDimensions,
            )
        }?;
        let executable = self.as_ptr();
        let mut args = PJRT_Executable_OutputDimensions_Args {
            struct_size: PJRT_EXECUTABLE_OUTPUT_DIMENSIONS_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable,
            num_outputs: 0,
            dims: ptr::null(),
            dim_sizes: ptr::null(),
        };
        self.client
            .call_operation(operation, &mut args, "executable_output_dimensions")
            .map_err(PjrtExecutableError::Client)?;
        Self::validate_foreign_array(
            args.dim_sizes,
            args.num_outputs,
            "executable_output_dimensions",
            "null output dimension-size array",
        )?;
        let sizes = if args.num_outputs == 0 {
            &[][..]
        } else {
            // SAFETY: validation above checked null, alignment, and the full
            // addressable byte range before this slice is constructed.
            unsafe { std::slice::from_raw_parts(args.dim_sizes, args.num_outputs) }
        };
        let total_dims = sizes
            .iter()
            .try_fold(0usize, |total, &size| total.checked_add(size).ok_or(()))
            .map_err(|_| PjrtExecutableError::InvalidOutput {
                operation: "executable_output_dimensions",
                detail: "dimension count overflows usize",
            })?;
        let dims = copy_i64_output(args.dims, total_dims, "executable_output_dimensions")?;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(args.num_outputs).map_err(|_| {
            PjrtExecutableError::InvalidOutput {
                operation: "executable_output_dimensions",
                detail: "output count cannot be allocated",
            }
        })?;
        let mut offset = 0usize;
        for &size in sizes {
            let end = offset
                .checked_add(size)
                .ok_or(PjrtExecutableError::InvalidOutput {
                    operation: "executable_output_dimensions",
                    detail: "dimension count overflows usize",
                })?;
            let shape = &dims[offset..end];
            outputs.push(shape.to_vec());
            offset = end;
        }
        Ok(outputs)
    }

    /// Serialize this executable into caller-owned bytes.
    pub fn serialize(&self) -> Result<Vec<u8>, PjrtExecutableError> {
        self.ensure_live("executable_serialize")?;
        let operation: PJRT_Executable_Serialize = unsafe {
            self.client.read_extra_slot(
                PJRT_EXECUTABLE_SERIALIZE_SLOT_OFFSET,
                PjrtClientSlot::ExecutableSerialize,
            )
        }?;
        let mut args = PJRT_Executable_Serialize_Args {
            struct_size: PJRT_EXECUTABLE_SERIALIZE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable: self.as_ptr(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_executable: ptr::null_mut(),
            serialized_executable_deleter: None,
        };
        self.client
            .call_operation(operation, &mut args, "executable_serialize")
            .map_err(PjrtExecutableError::Client)?;
        let serialized =
            NonNull::new(args.serialized_executable).ok_or(PjrtExecutableError::InvalidOutput {
                operation: "executable_serialize",
                detail: "null serialized executable output",
            })?;
        let deleter =
            args.serialized_executable_deleter
                .ok_or(PjrtExecutableError::InvalidOutput {
                    operation: "executable_serialize",
                    detail: "null serialized executable deleter",
                })?;
        if let Err(error) = Self::validate_foreign_array(
            args.serialized_bytes.cast::<u8>(),
            args.serialized_bytes_size,
            "executable_serialize",
            "null serialized byte array",
        ) {
            // SAFETY: The successful call supplied the paired deleter and
            // opaque storage; malformed byte metadata does not transfer the
            // producer allocation to the returned value.
            unsafe { deleter(serialized.as_ptr()) };
            return Err(error);
        }
        // A null pointer is valid for an empty producer array after the
        // validation above; avoid constructing an invalid zero-length slice.
        let bytes = if args.serialized_bytes_size == 0 {
            Vec::new()
        } else {
            // SAFETY: validation checked null, alignment, and the full
            // addressable byte range before this slice is constructed.
            unsafe {
                std::slice::from_raw_parts(
                    args.serialized_bytes.cast::<u8>(),
                    args.serialized_bytes_size,
                )
                .to_vec()
            }
        };
        // SAFETY: the successful call supplied the paired deleter and opaque
        // storage. The bytes have been copied, so ownership can be released
        // before returning the independent Rust allocation.
        unsafe { deleter(serialized.as_ptr()) };
        Ok(bytes)
    }
}

impl PjrtClient {
    /// Deserialize an executable produced by the same PJRT platform and load
    /// it through this client. Input byte slices remain caller-owned.
    pub fn deserialize_and_load(
        &self,
        serialized: &[u8],
        overridden_compile_options: Option<&[u8]>,
    ) -> Result<PjrtLoadedExecutable, PjrtExecutableError> {
        let operation: PJRT_Executable_DeserializeAndLoad = unsafe {
            self.read_extra_slot(
                PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_SLOT_OFFSET,
                PjrtClientSlot::ExecutableDeserializeAndLoad,
            )
        }?;
        let destroy = PjrtLoadedExecutable::bind_destroy(self)?;
        let (options_ptr, options_size) = overridden_compile_options
            .map(|bytes| (bytes.as_ptr().cast::<c_char>(), bytes.len()))
            .unwrap_or((ptr::null(), 0));
        let mut args = PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: PJRT_EXECUTABLE_DESERIALIZE_AND_LOAD_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            serialized_executable: serialized.as_ptr().cast::<c_char>(),
            serialized_executable_size: serialized.len(),
            loaded_executable: ptr::null_mut(),
            overridden_serialized_compile_options: options_ptr,
            overridden_serialized_compile_options_size: options_size,
            load_options: ptr::null_mut(),
        };
        self.call_operation(operation, &mut args, "executable_deserialize_and_load")
            .map_err(PjrtExecutableError::Client)?;
        let loaded =
            NonNull::new(args.loaded_executable).ok_or(PjrtExecutableError::InvalidOutput {
                operation: "executable_deserialize_and_load",
                detail: "null loaded executable output",
            })?;
        // SAFETY: The destroy operation was prevalidated before the native
        // allocation, and success transfers this non-null output to Rust.
        unsafe { PjrtLoadedExecutable::from_raw_with_destroy(self, loaded.as_ptr(), destroy) }
    }
}

impl Drop for PjrtExecutable {
    fn drop(&mut self) {
        let Some(executable) = self.executable.take() else {
            return;
        };
        let mut args = PJRT_Executable_Destroy_Args {
            struct_size: PJRT_EXECUTABLE_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable: executable.as_ptr(),
        };
        // SAFETY: The handle was adopted from this client's API and retains
        // the client/API lease through this final foreign call.
        let raw = unsafe { (self.destroy)(&mut args) };
        if let Err(error) = self.client.convert_operation_result(raw) {
            eprintln!("fatal PJRT_Executable_Destroy error: {error}");
            std::process::abort();
        }
    }
}

impl PjrtLoadedExecutable {
    fn bind_destroy(
        client: &PjrtClient,
    ) -> Result<PJRT_LoadedExecutable_Destroy, PjrtExecutableError> {
        // SAFETY: The caller uses the pinned API slot and exact C signature.
        unsafe {
            client
                .read_extra_slot(
                    PJRT_LOADED_EXECUTABLE_DESTROY_SLOT_OFFSET,
                    PjrtClientSlot::LoadedExecutableDestroy,
                )
                .map_err(Into::into)
        }
    }

    fn bind_execute(
        client: &PjrtClient,
    ) -> Result<PJRT_LoadedExecutable_Execute, PjrtExecutableError> {
        // SAFETY: The caller uses the pinned API slot and exact C signature.
        unsafe {
            client
                .read_extra_slot(
                    PJRT_LOADED_EXECUTABLE_EXECUTE_SLOT_OFFSET,
                    PjrtClientSlot::LoadedExecutableExecute,
                )
                .map_err(Into::into)
        }
    }

    fn bind_get_executable(
        client: &PjrtClient,
    ) -> Result<PJRT_LoadedExecutable_GetExecutable, PjrtExecutableError> {
        unsafe {
            client
                .read_extra_slot(
                    PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_SLOT_OFFSET,
                    PjrtClientSlot::LoadedExecutableGetExecutable,
                )
                .map_err(Into::into)
        }
    }

    fn bind_addressable_devices(
        client: &PjrtClient,
    ) -> Result<PJRT_LoadedExecutable_AddressableDevices, PjrtExecutableError> {
        // SAFETY: The caller uses the pinned API slot and exact C signature.
        unsafe {
            client
                .read_extra_slot(
                    PJRT_LOADED_EXECUTABLE_ADDRESSABLE_DEVICES_SLOT_OFFSET,
                    PjrtClientSlot::LoadedExecutableAddressableDevices,
                )
                .map_err(Into::into)
        }
    }

    /// Adopt a loaded executable returned by this client's compile operation.
    /// Ownership transfers only on success; on error the caller retains raw
    /// ownership. The native implementation must not unwind through PJRT.
    ///
    /// # Safety
    ///
    /// `executable` must be a live, uniquely owned loaded executable returned
    /// by `client` and must remain valid until this handle destroys it.
    pub unsafe fn from_raw(
        client: &PjrtClient,
        executable: *mut PJRT_LoadedExecutable,
    ) -> Result<Self, PjrtExecutableError> {
        let executable =
            NonNull::new(executable).ok_or(PjrtExecutableError::NullLoadedExecutable)?;
        let destroy = Self::bind_destroy(client)?;
        // SAFETY: The destroy operation was validated against this client's
        // live API table and ownership is forwarded unchanged.
        unsafe { Self::from_raw_with_destroy(client, executable.as_ptr(), destroy) }
    }

    unsafe fn from_raw_with_destroy(
        client: &PjrtClient,
        executable: *mut PJRT_LoadedExecutable,
        destroy: PJRT_LoadedExecutable_Destroy,
    ) -> Result<Self, PjrtExecutableError> {
        let executable =
            NonNull::new(executable).ok_or(PjrtExecutableError::NullLoadedExecutable)?;
        Ok(Self {
            client: client.clone_handle(),
            destroy,
            executable: Cell::new(Some(executable)),
            cached_num_outputs: OnceLock::new(),
            cached_execute: OnceLock::new(),
            cached_buffer_ops: OnceLock::new(),
            cached_event_ops: OnceLock::new(),
            _not_send_sync: PhantomData,
        })
    }

    pub fn as_ptr(&self) -> *mut PJRT_LoadedExecutable {
        self.executable
            .get()
            .map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub fn destroy(self) {
        drop(self);
    }

    /// Construct an owned executable metadata handle from this loaded
    /// executable. Both callbacks are validated before the native call so a
    /// malformed API table cannot leave an unowned executable behind.
    pub fn get_executable(&self) -> Result<PjrtExecutable, PjrtExecutableError> {
        let loaded_executable = self.as_ptr();
        if loaded_executable.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_get_executable",
                detail: "loaded executable has already been destroyed",
            });
        }
        let get_executable = Self::bind_get_executable(&self.client)?;
        let destroy = PjrtExecutable::bind_destroy(&self.client)?;
        let mut args = PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: PJRT_LOADED_EXECUTABLE_GET_EXECUTABLE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            loaded_executable,
            executable: ptr::null_mut(),
        };
        self.client
            .call_operation(
                get_executable,
                &mut args,
                "loaded_executable_get_executable",
            )
            .map_err(PjrtExecutableError::Client)?;
        let executable =
            NonNull::new(args.executable).ok_or(PjrtExecutableError::InvalidOutput {
                operation: "loaded_executable_get_executable",
                detail: "null executable output",
            })?;
        // SAFETY: The destroy callback was prevalidated and native success
        // transfers ownership of the non-null output to this handle.
        unsafe { PjrtExecutable::from_raw_with_destroy(&self.client, executable.as_ptr(), destroy) }
    }

    /// Return the addressable devices on which this loaded executable runs.
    ///
    /// PJRT owns the returned pointer array for the loaded-executable
    /// lifetime. This method borrows it during the call and copies the device
    /// pointers into cached Rust handles; the device objects are not destroyed
    /// by this operation.
    pub fn addressable_devices(&self) -> Result<Vec<PjrtDevice>, PjrtExecutableError> {
        if self.as_ptr().is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_addressable_devices",
                detail: "loaded executable has already been destroyed",
            });
        }
        let operation = Self::bind_addressable_devices(&self.client)?;
        let mut args = PJRT_LoadedExecutable_AddressableDevices_Args {
            struct_size: PJRT_LOADED_EXECUTABLE_ADDRESSABLE_DEVICES_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable: self.as_ptr(),
            addressable_devices: ptr::null(),
            num_addressable_devices: 0,
        };
        self.client
            .call_operation(
                operation,
                &mut args,
                "loaded_executable_addressable_devices",
            )
            .map_err(PjrtExecutableError::Client)?;
        self.client
            .device_handles_from_raw(
                args.addressable_devices,
                args.num_addressable_devices,
                "loaded_executable_addressable_devices",
            )
            .map_err(PjrtExecutableError::Client)
    }

    fn cached_buffer_operations(&self) -> Result<PjrtBufferOperations, PjrtExecutableError> {
        if let Some(&ops) = self.cached_buffer_ops.get() {
            Ok(ops)
        } else {
            let ops = PjrtBuffer::bind_operations(&self.client)?;
            let _ = self.cached_buffer_ops.set(ops);
            Ok(ops)
        }
    }

    fn cached_event_operations(&self) -> Result<PjrtEventOperations, PjrtExecutableError> {
        if let Some(&ops) = self.cached_event_ops.get() {
            Ok(ops)
        } else {
            let ops = PjrtEvent::bind_operations(&self.client)?;
            let _ = self.cached_event_ops.set(ops);
            Ok(ops)
        }
    }

    fn cached_execute_fn(&self) -> Result<PJRT_LoadedExecutable_Execute, PjrtExecutableError> {
        if let Some(&fn_ptr) = self.cached_execute.get() {
            Ok(fn_ptr)
        } else {
            let fn_ptr = Self::bind_execute(&self.client)?;
            let _ = self.cached_execute.set(fn_ptr);
            Ok(fn_ptr)
        }
    }

    /// Execute with caller-owned pointer matrices and adopt successful outputs.
    ///
    /// `output_lists` contains one caller-owned row per device. Each row must
    /// contain exactly `num_outputs` entries and must be null-filled
    /// before the call. On success every returned buffer, and every completion
    /// event when requested, is adopted into the result. On native error all
    /// output fields are ignored, as required by PJRT; the caller retains the
    /// input/output storage and must not inspect native error fields.
    ///
    /// # Safety
    ///
    /// Every pointer and pointed-to array must satisfy the pinned PJRT ABI for
    /// the duration of the call. Input buffers, options, output storage, and
    /// non-donatable index storage must remain valid for the call. Send/recv
    /// callback functions and their callback state, plus HLO output callback
    /// functions, infos, and state, must outlive the execution as required by
    /// PJRT; send/recv info lists themselves need only remain valid for the
    /// call. Native execution must not unwind through C, and the caller must
    /// satisfy any callback threading requirements. `num_outputs` is caller-
    /// supplied executable metadata (this binding does not query native arity)
    /// and every output row must have that length.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute_raw(
        &self,
        options: *mut PJRT_ExecuteOptions,
        argument_lists: *const *const *mut PJRT_Buffer,
        num_devices: usize,
        num_args: usize,
        num_outputs: usize,
        output_lists: &mut [Vec<*mut PJRT_Buffer>],
        mut device_complete_events: Option<&mut [*mut PJRT_Event]>,
        execute_device: *mut PJRT_Device,
    ) -> Result<PjrtExecuteResult, PjrtExecutableError> {
        if self.as_ptr().is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "loaded executable has already been destroyed",
            });
        }
        if output_lists.len() != num_devices {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "output list count does not match num_devices",
            });
        }
        if num_devices != 0 && argument_lists.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "nonzero num_devices with null argument_lists",
            });
        }
        for row in output_lists.iter() {
            if row.len() != num_outputs {
                return Err(PjrtExecutableError::InvalidInput {
                    operation: "loaded_executable_execute",
                    detail: "output row length does not match executable output arity",
                });
            }
            if row.iter().any(|buffer| !buffer.is_null()) {
                return Err(PjrtExecutableError::InvalidInput {
                    operation: "loaded_executable_execute",
                    detail: "output lists must be null-filled before execution",
                });
            }
        }
        if let Some(events) = device_complete_events.as_deref() {
            if events.len() != num_devices {
                return Err(PjrtExecutableError::InvalidInput {
                    operation: "loaded_executable_execute",
                    detail: "completion event count does not match num_devices",
                });
            }
            if events.iter().any(|event| !event.is_null()) {
                return Err(PjrtExecutableError::InvalidInput {
                    operation: "loaded_executable_execute",
                    detail: "completion events must be null-filled before execution",
                });
            }
        }

        // Validate every output destructor before allowing the plugin to
        // allocate execution results. Cache immutable per-client bindings once
        // on this executable to avoid re-reading API slots every call.
        let buffer_operations = self.cached_buffer_operations()?;
        let event_operations = if device_complete_events.is_some() {
            Some(self.cached_event_operations()?)
        } else {
            None
        };
        let execute = self.cached_execute_fn()?;
        let mut single_output_ptr = [ptr::null_mut()];
        let mut output_ptrs_vec: Vec<*mut *mut PJRT_Buffer>;
        let output_lists_ptr = if let [only_row] = output_lists {
            single_output_ptr[0] = only_row.as_mut_ptr();
            single_output_ptr.as_mut_ptr()
        } else {
            output_ptrs_vec = output_lists.iter_mut().map(Vec::as_mut_ptr).collect();
            output_ptrs_vec.as_mut_ptr()
        };
        let events_ptr = device_complete_events
            .as_deref_mut()
            .map_or(ptr::null_mut(), <[*mut PJRT_Event]>::as_mut_ptr);
        let mut args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: PJRT_LOADED_EXECUTABLE_EXECUTE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable: self.as_ptr(),
            options,
            argument_lists,
            num_devices,
            num_args,
            output_lists: output_lists_ptr,
            device_complete_events: events_ptr,
            execute_device,
        };
        let result = self
            .client
            .call_operation(execute, &mut args, "loaded_executable_execute");
        if let Err(error) = result {
            // PJRT does not transfer ownership of output fields on failure.
            return Err(PjrtExecutableError::Client(error));
        }

        let raw_events = device_complete_events.as_deref();
        let total_outputs = num_devices.saturating_mul(num_outputs);
        let malformed = has_null_or_duplicate_ptrs(
            total_outputs,
            output_lists.iter().flat_map(|row| row.iter()).copied(),
        ) || raw_events.is_some_and(|events| {
            has_null_or_duplicate_ptrs(events.len(), events.iter().copied())
        });
        if malformed {
            destroy_raw_outputs(
                &self.client,
                buffer_operations,
                event_operations,
                output_lists,
                raw_events,
            );
            return Err(PjrtExecutableError::InvalidOutput {
                operation: "loaded_executable_execute",
                detail: "successful execution returned null or duplicate output handles",
            });
        }

        let outputs = output_lists
            .iter()
            .map(|row| {
                row.iter()
                    .map(|buffer| unsafe {
                        PjrtBuffer::from_raw_with_operations(
                            &self.client,
                            *buffer,
                            buffer_operations,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let device_complete_events = raw_events
            .map(|events| {
                events
                    .iter()
                    .map(|event| unsafe {
                        PjrtEvent::from_raw_with_operations(
                            &self.client,
                            *event,
                            event_operations.expect("event operations for event outputs"),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Ok(PjrtExecuteResult {
            outputs,
            device_complete_events,
        })
    }

    /// Query executable output arity, allocate null-filled output storage, and
    /// execute through [`Self::execute_raw`]. The native options and argument
    /// pointers retain the same lifetime and asynchronous-safety obligations
    /// as the lower-level method.
    ///
    /// # Safety
    ///
    /// The `options` pointer, argument/output pointer matrices, and callback
    /// info arrays must remain valid for the native call. Callback functions,
    /// callback infos, and their captured state must remain valid until the
    /// asynchronous execution completes, as required by [`Self::execute_raw`].
    /// `num_devices` and `num_args` must describe the caller-owned matrices;
    /// `execute_device` must remain valid for the native call.
    /// Fast path for single-device, single-output execution without allocating
    /// nested output vectors.
    ///
    /// # Safety
    /// Same requirements as [`Self::execute_with_outputs_raw`].
    pub unsafe fn execute_single_output_raw(
        &self,
        options: *mut PJRT_ExecuteOptions,
        argument_lists: *const *const *mut PJRT_Buffer,
        num_args: usize,
        execute_device: *mut PJRT_Device,
    ) -> Result<PjrtBuffer, PjrtExecutableError> {
        let (buffer, _) = unsafe {
            self.execute_single_output_impl(options, argument_lists, num_args, execute_device, false)?
        };
        Ok(buffer)
    }

    /// Synchronous single-device, single-output execution that awaits
    /// `device_complete_events` directly, avoiding a separate
    /// `PJRT_Buffer_ReadyEvent` call.
    ///
    /// # Safety
    /// Same requirements as [`Self::execute_with_outputs_raw`].
    pub unsafe fn execute_single_output_sync_raw(
        &self,
        options: *mut PJRT_ExecuteOptions,
        argument_lists: *const *const *mut PJRT_Buffer,
        num_args: usize,
        execute_device: *mut PJRT_Device,
    ) -> Result<PjrtBuffer, PjrtExecutableError> {
        let (buffer, event) = unsafe {
            self.execute_single_output_impl(options, argument_lists, num_args, execute_device, true)?
        };
        if let Some(event) = event {
            event.await_ready().map_err(PjrtExecutableError::from)?;
        }
        Ok(buffer)
    }

    unsafe fn execute_single_output_impl(
        &self,
        options: *mut PJRT_ExecuteOptions,
        argument_lists: *const *const *mut PJRT_Buffer,
        num_args: usize,
        execute_device: *mut PJRT_Device,
        request_event: bool,
    ) -> Result<(PjrtBuffer, Option<PjrtEvent>), PjrtExecutableError> {
        if self.as_ptr().is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "loaded executable has already been destroyed",
            });
        }
        if argument_lists.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "nonzero num_devices with null argument_lists",
            });
        }
        let buffer_operations = self.cached_buffer_operations()?;
        let event_operations = if request_event {
            Some(self.cached_event_operations()?)
        } else {
            None
        };
        let execute = self.cached_execute_fn()?;
        let mut output_row: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
        let mut output_lists_ptrs: [*mut *mut PJRT_Buffer; 1] = [output_row.as_mut_ptr()];
        let mut event_slot: [*mut PJRT_Event; 1] = [ptr::null_mut()];
        let events_ptr = if request_event {
            event_slot.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let mut args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: PJRT_LOADED_EXECUTABLE_EXECUTE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable: self.as_ptr(),
            options,
            argument_lists,
            num_devices: 1,
            num_args,
            output_lists: output_lists_ptrs.as_mut_ptr(),
            device_complete_events: events_ptr,
            execute_device,
        };
        self.client
            .call_operation(execute, &mut args, "loaded_executable_execute")
            .map_err(PjrtExecutableError::Client)?;
        let event = if let Some(ops) = event_operations {
            if event_slot[0].is_null() {
                if !output_row[0].is_null() {
                    unsafe {
                        PjrtBuffer::destroy_raw_with_operations(
                            &self.client,
                            output_row[0],
                            buffer_operations,
                        );
                    }
                }
                return Err(PjrtExecutableError::InvalidOutput {
                    operation: "loaded_executable_execute",
                    detail: "successful execution returned null completion event",
                });
            }
            Some(unsafe { PjrtEvent::from_raw_with_operations(&self.client, event_slot[0], ops)? })
        } else {
            None
        };
        if output_row[0].is_null() {
            return Err(PjrtExecutableError::InvalidOutput {
                operation: "loaded_executable_execute",
                detail: "successful execution returned null or duplicate output handles",
            });
        }
        // SAFETY: `output_row[0]` is a non-null uniquely owned buffer
        // returned by a successful native execute call, and
        // `buffer_operations` was validated against this client's API table.
        let buffer = unsafe {
            PjrtBuffer::from_raw_with_operations(&self.client, output_row[0], buffer_operations)
                .map_err(PjrtExecutableError::from)?
        };
        Ok((buffer, event))
    }

    pub unsafe fn execute_with_outputs_raw(
        &self,
        options: *mut PJRT_ExecuteOptions,
        argument_lists: *const *const *mut PJRT_Buffer,
        num_devices: usize,
        num_args: usize,
        request_device_complete_events: bool,
        execute_device: *mut PJRT_Device,
    ) -> Result<PjrtExecuteResult, PjrtExecutableError> {
        if self.as_ptr().is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "loaded executable has already been destroyed",
            });
        }
        let num_outputs = if let Some(&n) = self.cached_num_outputs.get() {
            n
        } else {
            let n = self.get_executable()?.num_outputs()?;
            let _ = self.cached_num_outputs.set(n);
            n
        };
        if num_devices == 1 && num_outputs == 1 && !request_device_complete_events {
            // SAFETY: forwarded from caller's `execute_with_outputs_raw` contract.
            let buffer = unsafe {
                self.execute_single_output_raw(options, argument_lists, num_args, execute_device)?
            };
            return Ok(PjrtExecuteResult {
                outputs: vec![vec![buffer]],
                device_complete_events: None,
            });
        }
        let mut output_lists = Vec::new();
        output_lists.try_reserve_exact(num_devices).map_err(|_| {
            PjrtExecutableError::InvalidInput {
                operation: "loaded_executable_execute",
                detail: "output row allocation exceeds available capacity",
            }
        })?;
        for _ in 0..num_devices {
            let mut row = Vec::new();
            row.try_reserve_exact(num_outputs)
                .map_err(|_| PjrtExecutableError::InvalidInput {
                    operation: "loaded_executable_execute",
                    detail: "output allocation exceeds available capacity",
                })?;
            row.resize(num_outputs, ptr::null_mut());
            output_lists.push(row);
        }
        let mut device_complete_events = if request_device_complete_events {
            let mut events = Vec::new();
            events.try_reserve_exact(num_devices).map_err(|_| {
                PjrtExecutableError::InvalidInput {
                    operation: "loaded_executable_execute",
                    detail: "completion event allocation exceeds available capacity",
                }
            })?;
            events.resize(num_devices, ptr::null_mut());
            Some(events)
        } else {
            None
        };
        // SAFETY: The caller supplies the same raw PJRT inputs required by
        // `execute_raw`; this helper only owns the newly allocated outputs.
        unsafe {
            self.execute_raw(
                options,
                argument_lists,
                num_devices,
                num_args,
                num_outputs,
                &mut output_lists,
                device_complete_events.as_deref_mut(),
                execute_device,
            )
        }
    }
}

fn has_null_or_duplicate_ptrs<T>(count: usize, mut ptrs: impl Iterator<Item = *mut T>) -> bool {
    const STACK_CAP: usize = 16;
    if count <= 1 {
        return ptrs.any(|p| p.is_null());
    }
    if count <= STACK_CAP {
        let mut seen = [0usize; STACK_CAP];
        let mut len = 0usize;
        for ptr in ptrs {
            if ptr.is_null() {
                return true;
            }
            let addr = ptr as usize;
            if seen[..len].contains(&addr) {
                return true;
            }
            seen[len] = addr;
            len += 1;
        }
        return false;
    }
    let mut seen = HashSet::with_capacity(count);
    for ptr in ptrs {
        if ptr.is_null() || !seen.insert(ptr as usize) {
            return true;
        }
    }
    false
}

fn destroy_raw_outputs(
    client: &PjrtClient,
    buffer_operations: PjrtBufferOperations,
    event_operations: Option<PjrtEventOperations>,
    output_lists: &[Vec<*mut PJRT_Buffer>],
    events: Option<&[*mut PJRT_Event]>,
) {
    let mut seen = HashSet::new();
    for buffer in output_lists.iter().flat_map(|row| row.iter()).copied() {
        if !buffer.is_null() && seen.insert(buffer as usize) {
            // SAFETY: The successful call transferred each non-null output;
            // duplicate suppression prevents double-destroy on malformed data.
            unsafe { PjrtBuffer::destroy_raw_with_operations(client, buffer, buffer_operations) };
        }
    }
    let Some(event_operations) = event_operations else {
        return;
    };
    let mut seen = HashSet::new();
    for event in events.into_iter().flatten().copied() {
        if !event.is_null() && seen.insert(event as usize) {
            // SAFETY: The successful call transferred each non-null event.
            unsafe { PjrtEvent::destroy_raw_with_operations(client, event, event_operations) };
        }
    }
}

impl Drop for PjrtLoadedExecutable {
    fn drop(&mut self) {
        let Some(executable) = self.executable.take() else {
            return;
        };
        let mut args = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: PJRT_LOADED_EXECUTABLE_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            executable: executable.as_ptr(),
        };
        // SAFETY: The handle was adopted from this client's API and retains
        // the client/API lease through this final foreign call.
        let raw = unsafe { (self.destroy)(&mut args) };
        if let Err(error) = self.client.convert_operation_result(raw) {
            eprintln!("fatal PJRT_LoadedExecutable_Destroy error: {error}");
            std::process::abort();
        }
    }
}

impl PjrtClient {
    /// Compile a caller-provided serialized program and return its owned
    /// loaded-executable handle. No code or compile options are copied or
    /// interpreted by this adapter.
    ///
    /// # Safety
    ///
    /// `program` and all byte ranges it references must remain valid and
    /// immutable for the duration of the native call. `compile_options` may
    /// be null only when its size is zero; otherwise it must reference that
    /// many valid serialized bytes. The returned handle retains this client.
    pub unsafe fn compile_raw(
        &self,
        program: *const PJRT_Program,
        compile_options: *const c_char,
        compile_options_size: usize,
    ) -> Result<PjrtLoadedExecutable, PjrtExecutableError> {
        let program_ref = unsafe { program.as_ref() }.ok_or(PjrtExecutableError::InvalidInput {
            operation: "client_compile",
            detail: "null program pointer",
        })?;
        if program_ref.struct_size < PJRT_PROGRAM_STRUCT_SIZE {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "client_compile",
                detail: "program struct_size is smaller than the pinned prefix",
            });
        }
        if program_ref.code_size != 0 && program_ref.code.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "client_compile",
                detail: "nonzero code_size with null code pointer",
            });
        }
        if program_ref.format_size != 0 && program_ref.format.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "client_compile",
                detail: "nonzero format_size with null format pointer",
            });
        }
        if compile_options_size != 0 && compile_options.is_null() {
            return Err(PjrtExecutableError::InvalidInput {
                operation: "client_compile",
                detail: "nonzero compile_options_size with null pointer",
            });
        }
        // Prevalidate both the compile callback and destruction callback before
        // the native compiler is allowed to allocate a loaded executable.
        let compile: PJRT_Client_Compile = unsafe {
            self.read_extra_slot(PJRT_CLIENT_COMPILE_SLOT_OFFSET, PjrtClientSlot::Compile)
        }?;
        let destroy = PjrtLoadedExecutable::bind_destroy(self)?;
        let mut args = PJRT_Client_Compile_Args {
            struct_size: PJRT_CLIENT_COMPILE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            client: self.as_ptr(),
            program,
            compile_options,
            compile_options_size,
            executable: ptr::null_mut(),
        };
        let result = self.call_operation(compile, &mut args, "client_compile");
        if let Err(error) = result {
            // PJRT does not transfer output ownership on native failure.
            return Err(PjrtExecutableError::Client(error));
        }
        let executable =
            NonNull::new(args.executable).ok_or(PjrtExecutableError::InvalidOutput {
                operation: "client_compile",
                detail: "null loaded executable output",
            })?;
        // SAFETY: Destruction was prevalidated and success transfers the
        // native output into this non-Send owner.
        unsafe { PjrtLoadedExecutable::from_raw_with_destroy(self, executable.as_ptr(), destroy) }
    }
}
