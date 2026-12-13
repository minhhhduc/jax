//! Raw PJRT compilation and loaded-executable ownership bindings.
//!
//! This module forwards caller-provided program and serialized compile-option
//! bytes without constructing protobufs or selecting a compiler backend.

use core::ffi::c_char;
use core::fmt;
use core::marker::PhantomData;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use std::cell::Cell;

use crate::pjrt_c_api::PJRT_API_PREFIX_SIZE;
use crate::pjrt_client::{PJRT_Client, PjrtClient, PjrtClientError, PjrtClientSlot};
use crate::pjrt_error::{PJRT_Error, PJRT_Extension_Base};

/// Opaque loaded executable owned by a PJRT client.
#[repr(C)]
pub struct PJRT_LoadedExecutable {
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

#[allow(non_camel_case_types)]
type PJRT_Client_Compile = unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
type PJRT_LoadedExecutable_Destroy =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error;

pub const PJRT_PROGRAM_STRUCT_SIZE: usize =
    offset_of!(PJRT_Program, format_size) + size_of::<usize>();
pub const PJRT_CLIENT_COMPILE_ARGS_SIZE: usize =
    offset_of!(PJRT_Client_Compile_Args, executable) + size_of::<*mut PJRT_LoadedExecutable>();
pub const PJRT_LOADED_EXECUTABLE_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_LoadedExecutable_Destroy_Args, executable)
        + size_of::<*mut PJRT_LoadedExecutable>();

pub const PJRT_CLIENT_COMPILE_SLOT_OFFSET: usize = PJRT_API_PREFIX_SIZE + 20 * size_of::<usize>();
pub const PJRT_LOADED_EXECUTABLE_DESTROY_SLOT_OFFSET: usize =
    PJRT_API_PREFIX_SIZE + 50 * size_of::<usize>();

#[derive(Debug)]
pub enum PjrtExecutableError {
    Client(PjrtClientError),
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
            _ => None,
        }
    }
}

impl From<PjrtClientError> for PjrtExecutableError {
    fn from(error: PjrtClientError) -> Self {
        Self::Client(error)
    }
}

/// A non-`Send`, non-`Sync` loaded executable retaining its client/API lease.
pub struct PjrtLoadedExecutable {
    client: PjrtClient,
    destroy: PJRT_LoadedExecutable_Destroy,
    executable: Cell<Option<NonNull<PJRT_LoadedExecutable>>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtLoadedExecutable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtLoadedExecutable")
            .field("executable", &self.as_ptr())
            .finish_non_exhaustive()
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
