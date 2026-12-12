//! Python-free transport for errors returned by the PJRT C API.
//!
//! This module intentionally consumes only the three error slots in a PJRT
//! API table.  The loader validates the version prefix, while [`error_api`]
//! has a stronger, operation-specific safety contract: the caller must also
//! prove that the table is readable through byte 64 and that the three slots
//! contain callable, non-unwinding C functions for the borrow's duration.

use core::fmt;
use core::marker::PhantomData;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};

use crate::pjrt_c_api::PJRT_API_PREFIX_SIZE;
use crate::pjrt_loader::PjrtApi;

/// Opaque native error object from the PJRT C API. Its layout is intentionally
/// never inspected by this adapter; only pointers cross the boundary.
#[allow(non_camel_case_types)]
#[repr(C)]
pub struct PJRT_Error {
    _private: [u8; 0],
}

/// Opaque extension pointer in PJRT argument records.
#[allow(non_camel_case_types)]
#[repr(C)]
pub struct PJRT_Extension_Base {
    _private: [u8; 0],
}

/// C-layout arguments for `PJRT_Error_Destroy`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Error_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *mut PJRT_Error,
}

/// C-layout arguments for `PJRT_Error_Message`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Error_Message_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *const PJRT_Error,
    pub message: *const core::ffi::c_char,
    pub message_size: usize,
}

/// C-layout arguments for `PJRT_Error_GetCode`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Error_GetCode_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *const PJRT_Error,
    /// The C enum is deliberately represented as a raw `i32`.  Producers may
    /// return values newer than this header's known set.
    pub code: i32,
}

/// PJRT error destroy callback ABI.
#[allow(non_camel_case_types)]
pub type PJRT_Error_Destroy = unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args);
/// PJRT error message callback ABI.
#[allow(non_camel_case_types)]
pub type PJRT_Error_Message = unsafe extern "C" fn(*mut PJRT_Error_Message_Args);
/// PJRT error code callback ABI.
#[allow(non_camel_case_types)]
pub type PJRT_Error_GetCode = unsafe extern "C" fn(*mut PJRT_Error_GetCode_Args) -> *mut PJRT_Error;

/// `PJRT_STRUCT_SIZE(PJRT_Error_Destroy_Args, error)`.
pub const PJRT_ERROR_DESTROY_ARGS_SIZE: usize =
    offset_of!(PJRT_Error_Destroy_Args, error) + size_of::<*mut PJRT_Error>();
/// `PJRT_STRUCT_SIZE(PJRT_Error_Message_Args, message_size)`.
pub const PJRT_ERROR_MESSAGE_ARGS_SIZE: usize =
    offset_of!(PJRT_Error_Message_Args, message_size) + size_of::<usize>();
/// `PJRT_STRUCT_SIZE(PJRT_Error_GetCode_Args, code)`.
///
/// This is intentionally 28 bytes on the pinned 64-bit ABI, rather than
/// `size_of::<PJRT_Error_GetCode_Args>()` (32 bytes including tail padding).
pub const PJRT_ERROR_GET_CODE_ARGS_SIZE: usize =
    offset_of!(PJRT_Error_GetCode_Args, code) + size_of::<i32>();

const DESTROY_SLOT_OFFSET: usize = PJRT_API_PREFIX_SIZE;
const MESSAGE_SLOT_OFFSET: usize = DESTROY_SLOT_OFFSET + size_of::<usize>();
const GET_CODE_SLOT_OFFSET: usize = MESSAGE_SLOT_OFFSET + size_of::<usize>();
/// Byte extent required before the three error function pointers may be read.
pub const PJRT_ERROR_API_END: usize = GET_CODE_SLOT_OFFSET + size_of::<usize>();

/// Which error API-table slot was requested.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PjrtErrorSlot {
    Destroy,
    Message,
    GetCode,
}

impl fmt::Display for PjrtErrorSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Destroy => "PJRT_Error_Destroy",
            Self::Message => "PJRT_Error_Message",
            Self::GetCode => "PJRT_Error_GetCode",
        })
    }
}

/// Failure while constructing the error operation view.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtErrorApiError {
    /// The loader-reported table extent does not cover this slot.
    SlotNotCovered {
        slot: PjrtErrorSlot,
        reported: usize,
        required: usize,
    },
    /// A covered slot contained a null function pointer.
    NullFunctionPointer { slot: PjrtErrorSlot },
}

impl fmt::Display for PjrtErrorApiError {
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
        }
    }
}

impl std::error::Error for PjrtErrorApiError {}

/// Build an error-operation view over a validated API table.
///
/// # Safety
///
/// In addition to the loader's prefix contract, the caller must guarantee
/// that `api`'s foreign table remains aligned and physically readable through
/// byte [`PJRT_ERROR_API_END`] for the returned borrow, and that each covered
/// slot has exactly the declared non-unwinding C function signature and stays
/// callable while the owning library remains loaded.  A large reported size
/// alone is not proof of physical readability.  The view retains no table
/// reference, so this stronger guarantee must remain true for every operation
/// performed through it.
pub unsafe fn error_api<'api, 'owner>(
    api: &'api PjrtApi<'owner>,
) -> Result<PjrtErrorApi<'api, 'owner>, PjrtErrorApiError> {
    let reported = api.metadata().reported_size;
    let destroy = unsafe {
        read_slot::<Option<PJRT_Error_Destroy>>(
            api,
            DESTROY_SLOT_OFFSET,
            DESTROY_SLOT_OFFSET + size_of::<PJRT_Error_Destroy>(),
            PjrtErrorSlot::Destroy,
            reported,
        )?
    }
    .ok_or(PjrtErrorApiError::NullFunctionPointer {
        slot: PjrtErrorSlot::Destroy,
    })?;
    let message = unsafe {
        read_slot::<Option<PJRT_Error_Message>>(
            api,
            MESSAGE_SLOT_OFFSET,
            MESSAGE_SLOT_OFFSET + size_of::<PJRT_Error_Message>(),
            PjrtErrorSlot::Message,
            reported,
        )?
    }
    .ok_or(PjrtErrorApiError::NullFunctionPointer {
        slot: PjrtErrorSlot::Message,
    })?;
    let get_code = unsafe {
        read_slot::<Option<PJRT_Error_GetCode>>(
            api,
            GET_CODE_SLOT_OFFSET,
            GET_CODE_SLOT_OFFSET + size_of::<PJRT_Error_GetCode>(),
            PjrtErrorSlot::GetCode,
            reported,
        )?
    }
    .ok_or(PjrtErrorApiError::NullFunctionPointer {
        slot: PjrtErrorSlot::GetCode,
    })?;
    Ok(PjrtErrorApi {
        destroy,
        message,
        get_code,
        _owner: PhantomData,
        _not_send_sync: PhantomData,
    })
}

unsafe fn read_slot<T: Copy>(
    api: &PjrtApi<'_>,
    offset: usize,
    required: usize,
    slot: PjrtErrorSlot,
    reported: usize,
) -> Result<T, PjrtErrorApiError> {
    if reported < required {
        return Err(PjrtErrorApiError::SlotNotCovered {
            slot,
            reported,
            required,
        });
    }
    // SAFETY: `error_api` requires readable table bytes through the complete
    // error prefix; this read is within that caller-provided range.
    let pointer = unsafe { (api.as_ptr().cast::<u8>().add(offset)).cast::<T>() };
    // SAFETY: The same contract guarantees an aligned, initialized function
    // pointer slot with the exact T ABI.
    let function = unsafe { ptr::read(pointer) };
    Ok(function)
}

/// A copy of the three error callbacks tied to the API/library borrow.
#[derive(Clone, Copy)]
pub struct PjrtErrorApi<'api, 'owner> {
    destroy: PJRT_Error_Destroy,
    message: PJRT_Error_Message,
    get_code: PJRT_Error_GetCode,
    _owner: PhantomData<&'api PjrtApi<'owner>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtErrorApi<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtErrorApi").finish_non_exhaustive()
    }
}

impl<'api, 'owner> PjrtErrorApi<'api, 'owner> {
    /// Adopt a non-null error returned by one of this view's callbacks.
    ///
    /// # Safety
    ///
    /// `raw` must be the exact pointer returned by this view's PJRT operation,
    /// allocated according to the same native API table. It must not already
    /// be owned by another guard and must remain valid until dropped.
    pub unsafe fn from_raw(
        &self,
        raw: *mut PJRT_Error,
    ) -> Result<PjrtOwnedError<'api, 'owner>, PjrtErrorConversionError> {
        unsafe { PjrtOwnedError::from_raw(*self, raw) }
    }

    /// Convert the nullable result convention used by PJRT operations:
    /// null is success (`Ok(None)`), while a non-null pointer is converted and
    /// destroyed through this exact API table.
    ///
    /// # Safety
    ///
    /// A non-null pointer must be returned by a PJRT operation using this
    /// exact API table and must not be owned elsewhere.
    pub unsafe fn convert_result(
        &self,
        raw: *mut PJRT_Error,
    ) -> Result<Option<NativePjrtError>, PjrtErrorConversionError> {
        if raw.is_null() {
            Ok(None)
        } else {
            unsafe { self.convert_raw(raw).map(Some) }
        }
    }

    /// Convert a non-null primary error into owned Rust data, destroying the
    /// native primary exactly once after all borrowed details are copied.
    ///
    /// # Safety
    ///
    /// The pointer must be returned by a PJRT operation using this exact API
    /// table and must not be owned elsewhere.
    pub unsafe fn convert_raw(
        &self,
        raw: *mut PJRT_Error,
    ) -> Result<NativePjrtError, PjrtErrorConversionError> {
        let primary = unsafe { self.from_raw(raw)? };
        let message = unsafe { copy_message(self.message, primary.raw.as_ptr()) }?;

        let mut code_args = PJRT_Error_GetCode_Args {
            struct_size: PJRT_ERROR_GET_CODE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            error: primary.raw.as_ptr(),
            code: 0,
        };
        // SAFETY: `primary` is live and this callback came from its exact API.
        let secondary_raw = unsafe { (self.get_code)(&mut code_args) };
        let (code, code_diagnostic) = if secondary_raw.is_null() {
            (NativePjrtErrorCode::from_raw(code_args.code), None)
        } else {
            // SAFETY: The C callback returns a newly-owned error from this
            // same API table. We only read its message; no recursive GetCode.
            let secondary = unsafe { self.from_raw(secondary_raw)? };
            // A secondary diagnostic is best effort.  If copying its message
            // fails, retain that failure as owned diagnostic data while the
            // primary message and code-unavailable state remain intact.
            let diagnostic = match unsafe { copy_message(self.message, secondary.raw.as_ptr()) } {
                Ok(message) => PjrtErrorDiagnostic::from_message(message),
                Err(error) => PjrtErrorDiagnostic::from_conversion_error(error),
            };
            drop(secondary);
            (NativePjrtErrorCode::Unavailable, Some(diagnostic))
        };

        Ok(NativePjrtError {
            code,
            message: message.bytes,
            message_diagnostic: message.diagnostic,
            code_diagnostic,
        })
    }

    /// Return the raw destroy callback for internal adapters.
    pub fn destroy_callback(&self) -> PJRT_Error_Destroy {
        self.destroy
    }
}

/// A same-API RAII owner for one native error pointer.
pub struct PjrtOwnedError<'api, 'owner> {
    api: PjrtErrorApi<'api, 'owner>,
    raw: NonNull<PJRT_Error>,
}

impl fmt::Debug for PjrtOwnedError<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtOwnedError").finish_non_exhaustive()
    }
}

impl PjrtOwnedError<'_, '_> {
    /// Borrow the native pointer while this guard remains live.
    pub fn as_ptr(&self) -> *mut PJRT_Error {
        self.raw.as_ptr()
    }
}

impl<'api, 'owner> PjrtOwnedError<'api, 'owner> {
    /// Adopt a non-null error pointer returned by one operation of `api`.
    ///
    /// # Safety
    ///
    /// `raw` must be the exact pointer returned by a PJRT operation using
    /// `api`; it must not already be owned by another guard.
    pub unsafe fn from_raw(
        api: PjrtErrorApi<'api, 'owner>,
        raw: *mut PJRT_Error,
    ) -> Result<Self, PjrtErrorConversionError> {
        let raw = NonNull::new(raw).ok_or(PjrtErrorConversionError::NullPrimaryError)?;
        Ok(Self { api, raw })
    }
}

impl Drop for PjrtOwnedError<'_, '_> {
    fn drop(&mut self) {
        let mut args = PJRT_Error_Destroy_Args {
            struct_size: PJRT_ERROR_DESTROY_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            error: self.raw.as_ptr(),
        };
        // SAFETY: The guard was created only from the matching API callback;
        // its lifetime prevents the loader from being unloaded first.
        unsafe { (self.api.destroy)(&mut args) };
    }
}

/// The known values from the pinned PJRT header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum PjrtKnownErrorCode {
    Ok = 0,
    Cancelled = 1,
    Unknown = 2,
    InvalidArgument = 3,
    DeadlineExceeded = 4,
    NotFound = 5,
    AlreadyExists = 6,
    PermissionDenied = 7,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    Aborted = 10,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
    Unavailable = 14,
    DataLoss = 15,
    Unauthenticated = 16,
}

impl PjrtKnownErrorCode {
    pub const fn raw(self) -> i32 {
        self as i32
    }
}

impl fmt::Display for PjrtKnownErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Ok => "OK",
            Self::Cancelled => "CANCELLED",
            Self::Unknown => "UNKNOWN",
            Self::InvalidArgument => "INVALID_ARGUMENT",
            Self::DeadlineExceeded => "DEADLINE_EXCEEDED",
            Self::NotFound => "NOT_FOUND",
            Self::AlreadyExists => "ALREADY_EXISTS",
            Self::PermissionDenied => "PERMISSION_DENIED",
            Self::ResourceExhausted => "RESOURCE_EXHAUSTED",
            Self::FailedPrecondition => "FAILED_PRECONDITION",
            Self::Aborted => "ABORTED",
            Self::OutOfRange => "OUT_OF_RANGE",
            Self::Unimplemented => "UNIMPLEMENTED",
            Self::Internal => "INTERNAL",
            Self::Unavailable => "UNAVAILABLE",
            Self::DataLoss => "DATA_LOSS",
            Self::Unauthenticated => "UNAUTHENTICATED",
        })
    }
}

/// A PJRT code preserving unknown producer values and failed code queries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativePjrtErrorCode {
    Known(PjrtKnownErrorCode),
    Unknown(i32),
    Unavailable,
}

/// Short public alias for callers that do not need the `Native` qualifier.
pub type PjrtErrorCode = NativePjrtErrorCode;

impl NativePjrtErrorCode {
    pub const fn from_raw(raw: i32) -> Self {
        let known = match raw {
            0 => Some(PjrtKnownErrorCode::Ok),
            1 => Some(PjrtKnownErrorCode::Cancelled),
            2 => Some(PjrtKnownErrorCode::Unknown),
            3 => Some(PjrtKnownErrorCode::InvalidArgument),
            4 => Some(PjrtKnownErrorCode::DeadlineExceeded),
            5 => Some(PjrtKnownErrorCode::NotFound),
            6 => Some(PjrtKnownErrorCode::AlreadyExists),
            7 => Some(PjrtKnownErrorCode::PermissionDenied),
            8 => Some(PjrtKnownErrorCode::ResourceExhausted),
            9 => Some(PjrtKnownErrorCode::FailedPrecondition),
            10 => Some(PjrtKnownErrorCode::Aborted),
            11 => Some(PjrtKnownErrorCode::OutOfRange),
            12 => Some(PjrtKnownErrorCode::Unimplemented),
            13 => Some(PjrtKnownErrorCode::Internal),
            14 => Some(PjrtKnownErrorCode::Unavailable),
            15 => Some(PjrtKnownErrorCode::DataLoss),
            16 => Some(PjrtKnownErrorCode::Unauthenticated),
            _ => None,
        };
        match known {
            Some(code) => Self::Known(code),
            None => Self::Unknown(raw),
        }
    }

    /// Return the raw native code when the query succeeded.
    pub const fn raw(self) -> Option<i32> {
        match self {
            Self::Known(code) => Some(code.raw()),
            Self::Unknown(raw) => Some(raw),
            Self::Unavailable => None,
        }
    }
}

impl fmt::Display for NativePjrtErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Known(code) => code.fmt(f),
            Self::Unknown(raw) => write!(f, "UNKNOWN({raw})"),
            Self::Unavailable => f.write_str("UNAVAILABLE_CODE"),
        }
    }
}

/// A malformed native message observation, retained without reading invalid
/// memory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtErrorMessageDiagnostic {
    NullPointerWithPositiveLength { length: usize },
    LengthExceedsIsize { length: usize },
    PointerRangeOverflow { address: usize, length: usize },
}

/// Owned details from a malformed message or a secondary GetCode error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjrtErrorDiagnostic {
    message: Vec<u8>,
    message_diagnostic: Option<PjrtErrorMessageDiagnostic>,
    allocation_diagnostic: Option<PjrtErrorAllocationDiagnostic>,
}

impl PjrtErrorDiagnostic {
    fn from_message(message: CopiedMessage) -> Self {
        Self {
            message: message.bytes,
            message_diagnostic: message.diagnostic,
            allocation_diagnostic: None,
        }
    }

    fn from_conversion_error(error: PjrtErrorConversionError) -> Self {
        let allocation_diagnostic = match error {
            PjrtErrorConversionError::Allocation { context, requested } => {
                Some(PjrtErrorAllocationDiagnostic { context, requested })
            }
            PjrtErrorConversionError::NullPrimaryError => None,
        };
        Self {
            message: Vec::new(),
            message_diagnostic: None,
            allocation_diagnostic,
        }
    }

    pub fn message(&self) -> &[u8] {
        &self.message
    }

    pub fn message_diagnostic(&self) -> Option<&PjrtErrorMessageDiagnostic> {
        self.message_diagnostic.as_ref()
    }

    pub fn allocation_diagnostic(&self) -> Option<&PjrtErrorAllocationDiagnostic> {
        self.allocation_diagnostic.as_ref()
    }
}

/// An allocation failure while retaining a secondary native diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjrtErrorAllocationDiagnostic {
    context: &'static str,
    requested: usize,
}

impl PjrtErrorAllocationDiagnostic {
    pub fn context(&self) -> &'static str {
        self.context
    }

    pub const fn requested(&self) -> usize {
        self.requested
    }
}

/// Fully-owned Rust representation of one PJRT error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativePjrtError {
    code: NativePjrtErrorCode,
    message: Vec<u8>,
    message_diagnostic: Option<PjrtErrorMessageDiagnostic>,
    code_diagnostic: Option<PjrtErrorDiagnostic>,
}

impl NativePjrtError {
    pub fn code(&self) -> NativePjrtErrorCode {
        self.code
    }

    pub fn message(&self) -> &[u8] {
        &self.message
    }

    pub fn message_diagnostic(&self) -> Option<&PjrtErrorMessageDiagnostic> {
        self.message_diagnostic.as_ref()
    }

    /// Bytes/details from a separately allocated GetCode failure, kept apart
    /// from the primary message and code.
    pub fn code_diagnostic(&self) -> Option<&PjrtErrorDiagnostic> {
        self.code_diagnostic.as_ref()
    }
}

impl fmt::Display for NativePjrtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PJRT error {:?}: {}",
            self.code,
            String::from_utf8_lossy(&self.message)
        )
    }
}

impl std::error::Error for NativePjrtError {}

/// Failures that prevent an owned native error from being converted.
#[derive(Debug)]
pub enum PjrtErrorConversionError {
    NullPrimaryError,
    Allocation {
        context: &'static str,
        requested: usize,
    },
}

impl fmt::Display for PjrtErrorConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullPrimaryError => f.write_str("PJRT operation returned a null error"),
            Self::Allocation { context, requested } => {
                write!(
                    f,
                    "failed to allocate {requested} bytes while copying {context}"
                )
            }
        }
    }
}

impl std::error::Error for PjrtErrorConversionError {}

struct CopiedMessage {
    bytes: Vec<u8>,
    diagnostic: Option<PjrtErrorMessageDiagnostic>,
}

unsafe fn copy_message(
    message_fn: PJRT_Error_Message,
    error: *mut PJRT_Error,
) -> Result<CopiedMessage, PjrtErrorConversionError> {
    let mut args = PJRT_Error_Message_Args {
        struct_size: PJRT_ERROR_MESSAGE_ARGS_SIZE,
        extension_start: ptr::null_mut(),
        error,
        message: ptr::null(),
        message_size: 0,
    };
    // SAFETY: `error` is live under its same-API guard and `message_fn` is an
    // audited callback from that API table.
    unsafe { message_fn(&mut args) };
    if args.message_size == 0 {
        return Ok(CopiedMessage {
            bytes: Vec::new(),
            diagnostic: None,
        });
    }
    if args.message.is_null() {
        return Ok(CopiedMessage {
            bytes: Vec::new(),
            diagnostic: Some(PjrtErrorMessageDiagnostic::NullPointerWithPositiveLength {
                length: args.message_size,
            }),
        });
    }
    if args.message_size > isize::MAX as usize {
        return Ok(CopiedMessage {
            bytes: Vec::new(),
            diagnostic: Some(PjrtErrorMessageDiagnostic::LengthExceedsIsize {
                length: args.message_size,
            }),
        });
    }
    let address = args.message.cast::<u8>() as usize;
    if address.checked_add(args.message_size).is_none() {
        return Ok(CopiedMessage {
            bytes: Vec::new(),
            diagnostic: Some(PjrtErrorMessageDiagnostic::PointerRangeOverflow {
                address,
                length: args.message_size,
            }),
        });
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(args.message_size).map_err(|_| {
        PjrtErrorConversionError::Allocation {
            context: "PJRT error message",
            requested: args.message_size,
        }
    })?;
    // SAFETY: The native callback supplied a non-null pointer and bounded
    // length; the stronger callback contract guarantees those bytes are live
    // for the duration of this call.
    let source =
        unsafe { core::slice::from_raw_parts(args.message.cast::<u8>(), args.message_size) };
    bytes.extend_from_slice(source);
    Ok(CopiedMessage {
        bytes,
        diagnostic: None,
    })
}
