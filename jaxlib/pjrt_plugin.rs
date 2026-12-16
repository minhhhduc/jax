//! The first operation in the PJRT plugin API: explicit plugin initialization.
//!
//! This module deliberately does not implement the native PJRT registry or a
//! per-loader once flag. Native initialization state belongs to the native
//! plugin/registry. The adapter below only binds the versioned table slots
//! needed for one explicit initialization call.

use core::fmt;
use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};
use core::ptr;
use core::slice;

use crate::pjrt_c_api::{
    PJRT_API_MAJOR, PJRT_API_PREFIX_SIZE, PJRT_API_VERSION_STRUCT_SIZE, PJRT_Api,
};
use crate::pjrt_error::{
    NativePjrtError, PJRT_ERROR_API_END, PJRT_Error, PJRT_Extension_Base, PjrtErrorApi,
    PjrtErrorApiError, PjrtErrorConversionError, error_api,
};
use crate::pjrt_loader::PjrtApi;

/// C-layout arguments for `PJRT_Plugin_Initialize`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Plugin_Initialize_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
}

/// The exact `PJRT_STRUCT_SIZE(PJRT_Plugin_Initialize_Args, extension_start)`.
pub const PJRT_PLUGIN_INITIALIZE_ARGS_SIZE: usize =
    offset_of!(PJRT_Plugin_Initialize_Args, extension_start)
        + size_of::<*mut PJRT_Extension_Base>();

/// The pinned C callback ABI for `PJRT_Plugin_Initialize`.
#[allow(non_camel_case_types)]
pub type PJRT_Plugin_Initialize =
    unsafe extern "C" fn(*mut PJRT_Plugin_Initialize_Args) -> *mut PJRT_Error;

/// C-layout arguments for `PJRT_Plugin_Attributes`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Plugin_Attributes_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub attributes: *const PJRT_NamedValue,
    pub num_attributes: usize,
}

/// The exact `PJRT_STRUCT_SIZE(PJRT_Plugin_Attributes_Args, num_attributes)`.
pub const PJRT_PLUGIN_ATTRIBUTES_ARGS_SIZE: usize =
    offset_of!(PJRT_Plugin_Attributes_Args, num_attributes) + size_of::<usize>();

/// The pinned C callback ABI for `PJRT_Plugin_Attributes`.
#[allow(non_camel_case_types)]
pub type PJRT_Plugin_Attributes =
    unsafe extern "C" fn(*mut PJRT_Plugin_Attributes_Args) -> *mut PJRT_Error;

/// Raw C union used by `PJRT_NamedValue`.
///
/// The bool member is deliberately represented as one raw byte. Reading a
/// Rust `bool` from an untrusted foreign byte would be undefined behavior when
/// the producer supplies a value other than zero or one.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy)]
pub union PJRT_NamedValue_Union {
    pub string_value: *const core::ffi::c_char,
    pub int64_value: i64,
    pub int64_array_value: *const i64,
    pub float_value: f32,
    pub bool_value_raw: u8,
}

/// Raw C record returned by `PJRT_Plugin_Attributes`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PJRT_NamedValue {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub name: *const core::ffi::c_char,
    pub name_size: usize,
    /// The C enum is intentionally a raw `i32`; newer producers may add tags.
    pub type_: i32,
    pub value: PJRT_NamedValue_Union,
    pub value_size: usize,
}

/// Exact `PJRT_STRUCT_SIZE(PJRT_NamedValue, value_size)`.
pub const PJRT_NAMED_VALUE_SIZE: usize =
    offset_of!(PJRT_NamedValue, value_size) + size_of::<usize>();

/// Byte offset of `PJRT_Api::PJRT_Plugin_Attributes`.
pub const PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET: usize =
    PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET + size_of::<PJRT_Plugin_Initialize>();

/// Byte extent required before the plugin-attributes slot may be read.
pub const PJRT_PLUGIN_ATTRIBUTES_API_END: usize =
    PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET + size_of::<PJRT_Plugin_Attributes>();

/// Byte offset of `PJRT_Api::PJRT_Plugin_Initialize` in the pinned append-only
/// table. It follows the three error callbacks, each one target-ABI pointer.
pub const PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET: usize = PJRT_API_PREFIX_SIZE + 3 * size_of::<usize>();

/// Byte extent required before the plugin-initialize slot may be read.
pub const PJRT_PLUGIN_INITIALIZE_API_END: usize =
    PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET + size_of::<PJRT_Plugin_Initialize>();

/// The slot required by the plugin initializer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PjrtPluginSlot {
    ErrorDestroy,
    ErrorMessage,
    ErrorGetCode,
    PluginInitialize,
    PluginAttributes,
}

impl fmt::Display for PjrtPluginSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ErrorDestroy => "PJRT_Error_Destroy",
            Self::ErrorMessage => "PJRT_Error_Message",
            Self::ErrorGetCode => "PJRT_Error_GetCode",
            Self::PluginInitialize => "PJRT_Plugin_Initialize",
            Self::PluginAttributes => "PJRT_Plugin_Attributes",
        })
    }
}

/// Failure while binding the stronger initialization-operation view.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtPluginApiError {
    NullApiPointer,
    MisalignedApiPointer {
        address: usize,
        alignment: usize,
    },
    OuterSizeTooSmall {
        reported: usize,
        required: usize,
    },
    VersionSizeTooSmall {
        reported: usize,
        required: usize,
    },
    NegativeVersion {
        major: i32,
        minor: i32,
    },
    MajorVersionMismatch {
        expected: i32,
        actual: i32,
    },
    SlotNotCovered {
        slot: PjrtPluginSlot,
        reported: usize,
        required: usize,
    },
    NullFunctionPointer {
        slot: PjrtPluginSlot,
    },
    ErrorApi(PjrtErrorApiError),
}

impl fmt::Display for PjrtPluginApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullApiPointer => f.write_str("PJRT API pointer is null"),
            Self::MisalignedApiPointer { address, alignment } => write!(
                f,
                "PJRT API pointer 0x{address:x} is not aligned to {alignment} bytes"
            ),
            Self::OuterSizeTooSmall { reported, required } => write!(
                f,
                "PJRT API struct_size {reported} does not cover initialization prefix {required}"
            ),
            Self::VersionSizeTooSmall { reported, required } => write!(
                f,
                "PJRT API version struct_size {reported} is smaller than required prefix {required}"
            ),
            Self::NegativeVersion { major, minor } => write!(
                f,
                "PJRT API version components must be nonnegative (major={major}, minor={minor})"
            ),
            Self::MajorVersionMismatch { expected, actual } => write!(
                f,
                "PJRT API major version {actual} is incompatible; expected {expected}"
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

impl std::error::Error for PjrtPluginApiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ErrorApi(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtErrorApiError> for PjrtPluginApiError {
    fn from(error: PjrtErrorApiError) -> Self {
        Self::ErrorApi(error)
    }
}

/// Failure from binding or executing one explicit initialization call.
#[derive(Debug)]
pub enum PjrtPluginInitializeError {
    Api(PjrtPluginApiError),
    ErrorConversion(PjrtErrorConversionError),
    Native(Box<NativePjrtError>),
}

impl fmt::Display for PjrtPluginInitializeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::ErrorConversion(error) => error.fmt(f),
            Self::Native(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PjrtPluginInitializeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::ErrorConversion(error) => Some(error),
            Self::Native(error) => Some(error),
        }
    }
}

impl From<PjrtPluginApiError> for PjrtPluginInitializeError {
    fn from(error: PjrtPluginApiError) -> Self {
        Self::Api(error)
    }
}

impl From<PjrtErrorConversionError> for PjrtPluginInitializeError {
    fn from(error: PjrtErrorConversionError) -> Self {
        Self::ErrorConversion(error)
    }
}

/// A bound, non-owning view of the initialization operation and its error API.
///
/// No foreign table reference is retained. The markers tie copied callbacks
/// to the loader/API borrow and make this view non-`Send`/non-`Sync`.
#[derive(Clone, Copy)]
pub struct PjrtPluginApi<'api, 'owner> {
    initialize: PJRT_Plugin_Initialize,
    errors: PjrtErrorApi<'api, 'owner>,
    _owner: PhantomData<&'api PjrtApi<'owner>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtPluginApi<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtPluginApi").finish_non_exhaustive()
    }
}

/// Bind the four slots needed by one plugin initialization operation.
///
/// # Safety
///
/// In addition to the loader/API prefix contract, `api` must point to an
/// aligned, physically readable table through
/// [`PJRT_PLUGIN_INITIALIZE_API_END`]. Its covered error and initialize slots
/// must be initialized and contain the exact pinned, non-unwinding C
/// signatures. The table and callbacks must remain valid while the returned
/// view is used; the loader's owner must stay loaded. This function reads no
/// slot beyond initialization and does not traverse extension chains.
///
/// ```compile_fail
/// # use jaxlib::pjrt_loader::PjrtApiLoader;
/// # use jaxlib::pjrt_plugin::plugin_api;
/// let mut loader = unsafe { PjrtApiLoader::load("plugin.dll") }.unwrap();
/// let api = loader.api().unwrap();
/// let bound = unsafe { plugin_api(&api) }.unwrap();
/// let _ = loader.close();
/// let _ = bound;
/// ```
pub unsafe fn plugin_api<'api, 'owner>(
    api: &'api PjrtApi<'owner>,
) -> Result<PjrtPluginApi<'api, 'owner>, PjrtPluginApiError> {
    let pointer = api.as_ptr();
    if pointer.is_null() {
        return Err(PjrtPluginApiError::NullApiPointer);
    }
    let address = pointer as usize;
    let alignment = align_of::<PJRT_Api>();
    if !address.is_multiple_of(alignment) {
        return Err(PjrtPluginApiError::MisalignedApiPointer { address, alignment });
    }

    // SAFETY: The caller promises that the first scalar is physically readable.
    let reported = unsafe { ptr::read(ptr::addr_of!((*pointer).struct_size)) };
    if reported < PJRT_API_PREFIX_SIZE {
        return Err(PjrtPluginApiError::OuterSizeTooSmall {
            reported,
            required: PJRT_API_PREFIX_SIZE,
        });
    }
    // SAFETY: The outer prefix check covers the nested version size word.
    let version_size = unsafe { ptr::read(ptr::addr_of!((*pointer).pjrt_api_version.struct_size)) };
    if version_size < PJRT_API_VERSION_STRUCT_SIZE {
        return Err(PjrtPluginApiError::VersionSizeTooSmall {
            reported: version_size,
            required: PJRT_API_VERSION_STRUCT_SIZE,
        });
    }
    // SAFETY: The nested size check covers these initialized scalar fields.
    let major = unsafe { ptr::read(ptr::addr_of!((*pointer).pjrt_api_version.major_version)) };
    // SAFETY: See the major-version read above.
    let minor = unsafe { ptr::read(ptr::addr_of!((*pointer).pjrt_api_version.minor_version)) };
    if major < 0 || minor < 0 {
        return Err(PjrtPluginApiError::NegativeVersion { major, minor });
    }
    if major != PJRT_API_MAJOR {
        return Err(PjrtPluginApiError::MajorVersionMismatch {
            expected: PJRT_API_MAJOR,
            actual: major,
        });
    }
    // The three error slots are required by the error conversion path. Check
    // their complete extent before delegating to its independently guarded
    // slot reader, then check initialization before reading that pointer.
    if reported < PJRT_ERROR_API_END {
        return Err(PjrtPluginApiError::SlotNotCovered {
            slot: PjrtPluginSlot::ErrorGetCode,
            reported,
            required: PJRT_ERROR_API_END,
        });
    }
    if reported < PJRT_PLUGIN_INITIALIZE_API_END {
        return Err(PjrtPluginApiError::SlotNotCovered {
            slot: PjrtPluginSlot::PluginInitialize,
            reported,
            required: PJRT_PLUGIN_INITIALIZE_API_END,
        });
    }
    // SAFETY: The caller's stronger contract covers the three error slots and
    // their exact C signatures for the returned borrow.
    let errors = unsafe { error_api(api) }?;
    // SAFETY: The outer extent and caller contract cover this aligned slot.
    let initialize = unsafe {
        ptr::read(
            pointer
                .cast::<u8>()
                .add(PJRT_PLUGIN_INITIALIZE_SLOT_OFFSET)
                .cast::<Option<PJRT_Plugin_Initialize>>(),
        )
    }
    .ok_or(PjrtPluginApiError::NullFunctionPointer {
        slot: PjrtPluginSlot::PluginInitialize,
    })?;
    Ok(PjrtPluginApi {
        initialize,
        errors,
        _owner: PhantomData,
        _not_send_sync: PhantomData,
    })
}

impl<'api, 'owner> PjrtPluginApi<'api, 'owner> {
    /// Invoke initialization exactly once for this invocation and convert its
    /// nullable native error into owned Rust data. No retry is performed.
    ///
    /// # Safety
    ///
    /// The native plugin must permit this explicit initialization attempt and
    /// must not unwind or throw across the exact C callback. Callers that need
    /// a retry after native failure must call this method again explicitly
    /// after satisfying the plugin's state contract.
    pub unsafe fn initialize(&self) -> Result<(), PjrtPluginInitializeError> {
        let mut args = PJRT_Plugin_Initialize_Args {
            struct_size: PJRT_PLUGIN_INITIALIZE_ARGS_SIZE,
            extension_start: ptr::null_mut(),
        };
        // SAFETY: `plugin_api` established the exact callback ABI and the
        // loader borrow keeps its library and table alive for this call.
        let raw = unsafe { (self.initialize)(&mut args) };
        // SAFETY: A non-null result is owned by this exact PJRT error API;
        // conversion copies all borrowed details before one destroy call.
        match unsafe { self.errors.convert_result(raw) }? {
            None => Ok(()),
            Some(error) => Err(PjrtPluginInitializeError::Native(Box::new(error))),
        }
    }
}

/// Bind and perform one explicit plugin initialization call.
///
/// This is a convenience wrapper around [`plugin_api`] and
/// [`PjrtPluginApi::initialize`].
///
/// # Safety
///
/// The combined safety requirements of those functions apply.
pub unsafe fn initialize_pjrt_plugin(api: &PjrtApi<'_>) -> Result<(), PjrtPluginInitializeError> {
    // SAFETY: Forwarded to the caller's documented contract.
    let bound = unsafe { plugin_api(api) }?;
    // SAFETY: Forwarded to the caller's documented native state contract.
    unsafe { bound.initialize() }
}

/// Keep the error-prefix extent visible beside the initialization extent.
pub const PJRT_PLUGIN_INITIALIZE_ERROR_API_END: usize = PJRT_ERROR_API_END;

const _: () = assert!(PJRT_PLUGIN_INITIALIZE_ARGS_SIZE == 16);

/// Owned value returned by a plugin attribute query.
#[derive(Clone, Debug, PartialEq)]
pub struct PjrtNamedValue {
    /// The explicit-length C name, preserving NUL and non-UTF-8 bytes.
    pub name: Vec<u8>,
    pub value: PjrtNamedValueValue,
}

/// Owned values for the five tags in the pinned header.
#[derive(Clone, Debug, PartialEq)]
pub enum PjrtNamedValueValue {
    String(Vec<u8>),
    Int64(i64),
    Int64List(Vec<i64>),
    Float(f32),
    Bool(bool),
}

/// Owned input value accepted by PJRT client creation. Names and byte strings
/// retain their explicit bytes; they are not converted through UTF-8.
#[derive(Clone, Debug, PartialEq)]
pub struct PjrtNamedValueInput {
    pub name: Vec<u8>,
    pub value: PjrtNamedValueValue,
}

impl PjrtNamedValueInput {
    pub fn new(name: impl Into<Vec<u8>>, value: PjrtNamedValueValue) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

/// Failure while binding the plugin-attributes slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtPluginAttributesApiError {
    NullApiPointer,
    MisalignedApiPointer {
        address: usize,
        alignment: usize,
    },
    SlotNotCovered {
        slot: PjrtPluginSlot,
        reported: usize,
        required: usize,
    },
    NullFunctionPointer {
        slot: PjrtPluginSlot,
    },
    ErrorApi(PjrtErrorApiError),
}

impl fmt::Display for PjrtPluginAttributesApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullApiPointer => f.write_str("PJRT API pointer is null"),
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
            Self::NullFunctionPointer { slot } => {
                write!(f, "{slot} function pointer is null")
            }
            Self::ErrorApi(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PjrtPluginAttributesApiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ErrorApi(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PjrtErrorApiError> for PjrtPluginAttributesApiError {
    fn from(error: PjrtErrorApiError) -> Self {
        Self::ErrorApi(error)
    }
}

/// Failure while decoding one returned named value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PjrtNamedValueError {
    RecordTooSmall {
        index: usize,
        reported: usize,
        required: usize,
    },
    UnknownType {
        index: usize,
        raw_type: i32,
    },
    ScalarSize {
        index: usize,
        raw_type: i32,
        reported: usize,
    },
    InvalidBool {
        index: usize,
        raw: u8,
    },
    NullPointer {
        index: usize,
        field: &'static str,
        length: usize,
    },
    MisalignedPointer {
        index: usize,
        field: &'static str,
        address: usize,
        alignment: usize,
    },
    LengthOverflow {
        index: usize,
        field: &'static str,
        length: usize,
    },
    AddressOutOfBounds {
        index: usize,
        field: &'static str,
        address: usize,
        bytes: usize,
    },
    AllocationFailed {
        field: &'static str,
        length: usize,
    },
}

impl fmt::Display for PjrtNamedValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RecordTooSmall {
                index,
                reported,
                required,
            } => write!(
                f,
                "PJRT_NamedValue[{index}] struct_size {reported} is smaller than required {required}"
            ),
            Self::UnknownType { index, raw_type } => write!(
                f,
                "PJRT_NamedValue[{index}] has unknown type tag {raw_type}"
            ),
            Self::ScalarSize {
                index,
                raw_type,
                reported,
            } => write!(
                f,
                "PJRT_NamedValue[{index}] scalar type {raw_type} has value_size {reported}, expected 1"
            ),
            Self::InvalidBool { index, raw } => {
                write!(f, "PJRT_NamedValue[{index}] has invalid bool byte {raw}")
            }
            Self::NullPointer {
                index,
                field,
                length,
            } => write!(
                f,
                "PJRT_NamedValue[{index}] {field} is null for length {length}"
            ),
            Self::MisalignedPointer {
                index,
                field,
                address,
                alignment,
            } => write!(
                f,
                "PJRT_NamedValue[{index}] {field} pointer 0x{address:x} is not aligned to {alignment} bytes"
            ),
            Self::LengthOverflow {
                index,
                field,
                length,
            } => write!(
                f,
                "PJRT_NamedValue[{index}] {field} length {length} overflows its byte extent"
            ),
            Self::AddressOutOfBounds {
                index,
                field,
                address,
                bytes,
            } => write!(
                f,
                "PJRT_NamedValue[{index}] {field} range at 0x{address:x} with {bytes} bytes exceeds isize bounds"
            ),
            Self::AllocationFailed { field, length } => {
                write!(f, "allocation for {field} with length {length} failed")
            }
        }
    }
}

impl std::error::Error for PjrtNamedValueError {}

/// Failure from binding, invoking, or decoding one attributes call.
#[derive(Debug)]
pub enum PjrtPluginAttributesError {
    Api(PjrtPluginAttributesApiError),
    ErrorConversion(PjrtErrorConversionError),
    Native(Box<NativePjrtError>),
    Malformed(PjrtNamedValueError),
}

impl fmt::Display for PjrtPluginAttributesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::ErrorConversion(error) => error.fmt(f),
            Self::Native(error) => error.fmt(f),
            Self::Malformed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PjrtPluginAttributesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Api(error) => Some(error),
            Self::ErrorConversion(error) => Some(error),
            Self::Native(error) => Some(error),
            Self::Malformed(error) => Some(error),
        }
    }
}

impl From<PjrtPluginAttributesApiError> for PjrtPluginAttributesError {
    fn from(error: PjrtPluginAttributesApiError) -> Self {
        Self::Api(error)
    }
}
impl From<PjrtErrorConversionError> for PjrtPluginAttributesError {
    fn from(error: PjrtErrorConversionError) -> Self {
        Self::ErrorConversion(error)
    }
}
impl From<PjrtNamedValueError> for PjrtPluginAttributesError {
    fn from(error: PjrtNamedValueError) -> Self {
        Self::Malformed(error)
    }
}

/// A bound, non-owning view of `PJRT_Plugin_Attributes` and its error API.
#[derive(Clone, Copy)]
pub struct PjrtPluginAttributesApi<'api, 'owner> {
    attributes: PJRT_Plugin_Attributes,
    errors: PjrtErrorApi<'api, 'owner>,
    _owner: PhantomData<&'api PjrtApi<'owner>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtPluginAttributesApi<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtPluginAttributesApi")
            .finish_non_exhaustive()
    }
}

/// Bind the error callbacks and attributes slot without reading later slots.
///
/// # Safety
///
/// The caller must prove that the table is aligned and physically readable
/// through [`PJRT_PLUGIN_ATTRIBUTES_API_END`], that the covered callbacks have
/// the exact pinned non-unwinding C signatures, and that the owner remains
/// loaded and callable for the returned borrow. A reported size alone does not
/// prove physical readability or function-pointer callability.
///
/// ```compile_fail
/// # use jaxlib::pjrt_loader::PjrtApiLoader;
/// # use jaxlib::pjrt_plugin::plugin_attributes_api;
/// let mut loader = unsafe { PjrtApiLoader::load("plugin.dll") }.unwrap();
/// let api = loader.api().unwrap();
/// let bound = unsafe { plugin_attributes_api(&api) }.unwrap();
/// let _ = loader.close();
/// let _ = bound;
/// ```
pub unsafe fn plugin_attributes_api<'api, 'owner>(
    api: &'api PjrtApi<'owner>,
) -> Result<PjrtPluginAttributesApi<'api, 'owner>, PjrtPluginAttributesApiError> {
    let pointer = api.as_ptr();
    if pointer.is_null() {
        return Err(PjrtPluginAttributesApiError::NullApiPointer);
    }
    let address = pointer as usize;
    let alignment = align_of::<PJRT_Api>();
    if !address.is_multiple_of(alignment) {
        return Err(PjrtPluginAttributesApiError::MisalignedApiPointer { address, alignment });
    }
    let reported = api.metadata().reported_size;
    if reported < PJRT_PLUGIN_ATTRIBUTES_API_END {
        return Err(PjrtPluginAttributesApiError::SlotNotCovered {
            slot: PjrtPluginSlot::PluginAttributes,
            reported,
            required: PJRT_PLUGIN_ATTRIBUTES_API_END,
        });
    }
    // SAFETY: The caller's stronger contract covers the three error slots.
    let errors = unsafe { error_api(api) }?;
    // SAFETY: The caller's stronger contract covers this aligned slot.
    let attributes = unsafe {
        ptr::read(
            pointer
                .cast::<u8>()
                .add(PJRT_PLUGIN_ATTRIBUTES_SLOT_OFFSET)
                .cast::<Option<PJRT_Plugin_Attributes>>(),
        )
    }
    .ok_or(PjrtPluginAttributesApiError::NullFunctionPointer {
        slot: PjrtPluginSlot::PluginAttributes,
    })?;
    Ok(PjrtPluginAttributesApi {
        attributes,
        errors,
        _owner: PhantomData,
        _not_send_sync: PhantomData,
    })
}

impl<'api, 'owner> PjrtPluginAttributesApi<'api, 'owner> {
    /// Invoke the native operation once and copy all returned values.
    ///
    /// # Safety
    ///
    /// Native initialization must have succeeded according to the plugin's
    /// own registry/state contract. The callback must not unwind or throw, and
    /// its output table, records, names, and arrays must be physically readable
    /// for the checked extents during this call. The loader owner must remain
    /// loaded for the full call. These are stronger obligations than null or
    /// alignment checks can prove.
    pub unsafe fn attributes(&self) -> Result<Vec<PjrtNamedValue>, PjrtPluginAttributesError> {
        let mut args = PJRT_Plugin_Attributes_Args {
            struct_size: PJRT_PLUGIN_ATTRIBUTES_ARGS_SIZE,
            extension_start: ptr::null_mut(),
            attributes: ptr::null(),
            num_attributes: 0,
        };
        // SAFETY: `plugin_attributes_api` established callback ABI and the
        // owner borrow keeps the table and DSO loaded for this call.
        let raw = unsafe { (self.attributes)(&mut args) };
        // SAFETY: The error pointer, when non-null, belongs to this exact API.
        if let Some(error) = unsafe { self.errors.convert_result(raw) }? {
            return Err(PjrtPluginAttributesError::Native(Box::new(error)));
        }
        // SAFETY: The operation's unsafe contract covers the native output
        // table and every checked record/value range for this call.
        unsafe { decode_named_values(args.attributes, args.num_attributes) }.map_err(Into::into)
    }
}

/// Bind and perform one explicit plugin-attributes call.
///
/// This does not initialize the plugin. Callers must invoke the native
/// initialization operation first when the plugin requires it.
///
/// # Safety
///
/// The combined requirements of [`plugin_attributes_api`] and
/// [`PjrtPluginAttributesApi::attributes`] apply.
pub unsafe fn plugin_attributes(
    api: &PjrtApi<'_>,
) -> Result<Vec<PjrtNamedValue>, PjrtPluginAttributesError> {
    // SAFETY: Forwarded to the caller's documented contract.
    let bound = unsafe { plugin_attributes_api(api) }?;
    // SAFETY: Forwarded to the caller's documented native-state contract.
    unsafe { bound.attributes() }
}

fn checked_region<T>(
    pointer: *const T,
    length: usize,
    index: usize,
    field: &'static str,
) -> Result<(), PjrtNamedValueError> {
    if length == 0 {
        return Ok(());
    }
    if pointer.is_null() {
        return Err(PjrtNamedValueError::NullPointer {
            index,
            field,
            length,
        });
    }
    let address = pointer as usize;
    let alignment = align_of::<T>();
    if !address.is_multiple_of(alignment) {
        return Err(PjrtNamedValueError::MisalignedPointer {
            index,
            field,
            address,
            alignment,
        });
    }
    let bytes = length
        .checked_mul(size_of::<T>())
        .ok_or(PjrtNamedValueError::LengthOverflow {
            index,
            field,
            length,
        })?;
    let end = address
        .checked_add(bytes)
        .filter(|end| *end <= isize::MAX as usize);
    if address > isize::MAX as usize || end.is_none() {
        return Err(PjrtNamedValueError::AddressOutOfBounds {
            index,
            field,
            address,
            bytes,
        });
    }
    Ok(())
}

unsafe fn copy_foreign_bytes(
    pointer: *const u8,
    length: usize,
    index: usize,
    field: &'static str,
) -> Result<Vec<u8>, PjrtNamedValueError> {
    checked_region(pointer, length, index, field)?;
    let mut result = Vec::new();
    result
        .try_reserve(length)
        .map_err(|_| PjrtNamedValueError::AllocationFailed { field, length })?;
    if length != 0 {
        // SAFETY: The caller's native-readability contract plus checked_region
        // establish a readable byte range for this exact length.
        result.extend_from_slice(unsafe { slice::from_raw_parts(pointer, length) });
    }
    Ok(result)
}

unsafe fn copy_foreign_i64s(
    pointer: *const i64,
    length: usize,
    index: usize,
) -> Result<Vec<i64>, PjrtNamedValueError> {
    checked_region(pointer, length, index, "int64_array_value")?;
    let mut result = Vec::new();
    result
        .try_reserve(length)
        .map_err(|_| PjrtNamedValueError::AllocationFailed {
            field: "int64_array_value",
            length,
        })?;
    for position in 0..length {
        // SAFETY: checked_region establishes the complete array range and the
        // caller's contract establishes physical readability.
        result.push(unsafe { ptr::read(pointer.add(position)) });
    }
    Ok(result)
}

unsafe fn decode_named_values(
    attributes: *const PJRT_NamedValue,
    count: usize,
) -> Result<Vec<PjrtNamedValue>, PjrtNamedValueError> {
    checked_region(attributes, count, 0, "attributes")?;
    let mut result = Vec::new();
    result
        .try_reserve(count)
        .map_err(|_| PjrtNamedValueError::AllocationFailed {
            field: "attributes",
            length: count,
        })?;
    for index in 0..count {
        let offset = index.checked_mul(size_of::<PJRT_NamedValue>()).ok_or(
            PjrtNamedValueError::LengthOverflow {
                index,
                field: "attributes",
                length: count,
            },
        )?;
        // SAFETY: checked_region validated the complete array and the pinned C
        // stride; no Rust reference to the foreign array is retained.
        let record = unsafe {
            attributes
                .cast::<u8>()
                .add(offset)
                .cast::<PJRT_NamedValue>()
        };
        // SAFETY: The caller's stronger contract makes this first scalar read
        // physically readable; no later field is read before this guard.
        let struct_size = unsafe { ptr::read(ptr::addr_of!((*record).struct_size)) };
        if struct_size < PJRT_NAMED_VALUE_SIZE {
            return Err(PjrtNamedValueError::RecordTooSmall {
                index,
                reported: struct_size,
                required: PJRT_NAMED_VALUE_SIZE,
            });
        }
        // SAFETY: The known prefix is covered by struct_size and the native
        // record contract; these are scalar/pointer copies, not references.
        let name = unsafe { ptr::read(ptr::addr_of!((*record).name)) };
        let name_size = unsafe { ptr::read(ptr::addr_of!((*record).name_size)) };
        let raw_type = unsafe { ptr::read(ptr::addr_of!((*record).type_)) };
        let value_size = unsafe { ptr::read(ptr::addr_of!((*record).value_size)) };
        let name = unsafe { copy_foreign_bytes(name.cast(), name_size, index, "name") }?;
        let value = match raw_type {
            0 => {
                let pointer = unsafe { ptr::read(ptr::addr_of!((*record).value.string_value)) };
                PjrtNamedValueValue::String(unsafe {
                    copy_foreign_bytes(pointer.cast(), value_size, index, "string_value")
                }?)
            }
            1 => {
                if value_size != 1 {
                    return Err(PjrtNamedValueError::ScalarSize {
                        index,
                        raw_type,
                        reported: value_size,
                    });
                }
                let value = unsafe { ptr::read(ptr::addr_of!((*record).value.int64_value)) };
                PjrtNamedValueValue::Int64(value)
            }
            2 => {
                let pointer =
                    unsafe { ptr::read(ptr::addr_of!((*record).value.int64_array_value)) };
                PjrtNamedValueValue::Int64List(unsafe {
                    copy_foreign_i64s(pointer, value_size, index)
                }?)
            }
            3 => {
                if value_size != 1 {
                    return Err(PjrtNamedValueError::ScalarSize {
                        index,
                        raw_type,
                        reported: value_size,
                    });
                }
                let value = unsafe { ptr::read(ptr::addr_of!((*record).value.float_value)) };
                PjrtNamedValueValue::Float(value)
            }
            4 => {
                if value_size != 1 {
                    return Err(PjrtNamedValueError::ScalarSize {
                        index,
                        raw_type,
                        reported: value_size,
                    });
                }
                let raw = unsafe { ptr::read(ptr::addr_of!((*record).value.bool_value_raw)) };
                let value = match raw {
                    0 => false,
                    1 => true,
                    _ => return Err(PjrtNamedValueError::InvalidBool { index, raw }),
                };
                PjrtNamedValueValue::Bool(value)
            }
            _ => return Err(PjrtNamedValueError::UnknownType { index, raw_type }),
        };
        result.push(PjrtNamedValue { name, value });
    }
    Ok(result)
}

const _: () = assert!(PJRT_PLUGIN_ATTRIBUTES_ARGS_SIZE == 32);
const _: () = assert!(PJRT_NAMED_VALUE_SIZE == 56);
