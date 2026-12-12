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
}

impl fmt::Display for PjrtPluginSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ErrorDestroy => "PJRT_Error_Destroy",
            Self::ErrorMessage => "PJRT_Error_Message",
            Self::ErrorGetCode => "PJRT_Error_GetCode",
            Self::PluginInitialize => "PJRT_Plugin_Initialize",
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
