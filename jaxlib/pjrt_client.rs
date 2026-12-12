//! Direct PJRT client creation and destruction.
//!
//! This module binds only the pinned `PJRT_Client_Create` and
//! `PJRT_Client_Destroy` slots. It does not select a backend or reproduce the
//! native plugin registry.

use core::ffi::{c_char, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};
use core::ptr::{self, NonNull};
use std::alloc::{Layout, alloc, dealloc};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::pjrt_c_api::{PJRT_API_PREFIX_SIZE, PJRT_Api};
use crate::pjrt_error::{
    NativePjrtError, NativePjrtErrorCode, PJRT_Error, PJRT_Extension_Base, PjrtErrorApiError,
    PjrtErrorConversionError, PjrtKnownErrorCode, error_api,
};
use crate::pjrt_loader::PjrtApi;
use crate::pjrt_plugin::{
    PJRT_NAMED_VALUE_SIZE, PJRT_NamedValue, PJRT_NamedValue_Union, PjrtNamedValueInput,
    PjrtNamedValueValue,
};

/// Opaque native client object.
#[repr(C)]
pub struct PJRT_Client {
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

#[allow(non_camel_case_types)]
pub type PJRT_Client_Create = unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error;
#[allow(non_camel_case_types)]
pub type PJRT_Client_Destroy =
    unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error;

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

pub const PJRT_CLIENT_CREATE_SLOT_OFFSET: usize = PJRT_API_PREFIX_SIZE + 10 * size_of::<usize>();
pub const PJRT_CLIENT_DESTROY_SLOT_OFFSET: usize =
    PJRT_CLIENT_CREATE_SLOT_OFFSET + size_of::<PJRT_Client_Create>();
pub const PJRT_CLIENT_API_END: usize =
    PJRT_CLIENT_DESTROY_SLOT_OFFSET + size_of::<PJRT_Client_Destroy>();

const _: () = assert!(PJRT_NAMED_VALUE_SIZE == 56);
const _: () = assert!(PJRT_CLIENT_CREATE_ARGS_SIZE == 88);
const _: () = assert!(PJRT_CLIENT_DESTROY_ARGS_SIZE == 24);

/// A callback-provider failure copied into the native callback error factory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PjrtKeyValueError {
    pub code: i32,
    pub message: Vec<u8>,
}

impl PjrtKeyValueError {
    pub fn new(code: i32, message: impl Into<Vec<u8>>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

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
        }
    }
}

impl From<PjrtClientApiError> for PjrtClientError {
    fn from(error: PjrtClientApiError) -> Self {
        Self::Api(error)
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
}

impl fmt::Display for PjrtClientSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Create => "PJRT_Client_Create",
            Self::Destroy => "PJRT_Client_Destroy",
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
            slot: PjrtClientSlot::Destroy,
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
    Ok(PjrtClientApi {
        create,
        destroy,
        errors,
        _owner: PhantomData,
        _not_send_sync: PhantomData,
    })
}

pub struct PjrtClientApi<'api, 'owner> {
    create: PJRT_Client_Create,
    destroy: PJRT_Client_Destroy,
    errors: crate::pjrt_error::PjrtErrorApi<'api, 'owner>,
    _owner: PhantomData<&'api PjrtApi<'owner>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtClientApi<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtClientApi").finish_non_exhaustive()
    }
}

/// An owned PJRT client. Its API view and callback state retain the native
/// library until the client has been destroyed, including after `mem::forget`.
pub struct PjrtClient {
    api: PjrtApi<'static>,
    destroy: PJRT_Client_Destroy,
    client: Option<NonNull<PJRT_Client>>,
    callbacks: Option<Box<CallbackState>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PjrtClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtClient")
            .field("client", &self.client)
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
        self.client.map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    /// Destroy exactly once. A native destroy error is fatal, matching the
    /// pinned XLA `MakeClientDeleter` behavior; no retry is attempted.
    pub fn destroy(mut self) {
        self.destroy_native();
    }

    fn destroy_native(&mut self) {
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
        match unsafe { error_api(&self.api) } {
            Ok(errors) => match unsafe { errors.convert_result(raw) } {
                Ok(None) => self.callbacks = None,
                Ok(Some(error))
                    if error.code() == NativePjrtErrorCode::Known(PjrtKnownErrorCode::Ok) =>
                {
                    self.callbacks = None;
                }
                Ok(Some(error)) => fatal_destroy_error(error),
                Err(error) => fatal_destroy_conversion(error),
            },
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

impl Drop for PjrtClient {
    fn drop(&mut self) {
        self.destroy_native();
    }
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
        Ok(PjrtClient {
            api: api.owned(),
            destroy: self.destroy,
            client: Some(client),
            callbacks,
            _not_send_sync: PhantomData,
        })
    }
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
            error.code,
            &error.message,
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
            error.code,
            &error.message,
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
            error.code,
            &error.message,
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
