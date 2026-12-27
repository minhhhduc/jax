use super::device::{PjrtDevice, PjrtDeviceInner};
use super::raw::*;
use super::*;

/// A cheap, thread-safe handle to a shared native client owner. Device
/// handles clone the same owner, so dropping this handle does not invalidate
/// them.
pub struct PjrtClient {
    pub(super) inner: Arc<PjrtClientInner>,
}

pub(super) struct PjrtClientInner {
    pub(super) api: PjrtApi<'static>,
    pub(super) destroy: PJRT_Client_Destroy,
    pub(super) client: RwLock<Option<NonNull<PJRT_Client>>>,
    callbacks: Option<Box<CallbackState>>,
    pub(super) operations: PjrtOperations,
    pub(super) event_ops: std::sync::OnceLock<crate::pjrt_event::PjrtEventOperations>,
    pub(super) devices: Mutex<HashMap<NonNull<PJRT_Device>, Weak<PjrtDeviceInner>>>,
}

// SAFETY: `api` is an immutable pinned PJRT C vtable retaining its
// `Arc<LibraryState>` lease; `callbacks` is immutable after client creation
// and requires `PjrtKeyValueStore: Send + Sync`; `client` is guarded by
// `RwLock` with destruction only in `Drop` when the final `Arc` is released;
// `devices` is guarded by `Mutex`; XLA PJRT client operations are thread-safe.
unsafe impl Send for PjrtClientInner {}
unsafe impl Sync for PjrtClientInner {}

#[derive(Clone, Copy)]
pub(super) struct PjrtOperations {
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
        self.inner.client_ptr()
    }

    pub(crate) fn api_view(&self) -> &PjrtApi<'static> {
        &self.inner.api
    }

    pub(crate) fn clone_handle(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }

    pub(crate) fn event_operations(
        &self,
    ) -> Result<crate::pjrt_event::PjrtEventOperations, crate::pjrt_event::PjrtEventError> {
        if let Some(&ops) = self.inner.event_ops.get() {
            return Ok(ops);
        }
        let ops = crate::pjrt_event::PjrtEvent::bind_operations(self)?;
        let _ = self.inner.event_ops.set(ops);
        Ok(ops)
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
        if raw.is_null() {
            return Ok(None);
        }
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
        let Some(client) = self
            .client
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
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
        // Register the CPU LAPACK FFI handlers with the plugin's FFI extension (a no-op on
        // plugins without the extension or non-CPU platforms).
        if let Err(error) = crate::cpu::lapack_kernels::register_cpu_handlers(api.as_ptr()) {
            eprintln!("lapack FFI handler registration skipped: {error}");
        }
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
            inner: Arc::new(PjrtClientInner {
                api: owned_api,
                destroy: self.destroy,
                client: RwLock::new(Some(client)),
                callbacks,
                operations,
                event_ops: std::sync::OnceLock::new(),
                devices: Mutex::new(HashMap::new()),
            }),
        })
    }
}

impl PjrtClientInner {
    pub(super) fn client_ptr(&self) -> *mut PJRT_Client {
        self.client
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    pub(super) fn call<A>(
        &self,
        operation: unsafe extern "C" fn(*mut A) -> *mut PJRT_Error,
        args: &mut A,
        _name: &'static str,
    ) -> Result<(), PjrtClientError> {
        // SAFETY: Each caller builds the exact pinned argument record and the
        // inner owner keeps the table and error callbacks leased.
        let raw = unsafe { operation(args) };
        if raw.is_null() {
            return Ok(());
        }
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
            client: self.client_ptr(),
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
            client: self.client_ptr(),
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
        self: &Arc<Self>,
        kind: ClientDevicesOp,
    ) -> Result<Vec<PjrtDevice>, PjrtClientError> {
        let (pointers, count, operation) = match kind {
            ClientDevicesOp::All => {
                let mut args = PJRT_Client_Devices_Args {
                    struct_size: PJRT_CLIENT_DEVICES_ARGS_SIZE,
                    extension_start: ptr::null_mut(),
                    client: self.client_ptr(),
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
                    client: self.client_ptr(),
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
        self: &Arc<Self>,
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
        self: &Arc<Self>,
        raw: *mut PJRT_Device,
        operation: &'static str,
    ) -> Result<PjrtDevice, PjrtClientError> {
        let Some(device) = NonNull::new(raw) else {
            return Err(PjrtClientError::InvalidOutput {
                operation,
                detail: "null device output",
            });
        };
        let mut cache = self
            .devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = cache.get(&device).and_then(Weak::upgrade) {
            return Ok(PjrtDevice { inner: existing });
        }
        let inner = Arc::new(PjrtDeviceInner {
            client: Arc::clone(self),
            device,
            memories: Mutex::new(HashMap::new()),
        });
        cache.insert(device, Arc::downgrade(&inner));
        Ok(PjrtDevice { inner })
    }
}

pub(super) enum DescriptionString {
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
