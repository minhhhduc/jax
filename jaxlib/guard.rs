//! Python-free bindings for the nanobind-free native guard core.
//!
//! `GuardApi::from_raw` must be given the table exported by the same loaded
//! native library that owns the configuration provider. The table is immutable;
//! native state handles retain global/TLS semantics and are never copied.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::rc::Rc;

pub const API_MAJOR: u32 = 0;
pub const API_MINOR: u32 = 1;
pub const STATUS_OK: i32 = 0;
pub const STATUS_INVALID_ARGUMENT: i32 = 1;
pub const STATUS_FAILED_PRECONDITION: i32 = 2;
pub const STATUS_INTERNAL: i32 = 3;
pub const STATUS_CALLBACK_ERROR: i32 = 4;

#[repr(C)]
pub struct JaxGuardState {
    _private: [u8; 0],
}

#[repr(C)]
pub struct JaxGuardApi {
    pub struct_size: usize,
    pub major: u32,
    pub minor: u32,
    pub global_state: unsafe extern "C" fn() -> *mut JaxGuardState,
    pub thread_local_state: unsafe extern "C" fn() -> *mut JaxGuardState,
    pub state_get_transfer: unsafe extern "C" fn(
        *const JaxGuardState,
        c_int,
        *mut c_int,
        *mut c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    pub state_set_transfer:
        unsafe extern "C" fn(*mut JaxGuardState, c_int, c_int, c_int, *mut c_char, usize) -> c_int,
    pub state_get_garbage_collection: unsafe extern "C" fn(
        *const JaxGuardState,
        *mut c_int,
        *mut c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    pub state_set_garbage_collection:
        unsafe extern "C" fn(*mut JaxGuardState, c_int, c_int, *mut c_char, usize) -> c_int,
    pub state_get_explicit_device_put:
        unsafe extern "C" fn(*const JaxGuardState, *mut c_int, *mut c_char, usize) -> c_int,
    pub state_set_explicit_device_put:
        unsafe extern "C" fn(*mut JaxGuardState, c_int, *mut c_char, usize) -> c_int,
    pub state_get_explicit_device_get:
        unsafe extern "C" fn(*const JaxGuardState, *mut c_int, *mut c_char, usize) -> c_int,
    pub state_set_explicit_device_get:
        unsafe extern "C" fn(*mut JaxGuardState, c_int, *mut c_char, usize) -> c_int,
    pub get_transfer_action: unsafe extern "C" fn(c_int, c_int) -> c_int,
    pub get_garbage_collection_level: unsafe extern "C" fn() -> c_int,
    pub apply_transfer: unsafe extern "C" fn(
        c_int,
        Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut *const c_char,
                *mut usize,
                *mut c_char,
                usize,
            ) -> c_int,
        >,
        *mut c_void,
        *mut c_char,
        usize,
    ) -> c_int,
    pub update_thread_guard: unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int,
    pub check_thread_guard: unsafe extern "C" fn(
        Option<unsafe extern "C" fn(*mut c_void, usize, *mut i32, *mut c_char, usize) -> c_int>,
        *mut c_void,
        usize,
        *mut c_char,
        usize,
    ) -> c_int,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum TransferGuardKind {
    HostToDevice = 0,
    DeviceToDevice = 1,
    DeviceToHost = 2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum TransferGuardLevel {
    Allow = 0,
    Log = 1,
    Disallow = 2,
    LogExplicit = 3,
    DisallowExplicit = 4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum TransferGuardAction {
    Allow = 0,
    Log = 1,
    Disallow = 2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum GarbageCollectionGuardLevel {
    Allow = 0,
    Log = 1,
    Fatal = 2,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct GuardError {
    pub code: i32,
    pub message: String,
}
impl fmt::Display for GuardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "guard call failed ({}): {}",
            self.code, self.message
        )
    }
}
impl std::error::Error for GuardError {}

#[derive(Clone, Copy)]
pub struct GuardApi {
    raw: &'static JaxGuardApi,
}

// The table is immutable and the loaded native library is pinned by its owner.
unsafe impl Send for GuardApi {}
unsafe impl Sync for GuardApi {}

impl GuardApi {
    /// # Safety
    ///
    /// `raw` must point to the immutable `jax_guard_api` table exported by a
    /// loaded native library, and that library must remain loaded for this API.
    pub unsafe fn from_raw(raw: *const JaxGuardApi) -> Result<Self, GuardError> {
        let raw = NonNull::new(raw.cast_mut()).ok_or_else(|| GuardError {
            code: STATUS_INTERNAL,
            message: "null guard function table".to_owned(),
        })?;
        // SAFETY: guaranteed by the caller.
        let raw: &'static JaxGuardApi = unsafe { raw.as_ref() };
        if raw.struct_size < std::mem::size_of::<JaxGuardApi>() {
            return Err(GuardError {
                code: STATUS_INTERNAL,
                message: format!(
                    "guard table reports {} bytes, binding needs {}",
                    raw.struct_size,
                    std::mem::size_of::<JaxGuardApi>()
                ),
            });
        }
        if raw.major != API_MAJOR || raw.minor > API_MINOR {
            return Err(GuardError {
                code: STATUS_INTERNAL,
                message: format!("incompatible guard ABI {}.{}", raw.major, raw.minor),
            });
        }
        Ok(Self { raw })
    }

    pub fn global_state(&self) -> GuardState<'_> {
        // SAFETY: the native table returns its live process-global state.
        let pointer = unsafe { (self.raw.global_state)() };
        GuardState::new(pointer, self)
    }

    pub fn thread_local_state(&self) -> GuardState<'_> {
        // SAFETY: the native table returns the calling thread's live TLS state.
        let pointer = unsafe { (self.raw.thread_local_state)() };
        GuardState::new(pointer, self)
    }

    pub fn transfer_action(
        &self,
        kind: TransferGuardKind,
        explicit_transfer: bool,
    ) -> TransferGuardAction {
        // SAFETY: the table is validated and the enum has a valid discriminant.
        match unsafe { (self.raw.get_transfer_action)(kind as c_int, explicit_transfer as c_int) } {
            0 => TransferGuardAction::Allow,
            1 => TransferGuardAction::Log,
            _ => TransferGuardAction::Disallow,
        }
    }

    pub fn garbage_collection_level(&self) -> GarbageCollectionGuardLevel {
        // SAFETY: the table is validated.
        match unsafe { (self.raw.get_garbage_collection_level)() } {
            1 => GarbageCollectionGuardLevel::Log,
            2 => GarbageCollectionGuardLevel::Fatal,
            _ => GarbageCollectionGuardLevel::Allow,
        }
    }

    pub fn apply_transfer<F, E>(
        &self,
        kind: TransferGuardKind,
        mut formatter: F,
    ) -> Result<(), GuardError>
    where
        F: FnMut() -> Result<String, E>,
        E: fmt::Display,
    {
        let mut context = FormatterContext {
            formatter: &mut formatter,
            output: Vec::new(),
            error: String::new(),
        };
        // SAFETY: context lives through the synchronous native call; the native
        // core borrows only the returned bytes until the callback returns.
        let status = unsafe {
            (self.raw.apply_transfer)(
                kind as c_int,
                Some(formatter_trampoline::<F, E>),
                (&mut context as *mut FormatterContext<'_, F>).cast(),
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)
    }

    pub fn update_thread_guard(&self, enabled: bool) -> Result<(), GuardError> {
        // SAFETY: the table is validated and the error buffer is valid.
        let status = unsafe {
            (self.raw.update_thread_guard)(enabled as c_int, error_ptr(), ERROR_CAPACITY)
        };
        finish(status)
    }

    pub fn check_thread_guard<F, E>(&self, count: usize, mut probe: F) -> Result<(), GuardError>
    where
        F: FnMut(usize) -> Result<i32, E>,
        E: fmt::Display,
    {
        let mut context = ProbeContext {
            probe: &mut probe,
            error: String::new(),
        };
        // SAFETY: context lives through the synchronous native call; no device
        // values are retained by the native core.
        let status = unsafe {
            (self.raw.check_thread_guard)(
                Some(probe_trampoline::<F, E>),
                (&mut context as *mut ProbeContext<'_, F>).cast(),
                count,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)
    }
}

const ERROR_CAPACITY: usize = 1024;
thread_local! {
    static LAST_ERROR: std::cell::UnsafeCell<[u8; ERROR_CAPACITY]> =
        const { std::cell::UnsafeCell::new([0; ERROR_CAPACITY]) };
}
fn error_ptr() -> *mut c_char {
    LAST_ERROR.with(|buffer| unsafe {
        (*buffer.get())[0] = 0;
        (*buffer.get()).as_mut_ptr().cast()
    })
}
fn finish(status: c_int) -> Result<(), GuardError> {
    if status == STATUS_OK {
        return Ok(());
    }
    let message = LAST_ERROR.with(|buffer| unsafe {
        CStr::from_ptr((*buffer.get()).as_ptr().cast())
            .to_string_lossy()
            .into_owned()
    });
    Err(GuardError {
        code: status,
        message,
    })
}

struct FormatterContext<'a, F> {
    formatter: &'a mut F,
    output: Vec<u8>,
    error: String,
}
unsafe extern "C" fn formatter_trampoline<F, E>(
    user: *mut c_void,
    data: *mut *const c_char,
    length: *mut usize,
    error: *mut c_char,
    capacity: usize,
) -> c_int
where
    F: FnMut() -> Result<String, E>,
    E: fmt::Display,
{
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the native call passes the exact context pointer supplied by
        // `apply_transfer`, and all output pointers are valid for this call.
        let context = unsafe { &mut *(user.cast::<FormatterContext<'_, F>>()) };
        match (context.formatter)() {
            Ok(text) => {
                context.output = text.into_bytes();
                unsafe {
                    *data = context.output.as_ptr().cast();
                    *length = context.output.len();
                }
                0
            }
            Err(error_value) => {
                context.error = error_value.to_string();
                write_callback_error(&context.error, error, capacity);
                1
            }
        }
    }));
    match result {
        Ok(status) => status,
        Err(_) => {
            write_callback_error("guard formatter panicked", error, capacity);
            1
        }
    }
}

struct ProbeContext<'a, F> {
    probe: &'a mut F,
    error: String,
}
unsafe extern "C" fn probe_trampoline<F, E>(
    user: *mut c_void,
    index: usize,
    process_index: *mut i32,
    error: *mut c_char,
    capacity: usize,
) -> c_int
where
    F: FnMut(usize) -> Result<i32, E>,
    E: fmt::Display,
{
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the native call passes the exact context pointer supplied by
        // `check_thread_guard`, and the output pointer is valid.
        let context = unsafe { &mut *(user.cast::<ProbeContext<'_, F>>()) };
        match (context.probe)(index) {
            Ok(value) => {
                unsafe { *process_index = value };
                0
            }
            Err(error_value) => {
                context.error = error_value.to_string();
                write_callback_error(&context.error, error, capacity);
                1
            }
        }
    }));
    match result {
        Ok(status) => status,
        Err(_) => {
            write_callback_error("guard process-index probe panicked", error, capacity);
            1
        }
    }
}

fn write_callback_error(message: &str, error: *mut c_char, capacity: usize) {
    if error.is_null() || capacity == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let length = bytes.len().min(capacity - 1);
    // SAFETY: the native callback supplies a writable buffer of `capacity`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast::<u8>(), length);
        *error.add(length) = 0;
    }
}

#[derive(Clone)]
pub struct GuardState<'api> {
    pointer: NonNull<JaxGuardState>,
    api: &'api GuardApi,
    _not_send_sync: PhantomData<Rc<()>>,
}
impl<'api> GuardState<'api> {
    fn new(pointer: *mut JaxGuardState, api: &'api GuardApi) -> Self {
        Self {
            pointer: NonNull::new(pointer).expect("native guard returned null state"),
            api,
            _not_send_sync: PhantomData,
        }
    }
    pub fn transfer(
        &self,
        kind: TransferGuardKind,
    ) -> Result<Option<TransferGuardLevel>, GuardError> {
        let mut is_set = 0;
        let mut level = 0;
        let status = unsafe {
            (self.api.raw.state_get_transfer)(
                self.pointer.as_ptr(),
                kind as c_int,
                &mut is_set,
                &mut level,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)?;
        if is_set == 0 {
            return Ok(None);
        }
        TransferGuardLevel::try_from(level)
            .map(Some)
            .map_err(|_| GuardError {
                code: STATUS_INTERNAL,
                message: format!("native returned invalid transfer level {level}"),
            })
    }
    pub fn set_transfer(
        &self,
        kind: TransferGuardKind,
        level: Option<TransferGuardLevel>,
    ) -> Result<(), GuardError> {
        let (is_set, value) = level.map_or((0, 0), |value| (1, value as c_int));
        let status = unsafe {
            (self.api.raw.state_set_transfer)(
                self.pointer.as_ptr(),
                kind as c_int,
                is_set,
                value,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)
    }
    pub fn garbage_collection(&self) -> Result<Option<GarbageCollectionGuardLevel>, GuardError> {
        let mut is_set = 0;
        let mut level = 0;
        let status = unsafe {
            (self.api.raw.state_get_garbage_collection)(
                self.pointer.as_ptr(),
                &mut is_set,
                &mut level,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)?;
        if is_set == 0 {
            return Ok(None);
        }
        GarbageCollectionGuardLevel::try_from(level)
            .map(Some)
            .map_err(|_| GuardError {
                code: STATUS_INTERNAL,
                message: format!("native returned invalid garbage collection level {level}"),
            })
    }
    pub fn set_garbage_collection(
        &self,
        level: Option<GarbageCollectionGuardLevel>,
    ) -> Result<(), GuardError> {
        let (is_set, value) = level.map_or((0, 0), |value| (1, value as c_int));
        let status = unsafe {
            (self.api.raw.state_set_garbage_collection)(
                self.pointer.as_ptr(),
                is_set,
                value,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)
    }
    pub fn explicit_device_put(&self) -> Result<bool, GuardError> {
        let mut value = 0;
        let status = unsafe {
            (self.api.raw.state_get_explicit_device_put)(
                self.pointer.as_ptr(),
                &mut value,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)?;
        Ok(value != 0)
    }
    pub fn set_explicit_device_put(&self, value: bool) -> Result<(), GuardError> {
        let status = unsafe {
            (self.api.raw.state_set_explicit_device_put)(
                self.pointer.as_ptr(),
                value as c_int,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)
    }
    pub fn explicit_device_get(&self) -> Result<bool, GuardError> {
        let mut value = 0;
        let status = unsafe {
            (self.api.raw.state_get_explicit_device_get)(
                self.pointer.as_ptr(),
                &mut value,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)?;
        Ok(value != 0)
    }
    pub fn set_explicit_device_get(&self, value: bool) -> Result<(), GuardError> {
        let status = unsafe {
            (self.api.raw.state_set_explicit_device_get)(
                self.pointer.as_ptr(),
                value as c_int,
                error_ptr(),
                ERROR_CAPACITY,
            )
        };
        finish(status)
    }
}

impl TryFrom<c_int> for TransferGuardLevel {
    type Error = ();
    fn try_from(value: c_int) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Allow),
            1 => Ok(Self::Log),
            2 => Ok(Self::Disallow),
            3 => Ok(Self::LogExplicit),
            4 => Ok(Self::DisallowExplicit),
            _ => Err(()),
        }
    }
}
impl TryFrom<c_int> for GarbageCollectionGuardLevel {
    type Error = ();
    fn try_from(value: c_int) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Allow),
            1 => Ok(Self::Log),
            2 => Ok(Self::Fatal),
            _ => Err(()),
        }
    }
}
