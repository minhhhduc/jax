//! Front-end contracts for `mosaic/interpret/interpret_pallas_call.py`.
//!
//! The callback interpreter itself remains a native-provider boundary. This
//! module keeps source names, state, descriptors, and validation in Rust.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

use super::params::InterpretParams;
use super::utils::{Counter, RangeEntry};
use super::vector_clock::NpVectorClock;

static GLOBAL_INTERPRET_PARAMS: OnceLock<Mutex<Option<InterpretParams>>> = OnceLock::new();
static GLOBAL_DMA_COUNTER: OnceLock<Mutex<Option<Counter>>> = OnceLock::new();

thread_local! {
    static LOCAL_INTERPRET_PARAMS: RefCell<Option<InterpretParams>> = const { RefCell::new(None) };
}

fn global_params_lock() -> &'static Mutex<Option<InterpretParams>> {
    GLOBAL_INTERPRET_PARAMS.get_or_init(|| Mutex::new(None))
}

fn global_dma_counter_lock() -> &'static Mutex<Option<Counter>> {
    GLOBAL_DMA_COUNTER.get_or_init(|| Mutex::new(None))
}

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn unsupported(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

/// Records a callback failure using the source-facing runtime error class.
pub fn fail(message: impl Into<String>, _token: i32, _device_id: Option<usize>) -> CoreIrError {
    source_error(SourceErrorClass::RuntimeError, message)
}

/// Decorator form; Rust callers use the returned boundary error explicitly.
pub fn fail_on_exception() -> CoreIrError {
    unsupported("mosaic.interpret.fail_on_exception (callback wrapper)")
}

/// Runs `f` with the source's dynamic TPU interpret mode state.
pub fn force_tpu_interpret_mode<R>(params: InterpretParams, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<InterpretParams>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOCAL_INTERPRET_PARAMS.with(|cell| {
                cell.replace(self.0.take());
            });
        }
    }

    let previous = LOCAL_INTERPRET_PARAMS.with(|cell| cell.replace(Some(params)));
    let _restore = Restore(previous);
    f()
}

/// Sets the global default TPU interpret mode parameters.
pub fn set_tpu_interpret_mode(params: Option<InterpretParams>) {
    *global_params_lock().lock().unwrap() = params;
}

/// Returns the thread-local mode, falling back to the global mode.
pub fn current_tpu_interpret_mode() -> Option<InterpretParams> {
    LOCAL_INTERPRET_PARAMS.with(|cell| {
        cell.borrow()
            .clone()
            .or_else(|| global_params_lock().lock().unwrap().clone())
    })
}

/// Resets global callback state used by TPU interpret mode.
pub fn reset_tpu_interpret_mode_state() {
    *global_dma_counter_lock().lock().unwrap() = None;
}

pub fn ordering_barrier<T>(token: T) -> T {
    token
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryAccess {
    pub device_id: usize,
    pub local_core_id: usize,
    pub memory_space: usize,
    pub buffer_id: usize,
    pub transforms: Vec<RangeEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryValueDescriptor {
    pub shape: Vec<usize>,
    pub dtype: String,
}

pub fn get_barrier_semaphore(
    token: i32,
    _device_id: usize,
    collective_id: usize,
) -> Result<(i32, i16), CoreIrError> {
    let collective_id = i16::try_from(collective_id).map_err(|_| {
        source_error(
            SourceErrorClass::ValueError,
            "collective_id does not fit int16",
        )
    })?;
    Ok((token, collective_id))
}

pub fn get(
    _token: i32,
    _access: &MemoryAccess,
) -> Result<(i32, MemoryValueDescriptor), CoreIrError> {
    Err(unsupported("mosaic.interpret.get (TPU memory callback)"))
}

pub fn store(
    _token: i32,
    _access: &MemoryAccess,
    _value: &MemoryValueDescriptor,
) -> Result<i32, CoreIrError> {
    Err(unsupported("mosaic.interpret.store (TPU memory callback)"))
}

pub fn swap(
    _token: i32,
    _access: &MemoryAccess,
    _value: &MemoryValueDescriptor,
    _mask: Option<&MemoryValueDescriptor>,
) -> Result<(i32, MemoryValueDescriptor), CoreIrError> {
    Err(unsupported("mosaic.interpret.swap (TPU memory callback)"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaState {
    Started,
    Read,
    Completed,
}

impl DmaState {
    pub const STARTED: Self = Self::Started;
    pub const READ: Self = Self::Read;
    pub const COMPLETED: Self = Self::Completed;
}

/// DMA descriptor. Data movement is intentionally delegated to the native boundary.
#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DMA {
    pub id: usize,
    pub src_device_id: usize,
    pub src_local_core_id: usize,
    pub src_memory_space: usize,
    pub src_buffer_id: usize,
    pub src_transforms: Vec<RangeEntry>,
    pub dst_device_id: usize,
    pub dst_local_core_id: usize,
    pub dst_memory_space: usize,
    pub dst_buffer_id: usize,
    pub dst_transforms: Vec<RangeEntry>,
    pub src_sem_id: Option<usize>,
    pub dst_sem_id: usize,
    pub virtual_device_id: usize,
    pub clock: Option<NpVectorClock>,
    pub num_cores_per_device: usize,
    pub detect_races: bool,
    pub data_size_bytes: Option<usize>,
    pub state: DmaState,
}

impl DMA {
    pub fn data_size(&self) -> Result<usize, CoreIrError> {
        self.data_size_bytes.ok_or_else(|| {
            source_error(
                SourceErrorClass::AssertionError,
                "DMA data is not available",
            )
        })
    }

    pub const fn detect_races(&self) -> bool {
        self.detect_races
    }

    pub const fn src_global_core_id(&self) -> usize {
        self.src_device_id * self.num_cores_per_device + self.src_local_core_id
    }

    pub const fn dst_global_core_id(&self) -> usize {
        self.dst_device_id * self.num_cores_per_device + self.dst_local_core_id
    }

    pub fn execute_read(&mut self) -> Result<(), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.DMA.execute_read (TPU memory callback)",
        ))
    }

    pub fn execute_write(&mut self) -> Result<(), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.DMA.execute_write (TPU memory callback)",
        ))
    }

    pub fn execute_read_and_write(&mut self) -> Result<(), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.DMA.execute_read_and_write (TPU memory callback)",
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmaRequest {
    pub source: MemoryAccess,
    pub destination: MemoryAccess,
    pub dst_sem_id: usize,
    pub src_sem_id: Option<usize>,
}

pub fn dma_start(_token: i32, _request: &DmaRequest) -> Result<i32, CoreIrError> {
    Err(unsupported("mosaic.interpret.dma_start (TPU DMA callback)"))
}

pub fn dma_wait(
    _token: i32,
    _device_id: usize,
    _local_core_id: usize,
    _sem_id: usize,
    _size: usize,
) -> Result<i32, CoreIrError> {
    Err(unsupported("mosaic.interpret.dma_wait (TPU DMA callback)"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemaphoreRequest {
    pub device_id: usize,
    pub local_core_id: usize,
    pub sem_id: usize,
    pub value: i32,
    pub target_device_id: Option<usize>,
    pub target_local_core_id: Option<usize>,
}

pub fn semaphore_signal(_token: i32, _request: &SemaphoreRequest) -> Result<i32, CoreIrError> {
    Err(unsupported(
        "mosaic.interpret.semaphore_signal (TPU semaphore callback)",
    ))
}

pub fn semaphore_wait(_token: i32, _request: &SemaphoreRequest) -> Result<i32, CoreIrError> {
    Err(unsupported(
        "mosaic.interpret.semaphore_wait (TPU semaphore callback)",
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpretRegistration {
    pub primitive: String,
}

pub fn register_tpu_interpret_impl(primitive: impl Into<String>) -> InterpretRegistration {
    InterpretRegistration {
        primitive: primitive.into(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpretContext {
    pub grid_point: Option<Vec<usize>>,
    pub grid_mapping: String,
    pub mesh: Option<Vec<String>>,
    pub axis_sizes: BTreeMap<String, usize>,
    pub axis_indices: BTreeMap<String, usize>,
    pub device_id: usize,
    pub local_core_id: usize,
    pub mosaic_params: String,
    pub interpret_params: InterpretParams,
}

impl InterpretContext {
    pub fn replace(&self, changes: impl FnOnce(&mut Self)) -> Self {
        let mut next = self.clone();
        changes(&mut next);
        next
    }

    pub fn core_axis_names(&self) -> Vec<String> {
        self.mesh.clone().unwrap_or_default()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PallasCallContract {
    pub input_count: usize,
    pub output_count: usize,
    pub grid: Vec<usize>,
    pub debug: bool,
    pub name: Option<String>,
}

pub fn interpret_pallas_call(_contract: &PallasCallContract) -> Result<(), CoreIrError> {
    Err(unsupported(
        "mosaic.interpret.interpret_pallas_call (native interpreter)",
    ))
}
