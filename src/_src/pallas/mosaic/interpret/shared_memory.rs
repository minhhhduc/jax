//! Front-end contracts for `mosaic/interpret/shared_memory.py`.
//!
//! Semaphore synchronization is safe to provide in Rust. Array contents and
//! TPU memory execution remain an explicit native-provider boundary.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

use super::params::{
    BufferBounds, DmaExecutionMode, InterpretParams, LoggingMode, OutOfBoundsReads,
    UninitializedMemory,
};
use super::utils::RangeEntry;
use super::vector_clock::NpVectorClock;

pub type ThreadKey = (usize, usize);
pub type MemKey = (String, usize, usize, usize);

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::ValueError, message)
}

fn unsupported(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allocation {
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Buffer {
    pub allocation: Allocation,
    pub ref_count: usize,
    pub logical_shape: Vec<usize>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub itemsize: usize,
}

impl Buffer {
    pub fn new(
        shape: Vec<usize>,
        dtype: impl Into<String>,
        itemsize: usize,
        ref_count: usize,
        logical_shape: Option<Vec<usize>>,
    ) -> Result<Self, CoreIrError> {
        let logical_shape = logical_shape.unwrap_or_else(|| shape.clone());
        if logical_shape.len() != shape.len()
            || logical_shape
                .iter()
                .zip(&shape)
                .any(|(logical, content)| logical > content)
        {
            return Err(value_error(format!(
                "Logical shape {logical_shape:?} cannot be bigger than content shape {shape:?}."
            )));
        }
        let elements = shape.iter().try_fold(1usize, |product, dim| {
            product
                .checked_mul(*dim)
                .ok_or_else(|| value_error("buffer size exceeds usize"))
        })?;
        let size = itemsize
            .checked_mul(elements)
            .ok_or_else(|| value_error("buffer size exceeds usize"))?;
        Ok(Self {
            allocation: Allocation { size },
            ref_count,
            logical_shape,
            shape,
            dtype: dtype.into(),
            itemsize,
        })
    }

    pub fn decrease_ref_count(&mut self) -> Result<(), CoreIrError> {
        if self.ref_count == 0 {
            return Err(source_error(
                SourceErrorClass::AssertionError,
                "ref_count must be greater than zero",
            ));
        }
        self.ref_count -= 1;
        Ok(())
    }

    pub const fn has_zero_ref_count(&self) -> bool {
        self.ref_count == 0
    }

    pub const fn size(&self) -> usize {
        self.allocation.size
    }

    pub fn set_in_bounds_portion(
        &self,
        _range: &[RangeEntry],
        _value_shape: &[usize],
    ) -> Result<(), CoreIrError> {
        Err(unsupported("mosaic.interpret.Buffer.set_in_bounds_portion"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeAndDtype {
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl ShapeAndDtype {
    pub fn new(shape: Vec<usize>, dtype: impl Into<String>) -> Self {
        Self {
            shape,
            dtype: dtype.into(),
        }
    }
}

#[derive(Debug)]
struct SemaphoreState {
    count_by_core: Vec<i32>,
    clocks: Vec<Option<NpVectorClock>>,
}

/// Thread-safe interpreter semaphore with optional vector-clock synchronization.
#[derive(Debug)]
pub struct Semaphore {
    pub id: usize,
    pub detect_races: bool,
    dma_execution_mode: String,
    lock: Mutex<SemaphoreState>,
    cv: Condvar,
}

impl Semaphore {
    pub fn new(id: usize, num_cores: usize, detect_races: bool) -> Self {
        Self {
            id,
            detect_races,
            dma_execution_mode: "on_wait".to_owned(),
            lock: Mutex::new(SemaphoreState {
                count_by_core: vec![0; num_cores],
                clocks: vec![None; num_cores],
            }),
            cv: Condvar::new(),
        }
    }

    pub fn with_dma_execution_mode(
        id: usize,
        num_cores: usize,
        detect_races: bool,
        mode: DmaExecutionMode,
    ) -> Self {
        let mut semaphore = Self::new(id, num_cores, detect_races);
        semaphore.dma_execution_mode = match mode {
            DmaExecutionMode::Eager => "eager",
            DmaExecutionMode::OnWait => "on_wait",
        }
        .to_owned();
        semaphore
    }

    pub fn num_cores(&self) -> usize {
        self.lock.lock().unwrap().count_by_core.len()
    }

    pub fn dma_execution_mode(&self) -> &str {
        &self.dma_execution_mode
    }

    pub fn get_global_core_id(
        &self,
        device_id: usize,
        local_core_id: usize,
        num_cores_per_device: usize,
    ) -> usize {
        device_id * num_cores_per_device + local_core_id
    }

    pub fn signal(&self, inc: i32, global_core_id: usize, clock: Option<&NpVectorClock>) {
        let mut state = self.lock.lock().unwrap();
        state.count_by_core[global_core_id] += inc;
        if self.detect_races {
            if let Some(clock) = clock {
                match &mut state.clocks[global_core_id] {
                    Some(existing) => existing.update(clock),
                    None => state.clocks[global_core_id] = Some(clock.clone()),
                }
            }
        }
        self.cv.notify_all();
    }

    pub fn read(&self, global_core_id: usize) -> i32 {
        self.lock.lock().unwrap().count_by_core[global_core_id]
    }

    pub fn wait(&self, value: i32, global_core_id: usize) -> Option<NpVectorClock> {
        let mut state = self.lock.lock().unwrap();
        while state.count_by_core[global_core_id] < value {
            state = self.cv.wait(state).unwrap();
        }
        state.count_by_core[global_core_id] -= value;
        self.detect_races
            .then(|| state.clocks[global_core_id].clone())
            .flatten()
    }
}

/// Shared configuration and bookkeeping that can be represented without a TPU.
#[derive(Debug)]
pub struct GenericSharedMemory {
    pub num_devices: usize,
    pub out_of_bounds_reads: OutOfBoundsReads,
    pub dma_execution_mode: DmaExecutionMode,
    pub uninitialized_memory: UninitializedMemory,
    pub detect_races: bool,
    pub vector_clock_size: usize,
    pub buffer_bounds: Option<BufferBounds>,
    pub logging_mode: Option<LoggingMode>,
    mem: Mutex<HashMap<MemKey, Buffer>>,
    next_buffer_id: Mutex<HashMap<ThreadKey, usize>>,
    failure: Mutex<Option<String>>,
}

impl GenericSharedMemory {
    pub fn from_params(num_devices: usize, params: &InterpretParams) -> Result<Self, CoreIrError> {
        params.shared.validate()?;
        Ok(Self {
            num_devices,
            out_of_bounds_reads: params.shared.out_of_bounds_reads,
            dma_execution_mode: params.dma_execution_mode,
            uninitialized_memory: params.shared.uninitialized_memory,
            detect_races: params.shared.detect_races,
            vector_clock_size: params.shared.get_vector_clock_size(num_devices)?,
            buffer_bounds: Some(params.buffer_bounds),
            logging_mode: params.shared.logging_mode,
            mem: Mutex::new(HashMap::new()),
            next_buffer_id: Mutex::new(HashMap::new()),
            failure: Mutex::new(None),
        })
    }

    pub fn enable_logging(&self) -> bool {
        self.logging_mode
            .is_some_and(|mode| mode.contains(LoggingMode::SHARED_MEMORY))
    }

    pub fn thread_to_vc_position(&self, _thread: ThreadKey) -> Result<usize, CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.GenericSharedMemory.thread_to_vc_position",
        ))
    }

    pub fn incr_clock(
        &self,
        _thread: ThreadKey,
        _take_lock: bool,
    ) -> Result<NpVectorClock, CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.GenericSharedMemory.incr_clock",
        ))
    }

    pub fn get_next_buffer_id(&self, key: ThreadKey) -> usize {
        let mut ids = self.next_buffer_id.lock().unwrap();
        let id = ids.entry(key).or_insert(100);
        let current = *id;
        *id += 1;
        current
    }

    pub fn set_failed(
        &self,
        exception: impl Into<String>,
        failed_thread: Option<String>,
        _top_level: bool,
    ) {
        let mut failure = self.failure.lock().unwrap();
        if failure.is_none() {
            let exception = exception.into();
            *failure = Some(match failed_thread {
                Some(thread) => {
                    format!("Computation failed on {thread} with exception:\n\n{exception}")
                }
                None => format!("Computation failed with exception:\n\n{exception}"),
            });
        }
    }

    pub fn check_failed(&self) -> Result<(), CoreIrError> {
        if let Some(message) = self.failure.lock().unwrap().clone() {
            return Err(source_error(SourceErrorClass::RuntimeError, message));
        }
        Ok(())
    }

    pub fn allocate_buffer(&self, key: MemKey, buffer: Buffer) {
        self.mem.lock().unwrap().entry(key).or_insert(buffer);
    }

    pub fn deallocate_buffer(&self, key: &MemKey) -> Result<bool, CoreIrError> {
        let mut mem = self.mem.lock().unwrap();
        let buffer = mem
            .get_mut(key)
            .ok_or_else(|| source_error(SourceErrorClass::KeyError, format!("{key:?}")))?;
        buffer.decrease_ref_count()?;
        if buffer.has_zero_ref_count() {
            mem.remove(key);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn get_buffer_content(
        &self,
        _key: &MemKey,
        _range: &[RangeEntry],
        _thread: Option<ThreadKey>,
        _increment_clock: bool,
    ) -> Result<(Option<Vec<usize>>, ShapeAndDtype, Option<NpVectorClock>), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.GenericSharedMemory.get_buffer_content",
        ))
    }

    pub fn store_buffer_content(
        &self,
        _key: &MemKey,
        _range: &[RangeEntry],
        _value_shape: &[usize],
        _thread: ThreadKey,
        _increment_clock: bool,
    ) -> Result<(bool, ShapeAndDtype, Option<NpVectorClock>), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.GenericSharedMemory.store_buffer_content",
        ))
    }

    pub fn swap_buffer_content(
        &self,
        _key: &MemKey,
        _range: &[RangeEntry],
        _value_shape: &[usize],
        _mask_shape: Option<&[usize]>,
        _thread: ThreadKey,
        _increment_clock: bool,
    ) -> Result<(Option<Vec<usize>>, ShapeAndDtype, Option<NpVectorClock>), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.GenericSharedMemory.swap_buffer_content",
        ))
    }

    pub fn update_clocks(&self, threads: &[ThreadKey]) -> Result<(), CoreIrError> {
        if threads.is_empty() {
            return Err(value_error("at least one thread is required"));
        }
        Err(unsupported(
            "mosaic.interpret.GenericSharedMemory.update_clocks",
        ))
    }
}

/// TPU interpret shared-memory descriptor and semaphore registry.
#[derive(Debug)]
pub struct SharedMemory {
    pub generic: GenericSharedMemory,
    pub num_cores_per_device: usize,
    sem: Mutex<HashMap<usize, Arc<Semaphore>>>,
    fixed_id_sem: Mutex<HashMap<usize, Arc<Semaphore>>>,
    next_semaphore_id: Mutex<HashMap<ThreadKey, usize>>,
}

impl SharedMemory {
    pub fn new(
        num_devices: usize,
        num_cores_per_device: usize,
        params: &InterpretParams,
    ) -> Result<Self, CoreIrError> {
        if num_devices == 0 || num_cores_per_device == 0 {
            return Err(value_error(
                "num_devices and num_cores_per_device must be positive",
            ));
        }
        Ok(Self {
            generic: GenericSharedMemory::from_params(num_devices, params)?,
            num_cores_per_device,
            sem: Mutex::new(HashMap::new()),
            fixed_id_sem: Mutex::new(HashMap::new()),
            next_semaphore_id: Mutex::new(HashMap::new()),
        })
    }

    pub fn num_devices(&self) -> usize {
        self.generic.num_devices
    }

    pub fn num_cores(&self) -> usize {
        self.num_devices() * self.num_cores_per_device
    }

    pub fn detect_races(&self) -> bool {
        self.generic.detect_races
    }

    pub fn dma_execution_mode(&self) -> &'static str {
        match self.generic.dma_execution_mode {
            DmaExecutionMode::Eager => "eager",
            DmaExecutionMode::OnWait => "on_wait",
        }
    }

    pub fn get_global_core_id(&self, device_id: usize, local_core_id: usize) -> usize {
        device_id * self.num_cores_per_device + local_core_id
    }

    pub fn get_global_core_ids(&self, device_id: usize) -> Vec<usize> {
        (0..self.num_cores_per_device)
            .map(|core_id| self.get_global_core_id(device_id, core_id))
            .collect()
    }

    pub fn thread_to_vc_position(&self, thread: ThreadKey) -> usize {
        self.get_global_core_id(thread.0, thread.1)
    }

    pub fn global_core_id_to_thread(&self, global_core_id: usize) -> ThreadKey {
        (
            global_core_id / self.num_cores_per_device,
            global_core_id % self.num_cores_per_device,
        )
    }

    pub fn print(&self, _device_id: usize) {}

    fn get_semaphore(&self, sem_id: usize) -> Option<Arc<Semaphore>> {
        self.fixed_id_sem
            .lock()
            .unwrap()
            .get(&sem_id)
            .cloned()
            .or_else(|| self.sem.lock().unwrap().get(&sem_id).cloned())
    }

    pub fn append_semaphore_task(
        &self,
        _semaphore_id: usize,
        _global_core_id: usize,
    ) -> Result<(), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.SharedMemory.append_semaphore_task",
        ))
    }

    pub fn get_random_virtual_device_id(&self) -> Result<usize, CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.SharedMemory.get_random_virtual_device_id",
        ))
    }

    pub fn get_semaphores_and_increment_clock(
        &self,
        sem_ids: &[Option<usize>],
        global_core_id: usize,
    ) -> Result<(Vec<Option<Arc<Semaphore>>>, Option<NpVectorClock>), CoreIrError> {
        if global_core_id >= self.num_cores() {
            return Err(value_error(format!(
                "global core id {global_core_id} is out of range"
            )));
        }
        let semaphores = sem_ids
            .iter()
            .map(|sem_id| {
                sem_id.map_or(Ok(None), |id| {
                    self.get_semaphore(id).map(Some).ok_or_else(|| {
                        source_error(
                            SourceErrorClass::KeyError,
                            format!("Semaphore {id} not found"),
                        )
                    })
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((semaphores, None))
    }

    pub fn get_sempahores_with_nonzero_count(
        &self,
        device_id: usize,
    ) -> Vec<(Arc<Semaphore>, usize)> {
        let mut result = Vec::new();
        let mut semaphores = self
            .sem
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect::<Vec<_>>();
        semaphores.extend(self.fixed_id_sem.lock().unwrap().values().cloned());
        for semaphore in semaphores {
            for core_id in self.get_global_core_ids(device_id) {
                if semaphore.read(core_id) != 0 {
                    result.push((Arc::clone(&semaphore), core_id));
                }
            }
        }
        result
    }

    pub fn allocate_semaphores(&self, key: ThreadKey, num_semaphores: usize) -> usize {
        let mut ids = self.next_semaphore_id.lock().unwrap();
        let first = *ids.entry(key).or_insert(2000);
        *ids.get_mut(&key).unwrap() += num_semaphores;
        let mut semaphores = self.sem.lock().unwrap();
        for id in first..first.saturating_add(num_semaphores) {
            semaphores.entry(id).or_insert_with(|| {
                Arc::new(Semaphore::with_dma_execution_mode(
                    id,
                    self.num_cores(),
                    self.detect_races(),
                    self.generic.dma_execution_mode,
                ))
            });
        }
        first
    }

    pub fn guarantee_semaphore_with_fixed_id(&self, semaphore_id: usize) {
        self.fixed_id_sem
            .lock()
            .unwrap()
            .entry(semaphore_id)
            .or_insert_with(|| {
                Arc::new(Semaphore::with_dma_execution_mode(
                    semaphore_id,
                    self.num_cores(),
                    self.detect_races(),
                    self.generic.dma_execution_mode,
                ))
            });
    }

    pub fn update_clocks_for_device_barrier(&self, _device_id: usize) -> Result<(), CoreIrError> {
        Err(unsupported(
            "mosaic.interpret.SharedMemory.update_clocks_for_device_barrier",
        ))
    }
}
