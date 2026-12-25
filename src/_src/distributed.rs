//! Port of `jax/_src/distributed.py` (multi-process initialization state).

use std::sync::{LazyLock, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedState {
    pub coordinator_address: Option<String>,
    pub num_processes: usize,
    pub process_id: usize,
    pub local_device_ids: Vec<usize>,
    pub partition_index: Option<usize>,
    pub coordinator_bind_address: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DistributedInitOptions {
    pub coordinator_address: Option<String>,
    pub num_processes: Option<usize>,
    pub process_id: Option<usize>,
    pub local_device_ids: Vec<usize>,
    pub coordinator_bind_address: Option<String>,
    pub partition_index: Option<usize>,
}

static STATE: LazyLock<Mutex<Option<DistributedState>>> = LazyLock::new(|| Mutex::new(None));

pub fn is_initialized() -> bool {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

pub fn initialize(
    coordinator_address: Option<String>,
    num_processes: usize,
    process_id: usize,
) -> Result<(), &'static str> {
    initialize_with_options(DistributedInitOptions {
        coordinator_address,
        num_processes: Some(num_processes),
        process_id: Some(process_id),
        ..DistributedInitOptions::default()
    })
}

pub fn initialize_with_options(options: DistributedInitOptions) -> Result<(), &'static str> {
    let num_processes = options.num_processes.ok_or("Number of processes must be defined.")?;
    let process_id = options.process_id.ok_or("The process id of the current process must be defined.")?;
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return Err("jax.distributed.initialize() has already been called.");
    }
    if options.coordinator_address.is_none() {
        return Err("coordinator_address should be defined.");
    }
    if num_processes == 0 || process_id >= num_processes {
        return Err("process_id and num_processes must be nonnegative, with process_id < num_processes.");
    }
    *guard = Some(DistributedState {
        coordinator_address: options.coordinator_address,
        num_processes,
        process_id,
        local_device_ids: options.local_device_ids,
        partition_index: options.partition_index,
        coordinator_bind_address: options.coordinator_bind_address,
    });
    Ok(())
}

pub fn shutdown() {
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn current_state() -> Option<DistributedState> {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}
