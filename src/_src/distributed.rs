//! Port of `jax/_src/distributed.py` (multi-process initialization state).

use std::sync::{LazyLock, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedState {
    pub coordinator_address: Option<String>,
    pub num_processes: usize,
    pub process_id: usize,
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
    if num_processes == 0 || process_id >= num_processes {
        return Err("Invalid num_processes or process_id.");
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return Err("jax.distributed.initialize() has already been called.");
    }
    *guard = Some(DistributedState {
        coordinator_address,
        num_processes,
        process_id,
    });
    Ok(())
}

pub fn shutdown() {
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn current_state() -> Option<DistributedState> {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}
