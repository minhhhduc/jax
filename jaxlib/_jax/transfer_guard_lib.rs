//! Contract for `jaxlib._jax.transfer_guard_lib`.

use std::sync::{Arc, Mutex};

pub use super::guard_lib::{GuardState as TransferGuardState, TransferGuardLevel};

pub fn global_state() -> TransferGuardState {
    super::guard_lib::global_state()
}

pub fn thread_local_state() -> TransferGuardState {
    super::guard_lib::thread_local_state()
}

#[derive(Clone, Default)]
pub struct TestingScopedLogSink {
    logs: Arc<Mutex<Vec<String>>>,
}

impl TestingScopedLogSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn logs(&self) -> Vec<String> {
        self.logs
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }
}
