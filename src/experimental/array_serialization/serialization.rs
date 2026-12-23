//! Frontend checkpointing contracts from `serialization.py`.

use serde_json::Value;
use std::fmt;

use super::tensorstore_impl;

pub use super::SerializationMetadata;

pub const CHECKPOINT_SUCCESS: &str = "checkpoint_write_success";
pub const DISTRIBUTED_SYSTEM_MSG: &str =
    "Please initialize the distributed system via `jax.distributed.initialize()` at the start of your program.";
pub const BARRIER_TIMED_OUT_MSG: &str = "Suggestions for possible fixes:\n* Check the logs to see if one or more processes failed.\n* Make sure the training and checkpointing endpoints are close geographically.\n* Try increasing the timeout you pass to GlobalAsyncCheckpointManager.";

pub fn get_tensorstore_spec(path: &str) -> Result<Value, String> {
    tensorstore_impl::get_tensorstore_spec(path, false, None, None, "zarr")
}

pub fn is_remote_storage(spec: &Value) -> bool {
    if let Some(path) = spec.as_str() {
        return path.starts_with("gs://") || path.starts_with("s3://");
    }
    let Some(object) = spec.as_object() else {
        return false;
    };
    for key in ["base", "kvstore"] {
        if let Some(nested) = object.get(key) {
            if is_remote_storage(nested) {
                return true;
            }
        }
    }
    matches!(
        object.get("driver").and_then(Value::as_str),
        Some("gcs" | "s3")
    )
}

pub fn checkpoint_key(key: usize) -> String {
    format!("tensorstore_checkpoint_{key}")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierTimeoutError {
    pub message: String,
}

impl fmt::Display for BarrierTimeoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BarrierTimeoutError {}

pub fn validate_distributed_state(process_count: usize, client_available: bool) -> Result<(), String> {
    if process_count > 1 && !client_available {
        return Err(DISTRIBUTED_SYSTEM_MSG.to_owned());
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct AsyncManager {
    pub timeout_secs: u64,
    pending: bool,
    error: Option<String>,
    count: Option<usize>,
}

impl AsyncManager {
    pub fn new(timeout_secs: u64) -> Self {
        Self { timeout_secs, pending: false, error: None, count: None }
    }

    pub fn start(&mut self, count: usize) {
        self.count = Some(count);
        self.pending = true;
    }

    pub fn set_error(&mut self, message: impl Into<String>) {
        self.error = Some(message.into());
    }

    pub fn check_for_errors(&mut self) -> Result<(), BarrierTimeoutError> {
        let Some(message) = self.error.take() else {
            return Ok(());
        };
        if message.contains("DEADLINE_EXCEEDED: Barrier timed out") {
            return Err(BarrierTimeoutError {
                message: format!("{message}\n{BARRIER_TIMED_OUT_MSG}"),
            });
        }
        Err(BarrierTimeoutError { message })
    }

    pub fn wait_until_finished(&mut self) -> Result<(), BarrierTimeoutError> {
        self.pending = false;
        self.check_for_errors()
    }

    pub fn pending(&self) -> bool {
        self.pending
    }

    pub fn count(&self) -> Option<usize> {
        self.count
    }
}

#[derive(Debug, Clone)]
pub struct GlobalAsyncCheckpointManager {
    pub async_manager: AsyncManager,
}

impl GlobalAsyncCheckpointManager {
    pub fn new(timeout_secs: u64, process_count: usize, client_available: bool) -> Result<Self, String> {
        validate_distributed_state(process_count, client_available)?;
        Ok(Self { async_manager: AsyncManager::new(timeout_secs) })
    }

    pub fn validate_batch(array_count: usize, spec_count: usize) -> Result<(), String> {
        if array_count != spec_count {
            return Err(format!(
                "The number of arrays ({array_count}) must equal the number of TensorStore specs ({spec_count})."
            ));
        }
        Ok(())
    }

    pub fn serialize_with_paths(&mut self, paths: &[&str]) -> Result<Vec<Value>, String> {
        let specs = paths
            .iter()
            .map(|path| get_tensorstore_spec(path))
            .collect::<Result<Vec<_>, _>>()?;
        self.async_manager.start(self.async_manager.count().unwrap_or(0) + 1);
        Ok(specs)
    }
}

pub type GlobalAsyncCheckpointManagerBase = GlobalAsyncCheckpointManager;
