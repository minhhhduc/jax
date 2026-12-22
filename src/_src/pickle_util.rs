//! Provider-backed contract for `jax._src.pickle_util`.
//!
//! Cloudpickle is a Python/runtime dependency. Rust exposes the same byte
//! boundary and lets the embedding runtime install the serializer explicitly.

use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

use super::core::CoreIrValue;

/// Errors returned by the host serialization provider.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PickleError {
    MissingCloudpickle,
    Provider(String),
}

impl fmt::Display for PickleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingCloudpickle => formatter.write_str("No module named \"cloudpickle\""),
            Self::Provider(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for PickleError {}

/// Host implementation of the cloudpickle byte contract.
pub trait PickleProvider: Send + Sync {
    fn dumps(&self, value: &CoreIrValue) -> Result<Vec<u8>, PickleError>;
    fn loads(&self, data: &[u8]) -> Result<CoreIrValue, PickleError>;
}

static PICKLE_PROVIDER: OnceLock<RwLock<Option<Arc<dyn PickleProvider>>>> = OnceLock::new();

fn provider() -> &'static RwLock<Option<Arc<dyn PickleProvider>>> {
    PICKLE_PROVIDER.get_or_init(|| RwLock::new(None))
}

/// Install or clear the runtime serializer used by [`dumps`] and [`loads`].
pub fn set_pickle_provider(value: Option<Arc<dyn PickleProvider>>) {
    *provider().write().expect("pickle provider lock poisoned") = value;
}

pub fn has_pickle_provider() -> bool {
    provider()
        .read()
        .expect("pickle provider lock poisoned")
        .is_some()
}

/// Serialize one host value through the installed cloudpickle provider.
pub fn dumps(value: &CoreIrValue) -> Result<Vec<u8>, PickleError> {
    let provider = provider()
        .read()
        .expect("pickle provider lock poisoned")
        .clone()
        .ok_or(PickleError::MissingCloudpickle)?;
    provider.dumps(value)
}

/// Deserialize one host value through the installed cloudpickle provider.
pub fn loads(data: &[u8]) -> Result<CoreIrValue, PickleError> {
    let provider = provider()
        .read()
        .expect("pickle provider lock poisoned")
        .clone()
        .ok_or(PickleError::MissingCloudpickle)?;
    provider.loads(data)
}
