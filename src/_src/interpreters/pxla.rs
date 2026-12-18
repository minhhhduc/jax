//! Multi-device / mesh executable lowering metadata and execution dispatch
//! (upstream `jax/_src/interpreters/pxla.py`).

use jaxlib::pjrt_client::PjrtDevice;
use jaxlib::pjrt_executable::PjrtLoadedExecutable;

use crate::_src::array::Array;
use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dispatch::execute_compiled;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Partitioned/replicated execution metadata matching `pxla.MeshExecutable`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshExecutableInfo {
    pub num_replicas: usize,
    pub num_partitions: usize,
    pub num_devices: usize,
}

impl MeshExecutableInfo {
    /// Construct and validate mesh executable topology metadata.
    pub fn new(num_replicas: usize, num_partitions: usize) -> Result<Self, CoreIrError> {
        if num_replicas == 0 || num_partitions == 0 {
            return Err(value_error(
                "num_replicas and num_partitions must be positive",
            ));
        }
        let num_devices = num_replicas
            .checked_mul(num_partitions)
            .ok_or_else(|| value_error("num_replicas * num_partitions overflows usize"))?;
        Ok(Self {
            num_replicas,
            num_partitions,
            num_devices,
        })
    }

    /// Extract topology metadata directly from a compiled [`PjrtLoadedExecutable`].
    pub fn from_loaded(loaded: &PjrtLoadedExecutable) -> Result<Self, CoreIrError> {
        let executable = loaded.get_executable().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT get_executable error: {e}"),
            ))
        })?;
        let num_replicas = executable.num_replicas().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT num_replicas error: {e}"),
            ))
        })?;
        let num_partitions = executable.num_partitions().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT num_partitions error: {e}"),
            ))
        })?;
        Self::new(num_replicas, num_partitions)
    }
}

/// A compiled mesh executable pairing its [`PjrtLoadedExecutable`] with its
/// validated topology metadata.
pub struct MeshExecutable {
    info: MeshExecutableInfo,
    loaded: PjrtLoadedExecutable,
}

impl MeshExecutable {
    /// Wrap a compiled executable after reading its replica/partition topology.
    pub fn from_loaded(loaded: PjrtLoadedExecutable) -> Result<Self, CoreIrError> {
        let info = MeshExecutableInfo::from_loaded(&loaded)?;
        Ok(Self { info, loaded })
    }

    /// Return the executable topology metadata.
    pub fn info(&self) -> &MeshExecutableInfo {
        &self.info
    }

    /// Execute on the supplied device-backed [`Array`] inputs.
    pub fn call(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Vec<Array>, CoreIrError> {
        execute_compiled(&self.loaded, args, device)
    }
}
