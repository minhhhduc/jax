//! Public JAX runtime and compilation API surface (upstream `jax/_src/api.py`).
//!
//! Connects [`Array`], [`xla_bridge`], [`compiler`], and [`dispatch`] without
//! fabricating a fake backend or silent JIT passthrough: [`jit_compile_jaxpr`]
//! lowers through StableHLO and compiles via PJRT.

use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::PjrtLoadedExecutable;

use crate::_src::array::Array;
use crate::_src::compiler::{
    CompileOptions, CompilerError, compile_jaxpr, compile_jaxpr_with_options,
};
use crate::_src::core::{CoreIrError, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::dispatch::{device_to_host, execute_compiled, host_to_device};
use crate::_src::host_array::HostArray;
use crate::_src::xla_bridge::{self, PjrtBackend, XlaBridgeError};

/// A Jaxpr compiled to a real PJRT loaded executable.
pub struct JitCompiled {
    executable: PjrtLoadedExecutable,
}

impl JitCompiled {
    /// Return a reference to the underlying [`PjrtLoadedExecutable`].
    pub fn executable(&self) -> &PjrtLoadedExecutable {
        &self.executable
    }

    /// Return the replica count reported by the native executable.
    pub fn num_replicas(&self) -> Result<usize, CompilerError> {
        Ok(self.executable.get_executable()?.num_replicas()?)
    }

    /// Return the partition count reported by the native executable.
    pub fn num_partitions(&self) -> Result<usize, CompilerError> {
        Ok(self.executable.get_executable()?.num_partitions()?)
    }

    /// Return output dimensions copied from the native executable metadata.
    pub fn output_dimensions(&self) -> Result<Vec<Vec<i64>>, CompilerError> {
        Ok(self.executable.get_executable()?.output_dimensions()?)
    }

    /// Execute the compiled program on device-backed [`Array`] arguments.
    pub fn call(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Vec<Array>, CoreIrError> {
        execute_compiled(&self.executable, args, device)
    }
}

/// Lower `jaxpr` to StableHLO and compile it on `client`, returning a callable
/// [`JitCompiled`] handle.
pub fn jit_compile_jaxpr(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    compile_options: &[u8],
) -> Result<JitCompiled, CompilerError> {
    let executable = compile_jaxpr(client, module_name, jaxpr, compile_options)?;
    Ok(JitCompiled { executable })
}

/// Lower `jaxpr` and compile it with front-end topology options on `client`.
pub fn jit_compile_jaxpr_with_options(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    options: CompileOptions,
) -> Result<JitCompiled, CompilerError> {
    let executable = compile_jaxpr_with_options(client, module_name, jaxpr, options)?;
    Ok(JitCompiled { executable })
}

/// Transfer a [`HostArray`] onto `device`, returning a device-backed [`Array`].
pub fn device_put(
    client: &PjrtClient,
    device: &PjrtDevice,
    host: &HostArray,
) -> Result<Array, CoreIrError> {
    host_to_device(client, device, host)
}

/// Copy an [`Array`] back to host storage as a [`HostArray`].
pub fn device_get(array: &Array) -> Result<HostArray, CoreIrError> {
    device_to_host(array)
}

/// Block until a device-backed [`Array`]'s ready event completes.
pub fn block_until_ready(array: &Array) -> Result<(), CoreIrError> {
    if let Some(buffer) = array.as_buffer() {
        let event = buffer.ready_event().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT ready_event error: {e}"),
            ))
        })?;
        event.await_ready().map_err(|e| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("PJRT await_ready error: {e}"),
            ))
        })?;
    }
    Ok(())
}

/// Return all devices known to `backend`.
pub fn devices(backend: &PjrtBackend) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
    xla_bridge::devices(&backend.client)
}

/// Return all addressable (local) devices known to `backend`.
pub fn local_devices(backend: &PjrtBackend) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
    xla_bridge::local_devices(&backend.client)
}

/// Return total device count for `backend`.
pub fn device_count(backend: &PjrtBackend) -> Result<usize, XlaBridgeError> {
    xla_bridge::device_count(&backend.client)
}

/// Return addressable (local) device count for `backend`.
pub fn local_device_count(backend: &PjrtBackend) -> Result<usize, XlaBridgeError> {
    xla_bridge::local_device_count(&backend.client)
}

/// Return the number of processes represented by `backend`.
pub fn process_count(backend: &PjrtBackend) -> Result<usize, XlaBridgeError> {
    xla_bridge::process_count(&backend.client)
}

/// Return all process indices represented by `backend`.
pub fn process_indices(backend: &PjrtBackend) -> Result<Vec<i32>, XlaBridgeError> {
    xla_bridge::process_indices(&backend.client)
}

/// Return devices local to the requested process, defaulting to this process.
pub fn local_devices_for_process(
    backend: &PjrtBackend,
    process_index: Option<i32>,
) -> Result<Vec<PjrtDevice>, XlaBridgeError> {
    xla_bridge::local_devices_for_process(&backend.client, process_index)
}

/// Return the process index reported by `backend`.
pub fn process_index(backend: &PjrtBackend) -> Result<i32, XlaBridgeError> {
    xla_bridge::process_index(&backend.client)
}

/// Return the validated PJRT C API version advertised by `backend`.
pub fn backend_pjrt_c_api_version(backend: &PjrtBackend) -> (i32, i32) {
    backend.pjrt_c_api_version()
}

/// Return the canonical platform name reported by `backend` (e.g. `"cpu"`).
pub fn default_backend(backend: &PjrtBackend) -> Result<String, XlaBridgeError> {
    xla_bridge::default_backend(&backend.client)
}
