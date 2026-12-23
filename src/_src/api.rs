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
use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Jaxpr, JaxprError, ShapedArray, SourceError,
    SourceErrorClass,
};
use crate::_src::dispatch::{device_to_host, execute_compiled, host_to_device};
use crate::_src::dtypes::{DType, DTypeKind};
use crate::_src::host_array::HostArray;
use crate::_src::interpreters::partial_eval::trace_to_jaxpr_dynamic;
use crate::_src::lax::eval::{HostPartialEvalRuntime, HostPartialEvalValueProvider};
use crate::_src::linear_util::{DebugInfo, ResultPaths};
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

/// Trace a Rust closure operating on `CoreIrValue` handles into a [`Jaxpr`]
/// and its hoisted closed-over constants (upstream `jax.make_jaxpr`).
pub fn trace_to_jaxpr<F>(
    fun: F,
    in_avals: &[ShapedArray],
) -> Result<(Jaxpr, Vec<CoreIrValue>), CoreIrError>
where
    F: FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    let aval_refs: Vec<AbstractValueRef> = in_avals
        .iter()
        .cloned()
        .map(AbstractValueRef::new)
        .collect();
    let arg_names = (0..in_avals.len()).map(|i| format!("arg{i}")).collect();
    let debug_info = DebugInfo::new(
        "make_jaxpr",
        "<closure>",
        Some(arg_names),
        ResultPaths::Unknown,
    );
    let (jaxpr, _out_avals, consts) = trace_to_jaxpr_dynamic(
        |_trace, args| fun(args).map_err(JaxprError::Core),
        &aval_refs,
        None,
        false,
        true,
        debug_info,
        None,
        &HostPartialEvalValueProvider,
        &HostPartialEvalRuntime,
    )
    .map_err(|err| match err {
        JaxprError::Core(core_err) => core_err,
        JaxprError::Source(src_err) => CoreIrError::Source(src_err),
        other => CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            other.to_string(),
        )),
    })?;
    let jaxpr = if consts.is_empty() {
        jaxpr
    } else {
        Jaxpr::from_legacy(&jaxpr, consts.clone()).map_err(|err| match err {
            JaxprError::Core(core_err) => core_err,
            JaxprError::Source(src_err) => CoreIrError::Source(src_err),
            other => CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                other.to_string(),
            )),
        })?
    };
    Ok((jaxpr, consts))
}

/// Trace a Rust closure into a [`Jaxpr`] using [`DynamicJaxprTrace`]
/// (upstream `jax.make_jaxpr`).
pub fn make_jaxpr<F>(fun: F, in_avals: &[ShapedArray]) -> Result<Jaxpr, CoreIrError>
where
    F: FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    trace_to_jaxpr(fun, in_avals).map(|(jaxpr, _consts)| jaxpr)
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

/// Validate the dtype and scalar-output contract shared by `grad` and
/// `value_and_grad` before tracing reaches the autodiff provider.
pub fn validate_grad_contract(
    argnums: &[usize],
    arg_dtypes: &[DType],
    output_shape: &[usize],
    output_dtype: DType,
    holomorphic: bool,
    allow_int: bool,
) -> Result<(), CoreIrError> {
    if argnums.is_empty() {
        return Err(type_error(
            "grad requires at least one differentiated argument",
        ));
    }
    for &argnum in argnums {
        let dtype = arg_dtypes.get(argnum).ok_or_else(|| {
            type_error(format!(
                "differentiating with respect to argnum={argnum} requires a corresponding positional argument"
            ))
        })?;
        if holomorphic {
            if dtype.kind() != DTypeKind::ComplexFloating {
                return Err(type_error(format!(
                    "grad with holomorphic=True requires inputs with complex dtype, but got {dtype}"
                )));
            }
        } else {
            let discrete = matches!(
                dtype.kind(),
                DTypeKind::Bool | DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
            );
            if discrete && !allow_int {
                return Err(type_error(format!(
                    "grad requires real- or complex-valued inputs, but got {dtype}; set allow_int=True for integer inputs"
                )));
            }
            if !crate::_src::dtypes::is_inexact(*dtype) && !discrete {
                return Err(type_error(format!(
                    "grad requires numerical-valued inputs, but got {dtype}"
                )));
            }
        }
    }
    if !output_shape.is_empty() {
        return Err(type_error(format!(
            "Gradient only defined for scalar-output functions; output shape was {output_shape:?}"
        )));
    }
    if holomorphic {
        if output_dtype.kind() != DTypeKind::ComplexFloating {
            return Err(type_error(format!(
                "grad with holomorphic=True requires outputs with complex dtype, but got {output_dtype}"
            )));
        }
    } else if output_dtype.kind() != DTypeKind::RealFloating {
        return Err(type_error(format!(
            "grad requires real-valued outputs, but got {output_dtype}"
        )));
    }
    Ok(())
}

/// Normalize Python-style derivative argument indices at the API boundary.
pub fn normalize_argnums(
    argnums: &[isize],
    positional_count: usize,
) -> Result<Vec<usize>, CoreIrError> {
    crate::_src::api_util::ensure_inbounds(false, positional_count, argnums)
        .map_err(CoreIrError::Source)
}

/// Preserve the source deprecation failure for removed reduction arguments.
pub fn validate_reduce_axes_empty(reduce_axes_nonempty: bool) -> Result<(), CoreIrError> {
    if reduce_axes_nonempty {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "reduce_axes argument to grad is deprecated",
        )));
    }
    Ok(())
}

/// Validate the flat leaf contract used by `jax.jvp` before AD tracing.
pub fn validate_jvp_contract(
    primals: &[&Array],
    tangents: &[&Array],
) -> Result<(), CoreIrError> {
    if primals.len() != tangents.len() {
        return Err(type_error(format!(
            "primal and tangent arguments to jax.jvp must have the same tree structure; got {} primal leaves and {} tangent leaves",
            primals.len(),
            tangents.len()
        )));
    }
    for (primal, tangent) in primals.iter().zip(tangents) {
        let expected = if crate::_src::dtypes::is_inexact(primal.dtype()) {
            primal.dtype()
        } else {
            DType::Float0
        };
        if tangent.dtype() != expected {
            return Err(type_error(format!(
                "primal and tangent arguments to jax.jvp do not match; dtypes must be equal, or in case of int/bool primal dtype the tangent dtype must be float0. Got primal dtype {} and so expected tangent dtype {}, but got {} instead.",
                primal.dtype(),
                expected,
                tangent.dtype()
            )));
        }
        if primal.shape() != tangent.shape() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "jvp called with different primal and tangent shapes; Got primal shape {:?} and tangent shape {:?}",
                    primal.shape(),
                    tangent.shape()
                ),
            )));
        }
    }
    Ok(())
}

/// Resolve the mapped axis size used by `vmap` from observed array axes.
pub fn validate_vmap_axis_size(
    mapped_sizes: &[usize],
    explicit_axis_size: Option<usize>,
) -> Result<usize, CoreIrError> {
    let mut sizes = mapped_sizes.to_vec();
    if let Some(size) = explicit_axis_size {
        if size == 0 {
            return Err(value_error("vmap axis_size must be a positive integer"));
        }
        sizes.push(size);
    }
    sizes.sort_unstable();
    sizes.dedup();
    match sizes.as_slice() {
        [size] => Ok(*size),
        [] => Err(value_error(
            "vmap must have at least one non-None value in in_axes or axis_size must be specified",
        )),
        _ => Err(value_error(
            "vmap got inconsistent sizes for array axes to be mapped",
        )),
    }
}

/// Validate the dtype subset accepted by `jacfwd`'s frontend contract.
pub fn validate_jacfwd_input(dtype: DType, holomorphic: bool) -> Result<(), CoreIrError> {
    if holomorphic {
        if dtype.kind() != DTypeKind::ComplexFloating {
            return Err(type_error(format!(
                "jacfwd with holomorphic=True requires inputs with complex dtype, but got {dtype}"
            )));
        }
    } else if dtype.kind() != DTypeKind::RealFloating {
        return Err(type_error(format!(
            "jacfwd requires real-valued inputs, but got {dtype}. For holomorphic differentiation, pass holomorphic=True. For differentiation of non-holomorphic functions involving complex inputs or integer inputs, use jax.jvp directly."
        )));
    }
    Ok(())
}

/// Validate the output dtype restriction that `jacfwd` applies in holomorphic mode.
pub fn validate_jacfwd_output(dtype: DType, holomorphic: bool) -> Result<(), CoreIrError> {
    if holomorphic && dtype.kind() != DTypeKind::ComplexFloating {
        return Err(type_error(format!(
            "jacfwd with holomorphic=True requires outputs with complex dtype, but got {dtype}"
        )));
    }
    Ok(())
}

/// Validate the mutually exclusive copy/donation flags of `device_put`.
pub fn validate_device_put_options(
    donate: bool,
    may_alias: Option<bool>,
) -> Result<(), CoreIrError> {
    if donate && may_alias == Some(true) {
        return Err(value_error("may_alias and donate cannot be True at the same time."));
    }
    Ok(())
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}
