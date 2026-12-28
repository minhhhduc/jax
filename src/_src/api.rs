//! Public JAX runtime and compilation API surface (upstream `jax/_src/api.py`).
//!
//! Connects [`Array`], [`xla_bridge`], [`compiler`], [`dispatch`], and the
//! AD/batching/remat/partial-eval interpreters without fabricating a fake
//! backend or silent JIT passthrough: [`jit`] and [`jit_compile_jaxpr`] lower
//! through StableHLO and compile via PJRT.

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Once, RwLock};

use indexmap::IndexMap;
use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::PjrtLoadedExecutable;
use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use crate::_src::ad_checkpoint::{self, RematPolicy};
use crate::_src::ad_util::{self, AdUtilProvider, Zero};
use crate::_src::array::Array;
use crate::_src::compiler::{
    CompileOptions, CompilerError, compile_jaxpr, compile_jaxpr_with_options, compile_stablehlo,
    compile_stablehlo_with_options,
};
use crate::_src::core::{value_error, 
    self, AbstractValue, AbstractValueRef, AvalComparison, CoreIrError, CoreIrValue,
    EvalOutput, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprError, JaxprEvalProvider, JaxprParams, JaxprTuple, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass, TraceRef,
};
use crate::_src::dispatch::{
    device_to_host, execute_compiled_raw, host_to_device, jaxpr_has_primitive_name,
};
use crate::_src::dtypes::{DType, DTypeKind};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use crate::_src::interpreters::ad::{self, AdProvider, UndefinedPrimal};
use crate::_src::interpreters::batching::{
    self, AxisData, BatchDim, BatchProvider, OutAxisDest,
};
use crate::_src::interpreters::mlir::{
    lower_jaxpr_to_stablehlo_with_consts, lower_jaxpr_to_stablehlo_with_consts_for_platform,
    lowering_platform_for_name,
};
use crate::_src::interpreters::partial_eval::{
    self, DceProvider, DynamicJaxprTrace, DynamicJaxprTracer, PartialEvalRuntime,
    PartialEvalValueProvider, trace_to_jaxpr_dynamic,
};
use crate::_src::lax::eval::{
    HostPartialEvalRuntime, HostPartialEvalValueProvider,
};
use crate::_src::lax::lax::{self, DotDimensionNumbers};
use crate::_src::linear_util::{DebugInfo, ResultPaths};
use crate::_src::source_info_util::{NameStack, SourceInfo, new_source_info};
use crate::_src::tree_util::{RustTreeTuple, RustTreeValue};
use crate::_src::xla_bridge::{self, PjrtBackend, XlaBridgeError};

pub use crate::_src::custom_derivatives::{CustomJvp, CustomVjp, custom_jvp, custom_vjp};

/// Environment variable naming the default CPU PJRT plugin library path.
pub const PJRT_CPU_PLUGIN_PATH_ENV: &str = "PJRT_CPU_PLUGIN_PATH";

static CACHE_GENERATION: AtomicU64 = AtomicU64::new(0);
static API_RULES_INIT: Once = Once::new();

thread_local! {
    static DEFAULT_CPU_BACKEND: RefCell<Option<Rc<PjrtBackend>>> = const { RefCell::new(None) };
    static DISABLE_JIT_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Clear all compiled executable caches created by [`jit`] and
/// [`jit_with_options`].
pub fn clear_caches() {
    CACHE_GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// Execute `f` with JIT compilation temporarily disabled on the current thread
/// (upstream `jax.disable_jit()`).
pub fn disable_jit<R>(f: impl FnOnce() -> R) -> R {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DISABLE_JIT_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    DISABLE_JIT_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let _guard = Guard;
    f()
}

fn default_cpu_plugin_path() -> Option<PathBuf> {
    std::env::var_os(PJRT_CPU_PLUGIN_PATH_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(xla_bridge::default_backend_plugin_path)
}

/// Lazily load and cache the default CPU [`PjrtBackend`] for the current thread
/// from `PJRT_CPU_PLUGIN_PATH` (falling back to `JAX_PJRT_PLUGIN_PATH`),
/// honoring `JAX_NUM_CPU_DEVICES` and `XLA_FLAGS` through [`xla_bridge`].
pub fn default_cpu_backend() -> Result<Rc<PjrtBackend>, XlaBridgeError> {
    DEFAULT_CPU_BACKEND.with(|cell| {
        if let Some(existing) = cell.borrow().as_ref() {
            return Ok(Rc::clone(existing));
        }
        let path = default_cpu_plugin_path().ok_or(XlaBridgeError::NoDefaultBackend)?;
        // SAFETY: The user-configured PJRT CPU plugin path is loaded and pinned
        // for the process lifetime by `xla_bridge::PjrtBackend::load_cpu`.
        let backend = Rc::new(unsafe { PjrtBackend::load_cpu(path)? });
        *cell.borrow_mut() = Some(Rc::clone(&backend));
        Ok(backend)
    })
}

/// Transfer a [`NdArrayValue`] onto device 0 of [`default_cpu_backend`].
pub fn device_put_default(host: &NdArrayValue) -> Result<Array, CoreIrError> {
    let backend = default_cpu_backend().map_err(|err| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            format!("default PJRT CPU backend unavailable: {err}"),
        ))
    })?;
    let devices = backend.local_devices().map_err(|err| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            format!("failed to query default PJRT local devices: {err}"),
        ))
    })?;
    let device = devices.first().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            "default PJRT CPU backend exposes no addressable devices",
        ))
    })?;
    device_put(&backend.client, device, host)
}

/// Uniform callable contract shared by all JAX transformations (`jit`, `grad`,
/// `value_and_grad`, `vmap`, `remat`, `checkpoint`, `jvp`, `vjp`).
///
/// Automatically implemented for every Rust function item or closure matching
/// `Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>`, as well as
/// every transformation wrapper so compositions like `jit(grad(f))`,
/// `vmap(grad(f))`, `grad(grad(f))`, and `jit(vmap(grad(f)))` nest directly.
pub trait JaxCallable {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>;

    /// Optional custom JVP override invoked by [`jvp`].
    fn custom_jvp_override(
        &self,
        _primals: &[CoreIrValue],
        _tangents: &[CoreIrValue],
    ) -> Option<Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>> {
        None
    }

    /// Optional custom VJP override invoked by [`grad`] / [`value_and_grad`].
    fn custom_vjp_value_and_grad(
        &self,
        _args: &[CoreIrValue],
        _options: &GradOptions,
    ) -> Option<Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>> {
        None
    }

    /// Invoke a single-input, single-output callable.
    fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        let mut out = self.call_values(std::slice::from_ref(x))?;
        if out.len() != 1 {
            return Err(value_error(format!(
                "call1 expected 1 output, got {}",
                out.len()
            )));
        }
        Ok(out.pop().expect("checked length 1"))
    }

    /// Invoke a two-input, single-output callable.
    fn call2(&self, x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        let mut out = self.call_values(&[Arc::clone(x), Arc::clone(y)])?;
        if out.len() != 1 {
            return Err(value_error(format!(
                "call2 expected 1 output, got {}",
                out.len()
            )));
        }
        Ok(out.pop().expect("checked length 1"))
    }
}

impl<F> JaxCallable for F
where
    F: Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self(args)
    }
}

impl<F, J> CustomJvp<F, J>
where
    F: Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    /// Invoke a single-input, single-output wrapped primal callable even when
    /// the registered JVP rule uses a typed scalar signature.
    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        let mut out = (self.fun())(std::slice::from_ref(x))?;
        if out.len() != 1 {
            return Err(value_error(format!(
                "call1 expected 1 output, got {}",
                out.len()
            )));
        }
        Ok(out.pop().expect("checked length 1"))
    }
}

impl<F> JaxCallable for CustomJvp<F, ()>
where
    F: Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        (self.fun())(args)
    }
}

impl<F> JaxCallable for CustomVjp<F, (), ()>
where
    F: Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        (self.fun())(args)
    }
}

impl<F, J> JaxCallable for CustomJvp<F, J>
where
    F: Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
    J: Fn(&[CoreIrValue], &[CoreIrValue]) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        (self.fun())(args)
    }

    fn custom_jvp_override(
        &self,
        primals: &[CoreIrValue],
        tangents: &[CoreIrValue],
    ) -> Option<Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>> {
        if !self.has_jvp() {
            return None;
        }
        Some(self.call_jvp(primals, tangents).and_then(|res| res))
    }
}

#[doc(hidden)]
pub trait CustomVjpFwd {
    type Res;
    fn run_fwd(&self, args: &[CoreIrValue]) -> (Vec<CoreIrValue>, Self::Res);
}

impl<T, R> CustomVjpFwd for T
where
    T: Fn(&[CoreIrValue]) -> (Vec<CoreIrValue>, R),
{
    type Res = R;
    fn run_fwd(&self, args: &[CoreIrValue]) -> (Vec<CoreIrValue>, R) {
        self(args)
    }
}

impl<F, Fwd, Bwd> JaxCallable for CustomVjp<F, Fwd, Bwd>
where
    F: Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
    Fwd: CustomVjpFwd,
    Bwd: Fn(Fwd::Res, &[CoreIrValue]) -> Vec<CoreIrValue>,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        (self.fun())(args)
    }

    fn custom_vjp_value_and_grad(
        &self,
        args: &[CoreIrValue],
        options: &GradOptions,
    ) -> Option<Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>> {
        let (fwd, bwd) = match (self.fwd(), self.bwd()) {
            (Some(fwd), Some(bwd)) => (fwd, bwd),
            _ => return None,
        };
        let run = || -> Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
            let arg_dtypes: Vec<DType> = args
                .iter()
                .map(|a| Ok(shaped_array_of_value(a)?.dtype()))
                .collect::<Result<_, CoreIrError>>()?;
            let (outs, res) = fwd.run_fwd(args);
            if outs.is_empty() {
                return Err(type_error(
                    "grad requires a function returning at least one output",
                ));
            }
            if options.has_aux && outs.len() < 2 {
                return Err(type_error(format!(
                    "grad with has_aux=True requires fun to return at least 2 outputs (value, aux), got {}",
                    outs.len()
                )));
            }
            if !options.has_aux && outs.len() != 1 {
                return Err(type_error(format!(
                    "grad requires a scalar-output function returning 1 output, got {}",
                    outs.len()
                )));
            }
            let primary_aval = shaped_array_of_value(&outs[0])?;
            let out_shape = shaped_usize_dims(&primary_aval)?;
            validate_grad_contract(
                &options.argnums,
                &arg_dtypes,
                &out_shape,
                primary_aval.dtype(),
                options.holomorphic,
                options.allow_int,
            )?;
            let one = ones_scalar_of_dtype(primary_aval.dtype())?;
            let raw_grads = bwd(res, &[one]);
            let ordered_grads = options
                .argnums
                .iter()
                .map(|&idx| {
                    raw_grads.get(idx).cloned().ok_or_else(|| {
                        value_error(format!(
                            "custom_vjp backward returned {} gradients, missing argnum {idx}",
                            raw_grads.len()
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let aux = if options.has_aux {
                outs[1..].to_vec()
            } else {
                Vec::new()
            };
            Ok((Arc::clone(&outs[0]), aux, ordered_grads))
        };
        Some(run())
    }
}

mod jit;
pub use jit::*;
/// Configuration options for [`grad_with_options`] and
/// [`value_and_grad_with_options`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GradOptions {
    pub argnums: Vec<usize>,
    pub has_aux: bool,
    pub holomorphic: bool,
    pub allow_int: bool,
}

impl Default for GradOptions {
    fn default() -> Self {
        Self {
            argnums: vec![0],
            has_aux: false,
            holomorphic: false,
            allow_int: false,
        }
    }
}

impl GradOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_argnum(mut self, argnum: usize) -> Self {
        self.argnums = vec![argnum];
        self
    }

    pub fn with_argnums(mut self, argnums: impl Into<Vec<usize>>) -> Self {
        self.argnums = argnums.into();
        self
    }

    pub fn with_has_aux(mut self, has_aux: bool) -> Self {
        self.has_aux = has_aux;
        self
    }

    pub fn with_holomorphic(mut self, holomorphic: bool) -> Self {
        self.holomorphic = holomorphic;
        self
    }

    pub fn with_allow_int(mut self, allow_int: bool) -> Self {
        self.allow_int = allow_int;
        self
    }
}

/// Configuration options for [`vmap_with_options`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VmapOptions {
    /// Per-argument batch axis (`None` = unmapped/broadcast, `Some(axis)` = mapped).
    /// Empty defaults to mapping every argument along axis `0`.
    pub in_axes: Vec<Option<isize>>,
    /// Per-output batch axis (`None` = unmapped, `Some(axis)` = mapped).
    /// Empty defaults to placing every mapped output along axis `0`.
    pub out_axes: Vec<Option<isize>>,
    pub axis_name: Option<String>,
    pub axis_size: Option<usize>,
}

impl VmapOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_in_axes(mut self, in_axes: impl Into<Vec<Option<isize>>>) -> Self {
        self.in_axes = in_axes.into();
        self
    }

    pub fn with_out_axes(mut self, out_axes: impl Into<Vec<Option<isize>>>) -> Self {
        self.out_axes = out_axes.into();
        self
    }

    pub fn with_axis_name(mut self, axis_name: impl Into<String>) -> Self {
        self.axis_name = Some(axis_name.into());
        self
    }

    pub fn with_axis_size(mut self, axis_size: usize) -> Self {
        self.axis_size = Some(axis_size);
        self
    }
}

/// Configuration options for [`remat_with_options`] and
/// [`checkpoint_with_options`].
#[derive(Clone)]
pub struct RematOptions {
    pub prevent_cse: bool,
    pub policy: Option<RematPolicy>,
}

impl Default for RematOptions {
    fn default() -> Self {
        Self {
            prevent_cse: true,
            policy: None,
        }
    }
}

impl RematOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_prevent_cse(mut self, prevent_cse: bool) -> Self {
        self.prevent_cse = prevent_cse;
        self
    }

    pub fn with_policy(mut self, policy: RematPolicy) -> Self {
        self.policy = Some(policy);
        self
    }
}

// ---------------------------------------------------------------------------
// `jit` wrapper with per-shape/dtype PJRT executable caching
// ---------------------------------------------------------------------------

mod transforms;
pub use transforms::*;
/// Transfer a [`NdArrayValue`] onto `device`, returning a device-backed [`Array`].
pub fn device_put(
    client: &PjrtClient,
    device: &PjrtDevice,
    host: &NdArrayValue,
) -> Result<Array, CoreIrError> {
    host_to_device(client, device, host)
}

/// Copy an [`Array`] back to host storage as a [`NdArrayValue`].
pub fn device_get(array: &Array) -> Result<NdArrayValue, CoreIrError> {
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

// ---------------------------------------------------------------------------
// Frontend contract validators (preserved from baseline)
// ---------------------------------------------------------------------------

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
        return Err(value_error(
            "may_alias and donate cannot be True at the same time.",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal interpreter providers and standard lax AD/batching rules
// ---------------------------------------------------------------------------

/// `ShapedArray` wrapper supplying `to_ct_aval` for reverse-mode cotangents on
/// unsharded arrays without modifying `src/_src/core.rs`.
#[derive(Clone, Debug)]
struct AdShapedAval(ShapedArray);

impl AbstractValue for AdShapedAval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<AdShapedAval>())
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(AdShapedAval(self.0.tangent_aval())))
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(AdShapedAval(self.0.tangent_aval())))
    }

    fn comparison(&self) -> Option<AvalComparison> {
        AbstractValue::comparison(&self.0)
    }

    fn weak_type(&self) -> Option<bool> {
        AbstractValue::weak_type(&self.0)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        AbstractValue::source_repr(&self.0)
    }

    fn str_short(&self, short_dtypes: bool, mesh_axis_types: bool) -> Result<String, SourceError> {
        AbstractValue::str_short(&self.0, short_dtypes, mesh_axis_types)
    }
}

fn upgrade_aval_for_ct(aval: &AbstractValueRef) -> AbstractValueRef {
    if let Ok(shaped) = aval_to_shaped(aval) {
        AbstractValueRef::new(AdShapedAval(shaped))
    } else {
        aval.clone()
    }
}

fn run_backward_pass(
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    primals_in: &[CoreIrValue],
    cts_in: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<(Vec<CoreIrValue>, IndexMap<String, CoreIrValue>), CoreIrError> {
    let active_trace = find_active_dynamic_trace(primals_in)
        .or_else(|| find_active_dynamic_trace(cts_in))
        .or_else(|| find_active_dynamic_trace(consts));
    let _trace_guard = push_active_dynamic_trace(active_trace);

    let mut wrapped_primals = Vec::with_capacity(primals_in.len());
    let mut is_accum = Vec::with_capacity(primals_in.len());
    for x in primals_in {
        if let Some(up) = (&**x as &dyn Any).downcast_ref::<UndefinedPrimal>() {
            let ct_aval = upgrade_aval_for_ct(&up.aval);
            let acc = ad::GradAccum::val(ct_aval, None, provider)?;
            wrapped_primals.push(Arc::new(acc) as CoreIrValue);
            is_accum.push(true);
        } else {
            wrapped_primals.push(Arc::clone(x));
            is_accum.push(false);
        }
    }
    let logs = ad::backward_pass3(jaxpr, false, consts, &wrapped_primals, cts_in, provider)
        .map_err(jaxpr_err_to_core)?;
    let mut cts_out = Vec::with_capacity(wrapped_primals.len());
    for (x, was_acc) in wrapped_primals.into_iter().zip(is_accum) {
        if was_acc {
            let acc = (&*x as &dyn Any)
                .downcast_ref::<ad::GradAccum>()
                .expect("was_acc guarantees GradAccum");
            cts_out.push(acc.freeze(provider)?);
        } else {
            let ct_aval = upgrade_aval_for_ct(&ad::typeof_core(provider, &x)?).to_ct_aval()?;
            cts_out.push(Arc::new(Zero::new(ct_aval)) as CoreIrValue);
        }
    }
    Ok((cts_out, logs))
}

fn upgrade_jaxpr_vars_for_ct(jaxpr: &Jaxpr) {
    for v in jaxpr.constvars().read().expect("constvars lock").iter() {
        v.set_aval(upgrade_aval_for_ct(&v.aval()));
    }
    for v in jaxpr.invars().read().expect("invars lock").iter() {
        v.set_aval(upgrade_aval_for_ct(&v.aval()));
    }
    for eqn in jaxpr.eqns().read().expect("eqns lock").iter() {
        for v in eqn.outvars().read().expect("outvars lock").iter() {
            v.set_aval(upgrade_aval_for_ct(&v.aval()));
        }
        if eqn.primitive().name().as_deref().ok() == Some("remat") {
            if let Some(sub) = eqn
                .params()
                .read()
                .expect("params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
            {
                upgrade_jaxpr_vars_for_ct(&sub);
            }
        }
    }
}

struct EmptyEqnContextProvider;

impl JaxprEqnContextProvider for EmptyEqnContextProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct ApiJaxprEvalBridge;

impl JaxprEvalProvider for ApiJaxprEvalBridge {
    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let prim = eqn.primitive();
        if prim.name().as_deref().ok() == Some("add_any") {
            return Ok(EvalOutput::Single(
                crate::_src::numpy::lax_numpy::apply(
                    lax::add_p(),
                    args,
                    JaxprParams::default(),
                )?,
            ));
        }
        if prim.name().as_deref().ok() == Some("remat") {
            let sub = bind_params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat requires a jaxpr parameter"))?;
            let sub_consts = sub.consts().read().expect("sub jaxpr consts lock").clone();
            let _sub_guard = push_active_dynamic_trace(find_active_dynamic_trace(args));
            let outs = core::eval_jaxpr(&sub, &sub_consts, args, false, self)
                .map_err(jaxpr_err_to_core)?;
            return Ok(EvalOutput::Multiple(outs));
        }
        if let Some(staged) = try_stage_host_broadcast(&prim, args, &bind_params)? {
            return Ok(if prim.multiple_results() {
                EvalOutput::Multiple(staged)
            } else {
                EvalOutput::Single(
                    staged
                        .into_iter()
                        .next()
                        .ok_or_else(|| runtime_error("single-result primitive returned no output"))?,
                )
            });
        }
        let _clear_guard = push_active_dynamic_trace(None);
        if prim.multiple_results() {
            Ok(EvalOutput::Multiple(
                crate::_src::numpy::lax_numpy::apply_multi(&prim, args, bind_params)?,
            ))
        } else {
            Ok(EvalOutput::Single(
                crate::_src::numpy::lax_numpy::apply(&prim, args, bind_params)?,
            ))
        }
    }
}

thread_local! {
    static ACTIVE_BACKWARD_DYNAMIC_TRACE: RefCell<Option<TraceRef<DynamicJaxprTrace>>> =
        const { RefCell::new(None) };
}

struct BackwardTraceGuard(Option<TraceRef<DynamicJaxprTrace>>);
impl Drop for BackwardTraceGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        ACTIVE_BACKWARD_DYNAMIC_TRACE.with(|slot| *slot.borrow_mut() = prev);
    }
}

fn push_active_dynamic_trace(trace: Option<TraceRef<DynamicJaxprTrace>>) -> BackwardTraceGuard {
    let prev = ACTIVE_BACKWARD_DYNAMIC_TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let prev = slot.clone();
        *slot = trace;
        prev
    });
    BackwardTraceGuard(prev)
}

fn active_backward_dynamic_trace() -> Option<TraceRef<DynamicJaxprTrace>> {
    ACTIVE_BACKWARD_DYNAMIC_TRACE.with(|slot| slot.borrow().clone())
}

fn try_stage_host_broadcast(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Result<Option<Vec<CoreIrValue>>, CoreIrError> {
    if primitive.name().as_deref().ok() != Some("broadcast_in_dim") || args.len() != 1 {
        return Ok(None);
    }
    if args[0].downcast_ref::<NdArrayValue>().is_none() && args[0].downcast_ref::<Array>().is_none() {
        return Ok(None);
    }
    let Some(trace) = active_backward_dynamic_trace() else {
        return Ok(None);
    };
    let Some(prim) = primitive.as_primitive() else {
        return Ok(None);
    };
    let inputs = vec![partial_eval::DynamicJaxprValue::Known(Arc::clone(&args[0]))];
    let out = match partial_eval::dynamic_default_process_primitive(
        &trace,
        &prim,
        inputs,
        params.clone(),
        None,
        &HostPartialEvalValueProvider,
        &HostPartialEvalRuntime,
    )? {
        partial_eval::DynamicPrimitiveEvalOutput::Single(tracer) => {
            vec![Arc::new(tracer) as CoreIrValue]
        }
        partial_eval::DynamicPrimitiveEvalOutput::Multiple(tracers) => tracers
            .into_iter()
            .map(|t| Arc::new(t) as CoreIrValue)
            .collect(),
    };
    Ok(Some(out))
}

struct ApiAdProvider;

impl AdUtilProvider for ApiAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = shaped_array_of_value(val)?;
        Ok(AbstractValueRef::new(AdShapedAval(shaped)))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        HostPartialEvalValueProvider.valid_jaxtype(val)
    }

    fn bind_add_jaxvals(
        &self,
        x: CoreIrValue,
        y: CoreIrValue,
    ) -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::lax_numpy::apply(
            lax::add_p(),
            &[x, y],
            JaxprParams::default(),
        )
    }
}

impl PartialEvalValueProvider for ApiAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = shaped_array_of_value(val)?;
        Ok(AbstractValueRef::new(AdShapedAval(shaped)))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        HostPartialEvalValueProvider.valid_jaxtype(val)
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

impl JaxprConstructionRuntime for ApiAdProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

impl DceProvider for ApiAdProvider {}

impl PartialEvalRuntime for ApiAdProvider {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyEqnContextProvider)
    }

    fn current_source_info(&self) -> SourceInfo {
        new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }
}

impl AdProvider for ApiAdProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        if primitive.name().as_deref().ok() == Some("add_any") {
            return crate::_src::numpy::lax_numpy::apply(
                lax::add_p(),
                args,
                JaxprParams::default(),
            );
        }
        if primitive.name().as_deref().ok() == Some("remat") {
            let sub = params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat requires a jaxpr parameter"))?;
            let sub_consts = sub.consts().read().expect("sub jaxpr consts lock").clone();
            let _sub_guard = push_active_dynamic_trace(find_active_dynamic_trace(args));
            let mut bridge = ApiJaxprEvalBridge;
            let outs = core::eval_jaxpr(&sub, &sub_consts, args, false, &mut bridge)
                .map_err(jaxpr_err_to_core)?;
            return Ok(Arc::new(JaxprTuple::new(outs)) as CoreIrValue);
        }
        if let Some(mut staged) = try_stage_host_broadcast(primitive, args, params)? {
            return if primitive.multiple_results() {
                Ok(Arc::new(JaxprTuple::new(staged)) as CoreIrValue)
            } else {
                Ok(staged
                    .pop()
                    .ok_or_else(|| runtime_error("single-result primitive returned no output"))?)
            };
        }
        let _clear_guard = push_active_dynamic_trace(None);
        if primitive.multiple_results() {
            Ok(Arc::new(JaxprTuple::new(
                crate::_src::numpy::lax_numpy::apply_multi(primitive, args, params.clone())?,
            )) as CoreIrValue)
        } else {
            crate::_src::numpy::lax_numpy::apply(primitive, args, params.clone())
        }
    }

    fn is_float0(&self, aval: &AbstractValueRef) -> bool {
        aval.comparison()
            .is_some_and(|cmp| cmp.dtype == DType::Float0)
    }
}

struct ApiBatchProvider;

impl BatchProvider for ApiBatchProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        HostPartialEvalValueProvider.typeof_val(val)
    }

    fn aval_shape(&self, aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
        shaped_usize_dims(&aval_to_shaped(aval)?)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        HostPartialEvalValueProvider.valid_jaxtype(val)
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }

    fn mapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = aval_to_shaped(aval)?;
        let mut dims = shaped_usize_dims(&shaped)?;
        if bdim >= dims.len() || dims[bdim] != size {
            return Err(value_error(format!(
                "mapped_aval expected axis {bdim} with size {size}, got shape {dims:?}"
            )));
        }
        dims.remove(bdim);
        Ok(AbstractValueRef::new(ShapedArray::new(
            dims.into_iter().map(BigInt::from).collect(),
            shaped.dtype(),
            shaped.weak_type(),
        )))
    }

    fn unmapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
        _explicit_mesh_axis: Option<&[String]>,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = aval_to_shaped(aval)?;
        let mut dims = shaped_usize_dims(&shaped)?;
        if bdim > dims.len() {
            return Err(value_error(format!(
                "unmapped_aval axis {bdim} out of bounds for shape {dims:?}"
            )));
        }
        dims.insert(bdim, size);
        Ok(AbstractValueRef::new(ShapedArray::new(
            dims.into_iter().map(BigInt::from).collect(),
            shaped.dtype(),
            shaped.weak_type(),
        )))
    }

    fn moveaxis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        src: usize,
        dst: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        if src == dst {
            return Ok(x);
        }
        let shape = self.shape(&x)?;
        let rank = shape.len();
        let mut perm: Vec<usize> = (0..rank).filter(|&a| a != src).collect();
        perm.insert(dst, src);
        let params = make_params(vec![("permutation", usizes_param(&perm))]);
        batching::bind_batch_primitive_with_parent(parent, lax::transpose_p(), &[x], &params, self)
    }

    fn broadcast(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        size: usize,
        axis: usize,
        _mesh_axis: Option<&[String]>,
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = self.shape(&x)?;
        let mut out_shape = shape.clone();
        out_shape.insert(axis, size);
        let bdims: Vec<usize> = (0..out_shape.len()).filter(|&d| d != axis).collect();
        let params = make_params(vec![
            ("shape", usizes_param(&out_shape)),
            ("broadcast_dimensions", usizes_param(&bdims)),
        ]);
        batching::bind_batch_primitive_with_parent(
            parent,
            lax::broadcast_in_dim_p(),
            &[x],
            &params,
            self,
        )
    }

    fn sum_axis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        axis: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        let params = make_params(vec![("axes", usizes_param(&[axis]))]);
        batching::bind_batch_primitive_with_parent(parent, lax::reduce_sum_p(), &[x], &params, self)
    }

    fn expand_dims(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        dims: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        if dims.is_empty() {
            return Ok(x);
        }
        let shape = self.shape(&x)?;
        let out_rank = shape.len() + dims.len();
        let mut out_shape = Vec::with_capacity(out_rank);
        let mut bdims = Vec::with_capacity(shape.len());
        let mut src_idx = 0usize;
        for ax in 0..out_rank {
            if dims.contains(&ax) {
                out_shape.push(1);
            } else {
                out_shape.push(shape[src_idx]);
                bdims.push(ax);
                src_idx += 1;
            }
        }
        let params = make_params(vec![
            ("shape", usizes_param(&out_shape)),
            ("broadcast_dimensions", usizes_param(&bdims)),
        ]);
        batching::bind_batch_primitive_with_parent(
            parent,
            lax::broadcast_in_dim_p(),
            &[x],
            &params,
            self,
        )
    }

    fn eval_primitive(
        &self,
        prim: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        ApiAdProvider.eval_primitive(prim, args, params)
    }

    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyEqnContextProvider)
    }

    fn current_source_info(&self) -> SourceInfo {
        new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }

    fn enable_checks(&self) -> bool {
        false
    }
}

fn ensure_api_rules() {
    API_RULES_INIT.call_once(|| {
        ad::ensure_ad_builtin_rules();
        batching::ensure_batching_builtin_rules();
        ad_checkpoint::install_name_rules();
        ad_checkpoint::install_remat_rules();
        ad_checkpoint::install_remat_vmap_rule();

        let zeros_liker: ad_util::AvalLiker = Arc::new(|aval: &AbstractValueRef| {
            let shaped = aval_to_shaped(aval)?;
            let dims = shaped_usize_dims(&shaped)?;
            let dtype = if shaped.dtype() == DType::Float0 {
                DType::Float32
            } else {
                shaped.dtype()
            };
            crate::_src::numpy::array_creation::zeros(&dims, dtype)
        });
        ad_util::register_aval_zeros_liker(TypeId::of::<ShapedArray>(), Arc::clone(&zeros_liker));
        ad_util::register_aval_zeros_liker(TypeId::of::<AdShapedAval>(), Arc::clone(&zeros_liker));
        ad_util::register_aval_empty_liker(TypeId::of::<ShapedArray>(), Arc::clone(&zeros_liker));
        ad_util::register_aval_empty_liker(TypeId::of::<AdShapedAval>(), zeros_liker);

        let adder: ad_util::RawJaxvalAdder = Arc::new(|x: &CoreIrValue, y: &CoreIrValue| {
            crate::_src::numpy::lax_numpy::apply(
                lax::add_p(),
                &[Arc::clone(x), Arc::clone(y)],
                JaxprParams::default(),
            )
        });
        ad_util::register_raw_jaxval_adder(TypeId::of::<NdArrayValue>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<Array>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<DynamicJaxprTracer>(), adder);

        register_standard_ad_rules();
        register_standard_batching_rules();
    });
}

mod ad_rules;
mod batch_rules;
use ad_rules::register_standard_ad_rules;
use batch_rules::register_standard_batching_rules;
fn validate_jit_options(options: &JitOptions, num_args: usize) -> Result<(), CoreIrError> {
    for &pos in &options.static_argnums {
        if pos >= num_args {
            return Err(value_error(format!(
                "static_argnums position {pos} out of range for {num_args} arguments"
            )));
        }
    }
    for &pos in &options.donate_argnums {
        if pos >= num_args {
            return Err(value_error(format!(
                "donate_argnums position {pos} out of range for {num_args} arguments"
            )));
        }
    }
    for &pos in &options.static_argnums {
        if options.donate_argnums.contains(&pos) {
            return Err(value_error(format!(
                "Argument position {pos} cannot be both static and donated"
            )));
        }
    }
    Ok(())
}

fn inline_remat_jaxpr(
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    in_avals: &[ShapedArray],
) -> Result<(Jaxpr, Vec<CoreIrValue>), CoreIrError> {
    trace_to_jaxpr(
        |args| {
            let mut bridge = ApiJaxprEvalBridge;
            core::eval_jaxpr(jaxpr, consts, args, false, &mut bridge).map_err(jaxpr_err_to_core)
        },
        in_avals,
    )
}

fn find_active_dynamic_trace(args: &[CoreIrValue]) -> Option<TraceRef<DynamicJaxprTrace>> {
    for arg in args {
        if let Some(tracer) = arg.downcast_ref::<DynamicJaxprTracer>() {
            return Some(tracer.trace().clone());
        }
    }
    None
}

pub(crate) fn is_traced_value(val: &CoreIrValue) -> bool {
    let any = &**val as &dyn Any;
    any.downcast_ref::<DynamicJaxprTracer>().is_some()
        || any.downcast_ref::<ad::JVPTracer>().is_some()
        || any.downcast_ref::<ad::LinearizeTracer>().is_some()
        || any.downcast_ref::<batching::BatchTracer>().is_some()
}

fn shaped_array_of_value(val: &CoreIrValue) -> Result<ShapedArray, CoreIrError> {
    if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
        return aval_to_shaped(&tracer.aval());
    }
    if let Some(host) = val.downcast_ref::<NdArrayValue>() {
        return Ok(ShapedArray::new(
            host.shape().iter().map(|&d| BigInt::from(d)).collect(),
            host.dtype(),
            false,
        ));
    }
    if let Some(arr) = val.downcast_ref::<Array>() {
        return Ok(arr.shaped_array());
    }
    Err(type_error(
        "expected an Array, NdArrayValue, or traced CoreIrValue",
    ))
}

fn aval_to_shaped(aval: &AbstractValueRef) -> Result<ShapedArray, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| type_error("expected a shaped abstract value"))?;
    Ok(ShapedArray::new(cmp.shape, cmp.dtype, cmp.weak_type))
}

fn shaped_usize_dims(shaped: &ShapedArray) -> Result<Vec<usize>, CoreIrError> {
    shaped
        .shape()
        .iter()
        .map(|d| {
            usize::try_from(d.clone())
                .map_err(|_| value_error("abstract dimension must be non-negative"))
        })
        .collect()
}

fn undefined_or_val_aval(
    val: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(up) = (&**val as &dyn Any).downcast_ref::<UndefinedPrimal>() {
        Ok(up.aval.clone())
    } else {
        ad::accum_typeof(val, provider)
    }
}

fn value_to_ndarray_host(val: &CoreIrValue) -> Result<NdArrayValue, CoreIrError> {
    if let Some(host) = val.downcast_ref::<NdArrayValue>() {
        return Ok(host.clone());
    }
    if let Some(arr) = val.downcast_ref::<Array>() {
        return arr.to_host();
    }
    Err(type_error(
        "expected concrete NdArrayValue or Array value for PJRT staging",
    ))
}

fn core_value_to_array(val: &CoreIrValue) -> Result<Array, CoreIrError> {
    if let Some(host) = val.downcast_ref::<NdArrayValue>() {
        return Ok(Array::from_host(host.clone()));
    }
    if let Some(arr) = val.downcast_ref::<Array>() {
        return Ok(arr.clone());
    }
    Err(type_error(
        "jit expects Array or NdArrayValue concrete operands",
    ))
}

fn maybe_conj(val: CoreIrValue, provider: &dyn AdProvider) -> Result<CoreIrValue, CoreIrError> {
    let aval = ad::typeof_core(provider, &val)?;
    if aval
        .comparison()
        .is_some_and(|cmp| cmp.dtype.kind() == DTypeKind::ComplexFloating)
    {
        provider.eval_primitive(lax::conj_p(), &[val], &JaxprParams::default())
    } else {
        Ok(val)
    }
}

fn read_usize_param_or_zero(params: &JaxprParams, key: &str) -> Result<usize, CoreIrError> {
    let guard = params.read().expect("params lock poisoned");
    let Some(val) = guard.get(key) else {
        return Ok(0);
    };
    if let Some(n) = val.downcast_ref::<usize>() {
        return Ok(*n);
    }
    if let Some(n) = val.downcast_ref::<i64>() {
        return usize::try_from(*n).map_err(|_| value_error(format!("{key} must be non-negative")));
    }
    if let Some(n) = val.downcast_ref::<BigInt>() {
        return usize::try_from(n.clone())
            .map_err(|_| value_error(format!("{key} must be non-negative")));
    }
    Err(type_error(format!("parameter {key} must be an integer")))
}

fn ones_scalar_of_dtype(dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dtype {
        DType::Float32 => NdArrayStorage::F32(vec![1.0]),
        DType::Float64 => NdArrayStorage::F64(vec![1.0]),
        DType::Complex64 => NdArrayStorage::C64(vec![Complex32::new(1.0, 0.0)]),
        DType::Complex128 => NdArrayStorage::C128(vec![Complex64::new(1.0, 0.0)]),
        other => {
            return Err(type_error(format!(
                "unsupported scalar cotangent dtype: {other}"
            )));
        }
    };
    let arr = NdArrayValue::from_storage(Vec::new(), storage)
        .map_err(|e| value_error(e.to_string()))?;
    Ok(Arc::new(arr) as CoreIrValue)
}

fn scalar_like_value(
    parent: Option<&CoreIrValue>,
    reference: &CoreIrValue,
    value: f64,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = ad::typeof_core(provider, reference)?;
    let shaped = aval_to_shaped(&aval)?;
    let shape = shaped_usize_dims(&shaped)?;
    let storage = match shaped.dtype() {
        DType::Float32 => NdArrayStorage::F32(vec![value as f32]),
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        DType::Complex64 => NdArrayStorage::C64(vec![Complex32::new(value as f32, 0.0)]),
        DType::Complex128 => NdArrayStorage::C128(vec![Complex64::new(value, 0.0)]),
        other => {
            return Err(type_error(format!(
                "cannot construct floating scalar constant for dtype {other}"
            )));
        }
    };
    let scalar = Arc::new(
        NdArrayValue::from_storage(Vec::new(), storage).map_err(|e| value_error(e.to_string()))?,
    ) as CoreIrValue;
    if shape.is_empty() {
        return Ok(scalar);
    }
    let params = make_params(vec![
        ("shape", usizes_param(&shape)),
        ("broadcast_dimensions", usizes_param(&[])),
    ]);
    ad::bind_primitive_with_parent(
        parent,
        lax::broadcast_in_dim_p(),
        &[scalar],
        &params,
        provider,
    )
}

fn usizes_param(values: &[usize]) -> CoreIrValue {
    Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|&v| Arc::new(BigInt::from(v)) as RustTreeValue)
            .collect(),
    )) as CoreIrValue
}

fn dot_dims_param(dims: &DotDimensionNumbers) -> CoreIrValue {
    let pair = |a: &[usize], b: &[usize]| {
        Arc::new(RustTreeTuple(vec![usizes_param(a), usizes_param(b)])) as CoreIrValue
    };
    Arc::new(RustTreeTuple(vec![
        pair(&dims.0.0, &dims.0.1),
        pair(&dims.1.0, &dims.1.1),
    ])) as CoreIrValue
}

fn make_params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let map: IndexMap<String, CoreIrValue> = entries
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    Arc::new(RwLock::new(map))
}

fn read_usize_tuple_param(params: &JaxprParams, key: &str) -> Result<Vec<usize>, CoreIrError> {
    let ints = lax::param_ints(params, key)
        .map_err(CoreIrError::Source)?
        .ok_or_else(|| value_error(format!("missing integer tuple parameter '{key}'")))?;
    ints.into_iter()
        .map(|v| {
            usize::try_from(v)
                .map_err(|_| value_error(format!("negative integer in parameter '{key}'")))
        })
        .collect()
}

fn jaxpr_err_to_core(err: JaxprError) -> CoreIrError {
    match err {
        JaxprError::Core(core_err) => core_err,
        JaxprError::Source(src_err) => CoreIrError::Source(src_err),
        other => CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            other.to_string(),
        )),
    }
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}


fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}
