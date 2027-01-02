//! Public JAX runtime and compilation API surface (upstream `jax/_src/api.py`).
//!
//! Connects [`Array`], [`xla_bridge`], [`compiler`], [`dispatch`], and the
//! AD/batching/remat/partial-eval interpreters without fabricating a fake
//! backend or silent JIT passthrough: [`jit`] and [`jit_compile_jaxpr`] lower
//! through StableHLO and compile via PJRT.

use crate::_src::core::{type_error, runtime_error};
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
use ndarray::{ArrayD, ArrayViewD};
use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use crate::_src::ad_checkpoint::{self, RematPolicy};
use crate::_src::ad_util::{self, AdUtilProvider, Zero};
use crate::_src::array::{Array, PjrtElement};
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
    device_to_device, device_to_host, execute_compiled_raw, host_to_device,
    jaxpr_has_primitive_name, with_explicit_device_get, with_explicit_device_put,
};
use crate::_src::dtypes::{DType, DTypeKind};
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

pub(crate) fn default_device_or_cpu() -> Result<(PjrtClient, PjrtDevice), CoreIrError> {
    if let Some(device) = crate::api::current_default_device() {
        let client = device.client();
        return Ok((client, device));
    }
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
    let device = devices.into_iter().next().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            "default PJRT CPU backend exposes no addressable devices",
        ))
    })?;
    let client = device.client();
    Ok((client, device))
}

pub(crate) mod device_put_sealed {
    pub trait Sealed {}
}

/// Input accepted by [`device_put`] and [`device_put_default`]: either a host
/// [`ArrayViewD`] for a [`PjrtElement`] or an existing device-backed [`Array`].
pub trait DevicePutInput: device_put_sealed::Sealed {
    #[doc(hidden)]
    fn put_default(self) -> Result<Array, CoreIrError>
    where
        Self: Sized,
    {
        let (client, device) = default_device_or_cpu()?;
        let mut result = self.put_on_device(&client, &device)?;
        result.committed = false;
        Ok(result)
    }

    #[doc(hidden)]
    fn put_on_device(
        self,
        client: &PjrtClient,
        device: &PjrtDevice,
    ) -> Result<Array, CoreIrError>;
}

impl<T: PjrtElement> device_put_sealed::Sealed for ArrayViewD<'_, T> {}
impl<T: PjrtElement> DevicePutInput for ArrayViewD<'_, T> {
    fn put_on_device(
        self,
        client: &PjrtClient,
        device: &PjrtDevice,
    ) -> Result<Array, CoreIrError> {
        host_to_device(client, device, self)
    }
}

impl device_put_sealed::Sealed for &Array {}
impl DevicePutInput for &Array {
    fn put_default(self) -> Result<Array, CoreIrError> {
        Ok(self.clone())
    }

    fn put_on_device(
        self,
        client: &PjrtClient,
        device: &PjrtDevice,
    ) -> Result<Array, CoreIrError> {
        device_to_device(client, device, self)
    }
}

/// Place host data on the default device, preserving existing device arrays.
pub fn device_put_default(input: impl DevicePutInput) -> Result<Array, CoreIrError> {
    with_explicit_device_put(|| input.put_default())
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
/// Transfer a host [`ArrayViewD`] or device [`Array`] onto `device`, returning
/// a device-backed [`Array`], inside an explicit `device_put` transfer-guard
/// scope.
pub fn device_put(
    client: &PjrtClient,
    device: &PjrtDevice,
    input: impl DevicePutInput,
) -> Result<Array, CoreIrError> {
    let mut result = with_explicit_device_put(|| input.put_on_device(client, device))?;
    result.committed = true;
    Ok(result)
}

/// Copy a device-backed [`Array`] back to host storage as an [`ArrayD`] of `T`
/// inside an explicit `device_get` transfer-guard scope.
pub fn device_get<T: PjrtElement>(array: &Array) -> Result<ArrayD<T>, CoreIrError> {
    with_explicit_device_get(|| device_to_host::<T>(array))
}

/// Block until a device-backed [`Array`]'s ready event completes.
pub fn block_until_ready(array: &Array) -> Result<(), CoreIrError> {
    let event = array.buffer().ready_event().map_err(|e| {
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
    })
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


mod ad_rules;
mod batch_rules;
mod providers;
use self::providers::*;
pub(crate) use self::providers::trace_primitive;
