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
    HostPartialEvalRuntime, HostPartialEvalValueProvider, eval_primitive_host,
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

fn is_jit_disabled() -> bool {
    DISABLE_JIT_DEPTH.with(|depth| depth.get() > 0)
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

/// A Jaxpr compiled to a real PJRT loaded executable.
pub struct JitCompiled {
    executable: PjrtLoadedExecutable,
    output_specs: Vec<(Vec<usize>, DType)>,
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

    /// Fast path for single-output compiled execution without allocating an
    /// output `Vec<Array>`.
    pub fn call_single(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Array, CoreIrError> {
        if self.output_specs.len() != 1 {
            return Err(value_error(format!(
                "jit single-output call expected 1 output, got {}",
                self.output_specs.len()
            )));
        }
        let buffer =
            crate::_src::dispatch::execute_compiled_single_raw(&self.executable, args, device)?;
        let (shape, dtype) = &self.output_specs[0];
        Ok(Array::from_buffer_with_spec(buffer, shape.clone(), *dtype))
    }

    /// Synchronous single-output fast path awaiting `device_complete_events`
    /// directly instead of calling `PJRT_Buffer_ReadyEvent` via
    /// `block_until_ready()`.
    pub fn call_single_sync(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Array, CoreIrError> {
        if self.output_specs.len() != 1 {
            return Err(value_error(format!(
                "jit single-output call expected 1 output, got {}",
                self.output_specs.len()
            )));
        }
        let buffer = crate::_src::dispatch::execute_compiled_single_sync_raw(
            &self.executable,
            args,
            device,
        )?;
        let (shape, dtype) = &self.output_specs[0];
        Ok(Array::from_buffer_with_spec(buffer, shape.clone(), *dtype))
    }

    /// Execute the compiled program on device-backed [`Array`] arguments.
    pub fn call(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Vec<Array>, CoreIrError> {
        let buffers = execute_compiled_raw(&self.executable, args, device)?;
        if buffers.len() == self.output_specs.len() {
            Ok(buffers
                .into_iter()
                .zip(&self.output_specs)
                .map(|(buffer, (shape, dtype))| {
                    Array::from_buffer_with_spec(buffer, shape.clone(), *dtype)
                })
                .collect())
        } else {
            buffers.into_iter().map(Array::from_buffer).collect()
        }
    }
}

fn jaxpr_output_specs(jaxpr: &Jaxpr) -> Result<Vec<(Vec<usize>, DType)>, CoreIrError> {
    jaxpr
        .outvars()
        .read()
        .expect("jaxpr outvars lock poisoned")
        .iter()
        .map(|var| {
            let aval = var.aval();
            let cmp = aval
                .comparison()
                .ok_or_else(|| runtime_error("jit output must be a shaped abstract value"))?;
            let shape = crate::_src::lax::eval::aval_shape(&aval)?;
            Ok((shape, cmp.dtype))
        })
        .collect()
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
    .map_err(jaxpr_err_to_core)?;
    let jaxpr = if consts.is_empty() {
        jaxpr
    } else {
        Jaxpr::from_legacy(&jaxpr, consts.clone()).map_err(jaxpr_err_to_core)?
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

/// Compute the output [`ShapedArray`] shapes and dtypes of `fun` without
/// performing numerical execution (upstream `jax.eval_shape`).
pub fn eval_shape<F>(fun: F, in_avals: &[ShapedArray]) -> Result<Vec<ShapedArray>, CoreIrError>
where
    F: FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    let jaxpr = make_jaxpr(fun, in_avals)?;
    jaxpr
        .out_avals()
        .iter()
        .map(aval_to_shaped)
        .collect()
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
    let output_specs = jaxpr_output_specs(jaxpr).unwrap_or_default();
    Ok(JitCompiled {
        executable,
        output_specs,
    })
}

/// Lower `jaxpr` and compile it with front-end topology options on `client`.
pub fn jit_compile_jaxpr_with_options(
    client: &PjrtClient,
    module_name: &str,
    jaxpr: &Jaxpr,
    options: CompileOptions,
) -> Result<JitCompiled, CompilerError> {
    let executable = compile_jaxpr_with_options(client, module_name, jaxpr, options)?;
    let output_specs = jaxpr_output_specs(jaxpr).unwrap_or_default();
    Ok(JitCompiled {
        executable,
        output_specs,
    })
}

// ---------------------------------------------------------------------------
// Options structs
// ---------------------------------------------------------------------------

/// Configuration options for [`jit_with_options`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct JitOptions {
    pub module_name: Option<String>,
    pub compile_options: Option<CompileOptions>,
    pub donate_argnums: Vec<usize>,
    pub static_argnums: Vec<usize>,
}

impl JitOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_module_name(mut self, name: impl Into<String>) -> Self {
        self.module_name = Some(name.into());
        self
    }

    pub fn with_compile_options(mut self, options: CompileOptions) -> Self {
        self.compile_options = Some(options);
        self
    }

    pub fn with_donate_argnums(mut self, argnums: impl Into<Vec<usize>>) -> Self {
        self.donate_argnums = argnums.into();
        self
    }

    pub fn with_static_argnums(mut self, argnums: impl Into<Vec<usize>>) -> Self {
        self.static_argnums = argnums.into();
        self
    }
}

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

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct JitCacheKey {
    signature: Vec<(Vec<usize>, DType)>,
    client_ptr: usize,
    device_ptr: usize,
}

struct CachedJitEntry {
    compiled: JitCompiled,
    const_buffers: Vec<Array>,
}

struct JitCacheState {
    generation: u64,
    last_key: Option<JitCacheKey>,
    entries: HashMap<JitCacheKey, Rc<CachedJitEntry>>,
}

impl JitCacheState {
    fn new() -> Self {
        Self {
            generation: CACHE_GENERATION.load(Ordering::Acquire),
            last_key: None,
            entries: HashMap::new(),
        }
    }

    fn sync_generation(&mut self) {
        let current = CACHE_GENERATION.load(Ordering::Acquire);
        if self.generation != current {
            self.last_key = None;
            self.entries.clear();
            self.generation = current;
        }
    }
}

fn jit_key_matches(
    key: &JitCacheKey,
    client_ptr: usize,
    device_ptr: usize,
    args: &[&Array],
) -> bool {
    key.client_ptr == client_ptr
        && key.device_ptr == device_ptr
        && key.signature.len() == args.len()
        && key
            .signature
            .iter()
            .zip(args)
            .all(|((shape, dtype), arg)| *dtype == arg.dtype() && shape.as_slice() == arg.shape())
}

/// Callable returned by [`jit`] and [`jit_with_options`].
///
/// Traces `F` via [`trace_to_jaxpr`], lowers to StableHLO, compiles on PJRT,
/// caches compiled executables keyed by input `(shape, dtype)`, and composes
/// through active traces when nested with [`grad`], [`vmap`], or [`remat`].
pub struct JitFn<F> {
    fun: F,
    options: JitOptions,
    cache: Rc<RefCell<JitCacheState>>,
}

impl<F: Clone> Clone for JitFn<F> {
    fn clone(&self) -> Self {
        Self {
            fun: self.fun.clone(),
            options: self.options.clone(),
            cache: Rc::clone(&self.cache),
        }
    }
}

/// Wrap `fun` for JIT tracing, StableHLO lowering, and cached PJRT execution
/// (upstream `jax.jit`).
pub fn jit<F: JaxCallable>(fun: F) -> JitFn<F> {
    jit_with_options(fun, JitOptions::default())
}

/// Wrap `fun` for JIT compilation with explicit [`JitOptions`].
pub fn jit_with_options<F: JaxCallable>(fun: F, options: JitOptions) -> JitFn<F> {
    JitFn {
        fun,
        options,
        cache: Rc::new(RefCell::new(JitCacheState::new())),
    }
}

impl<F: JaxCallable> JitFn<F> {
    /// Return the configured [`JitOptions`].
    pub fn options(&self) -> &JitOptions {
        &self.options
    }

    /// Return the number of currently cached compiled executables (accounting
    /// for [`clear_caches`]).
    pub fn cache_size(&self) -> usize {
        let mut state = self.cache.borrow_mut();
        state.sync_generation();
        state.entries.len()
    }

    /// Trace `self` for `in_avals` into a `(Jaxpr, consts)` pair, lowering any
    /// nested `remat` / `add_any` equations so the returned Jaxpr is ready for
    /// StableHLO lowering.
    pub fn trace(&self, in_avals: &[ShapedArray]) -> Result<(Jaxpr, Vec<CoreIrValue>), CoreIrError> {
        validate_jit_options(&self.options, in_avals.len())?;
        let (jaxpr, consts) = trace_to_jaxpr(|args| self.fun.call_values(args), in_avals)?;
        if jaxpr_has_primitive_name(&jaxpr, "remat")
            || jaxpr_has_primitive_name(&jaxpr, "add_any")
        {
            inline_remat_jaxpr(&jaxpr, &consts, in_avals)
        } else {
            Ok((jaxpr, consts))
        }
    }

    /// Trace `self` for `in_avals` and lower it to textual StableHLO MLIR.
    pub fn lower(&self, in_avals: &[ShapedArray]) -> Result<String, CoreIrError> {
        let (jaxpr, consts) = self.trace(in_avals)?;
        let module_name = self.options.module_name.as_deref().unwrap_or("jit_fn");
        lower_jaxpr_to_stablehlo_with_consts(module_name, &jaxpr, &consts).map(|(mlir, _)| mlir)
    }

    /// Trace, lower, and compile `self` on an explicit [`PjrtClient`].
    pub fn compile(
        &self,
        client: &PjrtClient,
        in_avals: &[ShapedArray],
    ) -> Result<JitCompiled, CompilerError> {
        let (jaxpr, _consts) = self.trace(in_avals)?;
        let module_name = self.options.module_name.as_deref().unwrap_or("jit_fn");
        match self.options.compile_options {
            Some(opts) => jit_compile_jaxpr_with_options(client, module_name, &jaxpr, opts),
            None => jit_compile_jaxpr(client, module_name, &jaxpr, &[]),
        }
    }

    fn resolve_entry_and_exec_args(
        &self,
        client: &PjrtClient,
        device: Option<&PjrtDevice>,
        args: &[&Array],
    ) -> Result<(PjrtDevice, Rc<CachedJitEntry>), CoreIrError> {
        let resolved_device = match device {
            Some(d) => Some(d.clone()),
            None => {
                let mut found = None;
                for arg in args {
                    if let Some(d) = arg.device()? {
                        found = Some(d);
                        break;
                    }
                }
                match found {
                    Some(d) => Some(d),
                    None => xla_bridge::local_devices(client)
                        .map_err(|e| runtime_error(format!("PJRT local_devices error: {e}")))?
                        .into_iter()
                        .next(),
                }
            }
        };
        let target_device = resolved_device.ok_or_else(|| {
            runtime_error("PJRT client exposes no addressable device for jit execution")
        })?;
        let client_ptr = client.as_ptr() as usize;
        let device_ptr = target_device.as_ptr() as usize;

        let entry = {
            let mut state = self.cache.borrow_mut();
            state.sync_generation();
            if state
                .last_key
                .as_ref()
                .is_some_and(|k| jit_key_matches(k, client_ptr, device_ptr, args))
            {
                let last_key = state.last_key.as_ref().expect("checked last_key");
                Some(Rc::clone(
                    state.entries.get(last_key).expect("cached last entry"),
                ))
            } else {
                let signature: Vec<(Vec<usize>, DType)> = args
                    .iter()
                    .map(|arr| (arr.shape().to_vec(), arr.dtype()))
                    .collect();
                let key = JitCacheKey {
                    signature,
                    client_ptr,
                    device_ptr,
                };
                if let Some(existing) = state.entries.get(&key) {
                    let entry = Rc::clone(existing);
                    state.last_key = Some(key);
                    Some(entry)
                } else {
                    None
                }
            }
        };

        let entry = match entry {
            Some(entry) => entry,
            None => {
                let signature: Vec<(Vec<usize>, DType)> = args
                    .iter()
                    .map(|arr| (arr.shape().to_vec(), arr.dtype()))
                    .collect();
                let key = JitCacheKey {
                    signature,
                    client_ptr,
                    device_ptr,
                };
                let trace_generation = CACHE_GENERATION.load(Ordering::Acquire);
                let in_avals: Vec<ShapedArray> = args.iter().map(|a| a.shaped_array()).collect();
                let (jaxpr, consts) = self.trace(&in_avals)?;
                let module_name = self.options.module_name.as_deref().unwrap_or("jit_fn");
                let platform =
                    lowering_platform_for_name(&client.platform().unwrap_or_default());
                let (mlir_text, remaining_const_indices) =
                    lower_jaxpr_to_stablehlo_with_consts_for_platform(
                        module_name,
                        &jaxpr,
                        &consts,
                        platform,
                    )?;
                let executable = match self.options.compile_options {
                    Some(opts) => compile_stablehlo_with_options(client, &mlir_text, opts),
                    None => compile_stablehlo(client, &mlir_text, &[]),
                }
                .map_err(|e| runtime_error(format!("PJRT compile error: {e}")))?;
                let output_specs = jaxpr_output_specs(&jaxpr)?;
                let compiled = JitCompiled {
                    executable,
                    output_specs,
                };

                let mut const_buffers = Vec::with_capacity(remaining_const_indices.len());
                for i in remaining_const_indices {
                    let c = consts.get(i).ok_or_else(|| {
                        runtime_error(format!("missing const value for index {i}"))
                    })?;
                    let host = value_to_ndarray_host(c)?;
                    const_buffers.push(device_put(client, &target_device, &host)?);
                }
                let entry = Rc::new(CachedJitEntry {
                    compiled,
                    const_buffers,
                });
                let mut state = self.cache.borrow_mut();
                state.sync_generation();
                if state.generation == trace_generation {
                    state.entries.insert(key.clone(), Rc::clone(&entry));
                    state.last_key = Some(key);
                }
                entry
            }
        };
        Ok((target_device, entry))
    }

    fn call_on_single(
        &self,
        client: &PjrtClient,
        device: Option<&PjrtDevice>,
        args: &[&Array],
    ) -> Result<Array, CoreIrError> {
        let (target_device, entry) = self.resolve_entry_and_exec_args(client, device, args)?;
        if args.iter().all(|arg| arg.is_on_device()) {
            // Pass `None` for `execute_device`, matching upstream
            // `jaxlib/pjit.cc:862` (`/*devices=*/std::nullopt`) for compiled
            // non-portable executables. Forcing a non-null `execute_device`
            // triggers a ~38-55 us slow path per call on `libtpu.so`.
            if entry.const_buffers.is_empty() {
                return entry.compiled.call_single(args, None);
            }
            let total = entry.const_buffers.len() + args.len();
            if total <= 8 && entry.compiled.output_specs.len() == 1 {
                if let Some(first) = entry.const_buffers.first().or_else(|| args.first().copied()) {
                    let mut stack = [first; 8];
                    for (slot, arg) in stack
                        .iter_mut()
                        .zip(entry.const_buffers.iter().chain(args.iter().copied()))
                    {
                        *slot = arg;
                    }
                    return entry.compiled.call_single(&stack[..total], None);
                }
            }
        }
        let mut out = self.exec_entry(client, &target_device, &entry, args)?;
        if out.len() != 1 {
            return Err(value_error(format!(
                "jit single-output call expected 1 output, got {}",
                out.len()
            )));
        }
        Ok(out.pop().expect("checked length 1"))
    }

    fn exec_entry(
        &self,
        client: &PjrtClient,
        target_device: &PjrtDevice,
        entry: &CachedJitEntry,
        args: &[&Array],
    ) -> Result<Vec<Array>, CoreIrError> {
        let mut owned_device_args: Vec<Option<Array>> = Vec::new();
        let mut exec_args: Vec<&Array> =
            Vec::with_capacity(entry.const_buffers.len() + args.len());
        exec_args.extend(entry.const_buffers.iter());
        if args.iter().all(|arg| arg.is_on_device()) {
            exec_args.extend(args.iter().copied());
        } else {
            owned_device_args.reserve(args.len());
            for arg in args {
                if arg.is_on_device() {
                    owned_device_args.push(None);
                } else if let Some(host) = arg.as_host() {
                    owned_device_args.push(Some(device_put(client, target_device, host)?));
                } else {
                    let host = arg.to_host()?;
                    owned_device_args.push(Some(device_put(client, target_device, &host)?));
                }
            }
            for (orig, staged) in args.iter().zip(owned_device_args.iter()) {
                match staged {
                    Some(dev_arr) => exec_args.push(dev_arr),
                    None => exec_args.push(orig),
                }
            }
        }
        // Match upstream `jaxlib/pjit.cc:862` (`/*devices=*/std::nullopt`) for
        // compiled non-portable executables.
        entry.compiled.call(&exec_args, None)
    }

    /// Execute on an explicit [`PjrtClient`] and optional [`PjrtDevice`],
    /// caching compiled executables by input `(shape, dtype)`.
    pub fn call_on(
        &self,
        client: &PjrtClient,
        device: Option<&PjrtDevice>,
        args: &[&Array],
    ) -> Result<Vec<Array>, CoreIrError> {
        let (target_device, entry) = self.resolve_entry_and_exec_args(client, device, args)?;
        self.exec_entry(client, &target_device, &entry, args)
    }

    /// Execute on device-backed [`Array`] inputs (using their owning PJRT
    /// client) or host-backed [`Array`] inputs (using [`default_cpu_backend`]).
    pub fn call(&self, args: &[&Array]) -> Result<Vec<Array>, CoreIrError> {
        for arg in args {
            if let Some(dev) = arg.device()? {
                let client = dev.client();
                return self.call_on(&client, Some(&dev), args);
            }
        }
        let backend = default_cpu_backend().map_err(|err| {
            runtime_error(format!(
                "jit requires a PJRT client or {PJRT_CPU_PLUGIN_PATH_ENV}: {err}"
            ))
        })?;
        self.call_on(&backend.client, None, args)
    }

    /// Single-argument convenience wrapper around [`JitFn::call`] using the
    /// zero-output-vec fast path when all inputs reside on device.
    pub fn call1(&self, x: &Array) -> Result<Array, CoreIrError> {
        if let Some(dev) = x.device()? {
            let client = dev.client();
            return self.call_on_single(&client, Some(&dev), &[x]);
        }
        let backend = default_cpu_backend().map_err(|err| {
            runtime_error(format!(
                "jit requires a PJRT client or {PJRT_CPU_PLUGIN_PATH_ENV}: {err}"
            ))
        })?;
        self.call_on_single(&backend.client, None, &[x])
    }

    /// Two-argument convenience wrapper around [`JitFn::call`] using the
    /// zero-output-vec fast path when all inputs reside on device.
    pub fn call2(&self, x: &Array, y: &Array) -> Result<Array, CoreIrError> {
        for arg in [x, y] {
            if let Some(dev) = arg.device()? {
                let client = dev.client();
                return self.call_on_single(&client, Some(&dev), &[x, y]);
            }
        }
        let backend = default_cpu_backend().map_err(|err| {
            runtime_error(format!(
                "jit requires a PJRT client or {PJRT_CPU_PLUGIN_PATH_ENV}: {err}"
            ))
        })?;
        self.call_on_single(&backend.client, None, &[x, y])
    }
}

impl<F: JaxCallable> JaxCallable for JitFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        // When invoked inside an active trace (e.g. `vmap(jit(f))`,
        // `grad(jit(f))`, `make_jaxpr(jit(f))`, or nested `jit`), compose
        // transparently through the active tracing interpreter.
        if args.iter().any(is_traced_value) || is_jit_disabled() {
            return self.fun.call_values(args);
        }
        let arrays: Vec<Array> = args
            .iter()
            .map(core_value_to_array)
            .collect::<Result<_, _>>()?;
        // No PJRT plugin means there is no XLA to compile on: evaluate the body eagerly so
        // callers keep the exact per-primitive numbers instead of failing on a missing backend.
        if !arrays.iter().any(|array| matches!(array.device(), Ok(Some(_))))
            && default_cpu_backend().is_err()
        {
            return self.fun.call_values(args);
        }
        let refs: Vec<&Array> = arrays.iter().collect();
        let outputs = self.call(&refs)?;
        outputs
            .into_iter()
            .map(|arr| Ok(Arc::new(arr) as CoreIrValue))
            .collect()
    }
}


// ---------------------------------------------------------------------------
// Python parity: eager primitive dispatch is `jit(prim.bind)` with a cache,
// mirroring `jax/_src/dispatch.py::apply_primitive` + `xla_primitive_callable`.
// ---------------------------------------------------------------------------

pub type PrimitiveBody = fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>;

thread_local! {
    /// `jit(prim.bind)` per (primitive, params) — JAX's `xla_primitive_callable` cache.
    static PRIMITIVE_JITS: RefCell<HashMap<String, JitFn<PrimitiveBody>>> =
        RefCell::new(HashMap::new());
    /// Primitive + params staged for the trace performed by [`primitive_values`].
    static PENDING_PRIMITIVE: RefCell<Option<(PrimitiveRef, JaxprParams)>> =
        const { RefCell::new(None) };
}

fn param_fingerprint(params: &JaxprParams) -> Option<String> {
    fn render(value: &CoreIrValue) -> Option<String> {
        let any = &**value as &dyn std::any::Any;
        if let Some(tuple) = any.downcast_ref::<crate::_src::tree_util::RustTreeTuple>() {
            let mut items = Vec::with_capacity(tuple.0.len());
            for elem in &tuple.0 {
                items.push(render(elem)?);
            }
            return Some(format!("({})", items.join(",")));
        }
        macro_rules! try_ty {
            ($($ty:ty),+ $(,)?) => {
                $(if let Some(v) = any.downcast_ref::<$ty>() {
                    return Some(format!("{v:?}"));
                })+
            };
        }
        try_ty!(
            i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, bool, String,
            num_bigint::BigInt,
            crate::_src::dtypes::DType,
            Vec<i64>, Vec<i32>, Vec<usize>, Vec<isize>, Vec<bool>, Vec<f64>, Vec<String>,
            Vec<num_bigint::BigInt>,
        );
        None
    }

    let guard = params.read().ok()?;
    let mut parts = Vec::with_capacity(guard.len());
    for (key, value) in guard.iter() {
        parts.push(format!("{key}={}", render(value)?));
    }
    parts.sort();
    Some(parts.join(";"))
}

fn primitive_body(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let (primitive, params) = PENDING_PRIMITIVE.with(|slot| {
        slot.borrow()
            .clone()
            .ok_or_else(|| runtime_error("no primitive staged for tracing"))
    })?;
    crate::_src::lax::eval::eval_primitive_host(&primitive, args, params)
}

/// Compile and run one primitive through XLA exactly like Python's eager dispatch.
/// `None` means inputs are traced (bind into the active trace instead).
pub fn primitive_values(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Option<Result<Vec<CoreIrValue>, CoreIrError>> {
    if args.iter().any(is_traced_value) || is_jit_disabled() {
        return None;
    }
    let has_device_arg = args.iter().any(|arg| {
        (&**arg as &dyn Any)
            .downcast_ref::<crate::_src::array::Array>()
            .is_some_and(|arr| matches!(arr.device(), Ok(Some(_))))
    });
    if !has_device_arg
        && crate::api::current_default_device().is_none()
        && default_cpu_backend().is_err()
    {
        return None;
    }
    let name = primitive.name().ok()?;
    let fingerprint = param_fingerprint(params)?;
    let key = format!("{name}|{fingerprint}");
    let entry = PRIMITIVE_JITS.with(|cache| {
        let mut cache = cache.borrow_mut();
        match cache.get(&key) {
            Some(existing) => existing.clone(),
            None => {
                let created = jit(primitive_body as PrimitiveBody);
                cache.insert(key.clone(), created.clone());
                created
            }
        }
    });
    let prev = PENDING_PRIMITIVE.with(|slot| {
        slot.borrow_mut()
            .replace((primitive.clone(), params.clone()))
    });
    let result = entry.call_values(args);
    PENDING_PRIMITIVE.with(|slot| {
        *slot.borrow_mut() = prev;
    });
    Some(result)
}


// ---------------------------------------------------------------------------
// `grad`, `value_and_grad`, `jvp`, `vjp`
// ---------------------------------------------------------------------------

/// Callable returned by [`grad`] and [`grad_with_options`].
#[derive(Clone)]
pub struct GradFn<F> {
    fun: F,
    options: GradOptions,
}

/// Transform `fun` into a function computing its reverse-mode gradient with
/// respect to argument `0` (upstream `jax.grad`).
pub fn grad<F: JaxCallable>(fun: F) -> GradFn<F> {
    grad_with_options(fun, GradOptions::default())
}

/// Transform `fun` into a reverse-mode gradient function with explicit
/// [`GradOptions`].
pub fn grad_with_options<F: JaxCallable>(fun: F, options: GradOptions) -> GradFn<F> {
    GradFn { fun, options }
}

impl<F: JaxCallable> GradFn<F> {
    pub fn options(&self) -> &GradOptions {
        &self.options
    }

    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let (_val, aux, mut grads) = eval_value_and_grad_with_aux(&self.fun, &self.options, args)?;
        if self.options.has_aux {
            grads.extend(aux);
        }
        Ok(grads)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call1(self, x)
    }

    pub fn call2(&self, x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call2(self, x, y)
    }
}

impl<F: JaxCallable> JaxCallable for GradFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

/// Callable returned by [`value_and_grad`] and [`value_and_grad_with_options`].
#[derive(Clone)]
pub struct ValueAndGradFn<F> {
    fun: F,
    options: GradOptions,
}

/// Transform `fun` into a function computing `(value, grads)` (upstream
/// `jax.value_and_grad`).
pub fn value_and_grad<F: JaxCallable>(fun: F) -> ValueAndGradFn<F> {
    value_and_grad_with_options(fun, GradOptions::default())
}

/// Transform `fun` into a `(value, grads)` function with explicit
/// [`GradOptions`].
pub fn value_and_grad_with_options<F: JaxCallable>(
    fun: F,
    options: GradOptions,
) -> ValueAndGradFn<F> {
    ValueAndGradFn { fun, options }
}

impl<F: JaxCallable> ValueAndGradFn<F> {
    pub fn options(&self) -> &GradOptions {
        &self.options
    }

    pub fn call(
        &self,
        args: &[CoreIrValue],
    ) -> Result<(CoreIrValue, Vec<CoreIrValue>), CoreIrError> {
        let (val, _aux, grads) = eval_value_and_grad_with_aux(&self.fun, &self.options, args)?;
        Ok((val, grads))
    }

    pub fn call_with_aux(
        &self,
        args: &[CoreIrValue],
    ) -> Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
        eval_value_and_grad_with_aux(&self.fun, &self.options, args)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        let (val, mut grads) = self.call(std::slice::from_ref(x))?;
        if grads.len() != 1 {
            return Err(value_error(format!(
                "value_and_grad call1 expected 1 gradient, got {}",
                grads.len()
            )));
        }
        Ok((val, grads.pop().expect("checked length 1")))
    }
}

impl<F: JaxCallable> JaxCallable for ValueAndGradFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let (val, aux, grads) = self.call_with_aux(args)?;
        let mut out = Vec::with_capacity(1 + aux.len() + grads.len());
        out.push(val);
        out.extend(aux);
        out.extend(grads);
        Ok(out)
    }
}

/// Compute forward-mode Jacobian-vector product `(primals_out, tangents_out)`
/// for `fun` at `(primals, tangents)` (upstream `jax.jvp`).
pub fn jvp<F: JaxCallable>(
    fun: F,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
    ensure_api_rules();
    if primals.len() != tangents.len() {
        return Err(type_error(format!(
            "primal and tangent arguments to jax.jvp must have the same length; got {} primals and {} tangents",
            primals.len(),
            tangents.len()
        )));
    }
    let in_avals: Vec<ShapedArray> = primals
        .iter()
        .map(shaped_array_of_value)
        .collect::<Result<_, _>>()?;
    for (p_aval, t_val) in in_avals.iter().zip(tangents.iter()) {
        let t_aval = shaped_array_of_value(t_val)?;
        if p_aval.shape() != t_aval.shape() {
            return Err(value_error(format!(
                "jvp called with different primal and tangent shapes; got {:?} and {:?}",
                p_aval.shape(),
                t_aval.shape()
            )));
        }
        let expected_dtype = if crate::_src::dtypes::is_inexact(p_aval.dtype()) {
            p_aval.dtype()
        } else {
            DType::Float0
        };
        if t_aval.dtype() != expected_dtype {
            return Err(type_error(format!(
                "primal and tangent dtypes to jax.jvp do not match: primal {}, expected tangent {}, got {}",
                p_aval.dtype(),
                expected_dtype,
                t_aval.dtype()
            )));
        }
    }

    if let Some(res) = fun.custom_jvp_override(primals, tangents) {
        return res;
    }

    let (jaxpr, _consts) = trace_to_jaxpr(|args| fun.call_values(args), &in_avals)?;
    let out_count = jaxpr.out_avals().len();
    let nonzeros = vec![true; primals.len()];
    let instantiate = vec![true; out_count];
    let provider = ApiAdProvider;
    let (jvp_jaxpr, out_nonzeros) =
        ad::jvp_jaxpr(&jaxpr, &nonzeros, &instantiate, &provider).map_err(jaxpr_err_to_core)?;

    let jvp_consts = jvp_jaxpr
        .consts()
        .read()
        .expect("jaxpr consts lock")
        .clone();
    let mut call_args = Vec::with_capacity(primals.len() + tangents.len());
    call_args.extend(primals.iter().cloned());
    call_args.extend(tangents.iter().cloned());
    let mut eval_bridge = ApiJaxprEvalBridge;
    let all_out = core::eval_jaxpr(&jvp_jaxpr, &jvp_consts, &call_args, false, &mut eval_bridge)
        .map_err(jaxpr_err_to_core)?;

    let (out_primals_slice, nz_tangents_slice) = all_out.split_at(out_count);
    let out_primals = out_primals_slice.to_vec();
    let mut nz_iter = nz_tangents_slice.iter();
    let mut out_tangents = Vec::with_capacity(out_count);
    for (primal, &nz) in out_primals.iter().zip(out_nonzeros.iter()) {
        if nz {
            let t = nz_iter
                .next()
                .ok_or_else(|| runtime_error("jvp_jaxpr produced fewer tangents than expected"))?;
            out_tangents.push(Arc::clone(t));
        } else {
            let zero = ad::p2tz_core(primal, &provider)?;
            out_tangents.push(ad::instantiate_zeros(zero, &provider)?);
        }
    }
    Ok((out_primals, out_tangents))
}

/// Pullback callable returned by [`vjp`].
#[derive(Clone)]
pub struct VjpPullback {
    tangent_jaxpr: Jaxpr,
    residuals: Vec<CoreIrValue>,
    in_avals: Vec<ShapedArray>,
    out_nonzeros: Vec<bool>,
}

impl VjpPullback {
    /// Propagate output cotangents back to input cotangents.
    pub fn call(&self, cotangents: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        ensure_api_rules();
        if cotangents.len() != self.out_nonzeros.len() {
            return Err(value_error(format!(
                "vjp pullback expected {} cotangent(s), got {}",
                self.out_nonzeros.len(),
                cotangents.len()
            )));
        }
        let provider = ApiAdProvider;
        let mut primals_in = Vec::with_capacity(self.residuals.len() + self.in_avals.len());
        primals_in.extend(self.residuals.iter().cloned());
        for aval in &self.in_avals {
            let ct_aval = AbstractValueRef::new(AdShapedAval(aval.tangent_aval()));
            primals_in.push(Arc::new(UndefinedPrimal::new(ct_aval)) as CoreIrValue);
        }
        let cts_in: Vec<CoreIrValue> = cotangents
            .iter()
            .zip(self.out_nonzeros.iter())
            .filter_map(|(ct, &nz)| nz.then(|| Arc::clone(ct)))
            .collect();
        let tangent_consts = self
            .tangent_jaxpr
            .consts()
            .read()
            .expect("tangent jaxpr consts lock")
            .clone();
        let (cts_out, _logs) = run_backward_pass(
            &self.tangent_jaxpr,
            &tangent_consts,
            &primals_in,
            &cts_in,
            &provider,
        )?;

        let num_res = self.residuals.len();
        let mut grads = Vec::with_capacity(self.in_avals.len());
        for ct in cts_out.into_iter().skip(num_res) {
            grads.push(ad::instantiate_zeros(ct, &provider)?);
        }
        Ok(grads)
    }

    /// Single-cotangent convenience wrapper around [`VjpPullback::call`].
    pub fn call1(&self, cotangent: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(std::slice::from_ref(cotangent))
    }
}

impl JaxCallable for VjpPullback {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

/// Compute reverse-mode vector-Jacobian product `(primals_out, vjp_pullback)`
/// for `fun` at `primals` (upstream `jax.vjp`).
pub fn vjp<F: JaxCallable>(
    fun: F,
    primals: &[CoreIrValue],
) -> Result<(Vec<CoreIrValue>, VjpPullback), CoreIrError> {
    ensure_api_rules();
    let in_avals: Vec<ShapedArray> = primals
        .iter()
        .map(shaped_array_of_value)
        .collect::<Result<_, _>>()?;
    let (jaxpr, _consts) = trace_to_jaxpr(|args| fun.call_values(args), &in_avals)?;
    let out_count = jaxpr.out_avals().len();
    let nonzeros = vec![true; primals.len()];
    let instantiate = vec![false; out_count];
    let provider = ApiAdProvider;
    let lin = ad::linearize_jaxpr(
        &jaxpr,
        &nonzeros,
        &instantiate,
        &[false],
        true,
        &provider,
    )
    .map_err(jaxpr_err_to_core)?;

    let fwd_consts = lin
        .fwd_jaxpr
        .consts()
        .read()
        .expect("fwd jaxpr consts lock")
        .clone();
    let mut eval_bridge = ApiJaxprEvalBridge;
    let fwd_out = core::eval_jaxpr(&lin.fwd_jaxpr, &fwd_consts, primals, false, &mut eval_bridge)
        .map_err(jaxpr_err_to_core)?;
    let (out_primals_slice, residuals_slice) = fwd_out.split_at(out_count);
    let out_primals = out_primals_slice.to_vec();
    let residuals = residuals_slice.to_vec();

    upgrade_jaxpr_vars_for_ct(&lin.tangent_jaxpr);

    let pullback = VjpPullback {
        tangent_jaxpr: lin.tangent_jaxpr,
        residuals,
        in_avals,
        out_nonzeros: lin.out_nonzeros,
    };
    Ok((out_primals, pullback))
}

fn eval_value_and_grad_with_aux<F: JaxCallable>(
    fun: &F,
    options: &GradOptions,
    args: &[CoreIrValue],
) -> Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
    ensure_api_rules();
    if let Some(res) = fun.custom_vjp_value_and_grad(args, options) {
        return res;
    }
    let in_avals: Vec<ShapedArray> = args
        .iter()
        .map(shaped_array_of_value)
        .collect::<Result<_, _>>()?;
    let arg_dtypes: Vec<DType> = in_avals.iter().map(ShapedArray::dtype).collect();

    let (jaxpr, _consts) = trace_to_jaxpr(|vals| fun.call_values(vals), &in_avals)?;
    let out_avals = jaxpr.out_avals();
    if out_avals.is_empty() {
        return Err(type_error("grad requires a function returning at least one output"));
    }
    if options.has_aux && out_avals.len() < 2 {
        return Err(type_error(format!(
            "grad with has_aux=True requires fun to return at least 2 outputs (value, aux), got {}",
            out_avals.len()
        )));
    }
    if !options.has_aux && out_avals.len() != 1 {
        return Err(type_error(format!(
            "grad requires a scalar-output function returning 1 output, got {}",
            out_avals.len()
        )));
    }
    let primary_out = aval_to_shaped(&out_avals[0])?;
    let out_shape = shaped_usize_dims(&primary_out)?;
    validate_grad_contract(
        &options.argnums,
        &arg_dtypes,
        &out_shape,
        primary_out.dtype(),
        options.holomorphic,
        options.allow_int,
    )?;

    let mut nonzeros = vec![false; args.len()];
    for &idx in &options.argnums {
        nonzeros[idx] = true;
    }
    let nz_indices: Vec<usize> = nonzeros
        .iter()
        .enumerate()
        .filter_map(|(i, &nz)| nz.then_some(i))
        .collect();

    let out_count = out_avals.len();
    let instantiate = vec![false; out_count];
    let provider = ApiAdProvider;
    let lin = ad::linearize_jaxpr(
        &jaxpr,
        &nonzeros,
        &instantiate,
        &[false],
        true,
        &provider,
    )
    .map_err(jaxpr_err_to_core)?;

    let fwd_consts = lin
        .fwd_jaxpr
        .consts()
        .read()
        .expect("fwd jaxpr consts lock")
        .clone();
    let mut eval_bridge = ApiJaxprEvalBridge;
    let fwd_out = core::eval_jaxpr(&lin.fwd_jaxpr, &fwd_consts, args, false, &mut eval_bridge)
        .map_err(jaxpr_err_to_core)?;
    let (out_primals_slice, residuals_slice) = fwd_out.split_at(out_count);
    let primary_value = Arc::clone(&out_primals_slice[0]);
    let aux_values = if options.has_aux && out_primals_slice.len() > 1 {
        out_primals_slice[1..].to_vec()
    } else {
        Vec::new()
    };
    let residuals = residuals_slice.to_vec();

    upgrade_jaxpr_vars_for_ct(&lin.tangent_jaxpr);

    let mut primals_in = Vec::with_capacity(residuals.len() + nz_indices.len());
    primals_in.extend(residuals.iter().cloned());
    for &idx in &nz_indices {
        let ct_aval = AbstractValueRef::new(AdShapedAval(in_avals[idx].tangent_aval()));
        primals_in.push(Arc::new(UndefinedPrimal::new(ct_aval)) as CoreIrValue);
    }

    let mut cts_in = Vec::new();
    for (out_idx, &nz) in lin.out_nonzeros.iter().enumerate() {
        if !nz {
            continue;
        }
        if out_idx == 0 {
            cts_in.push(ones_scalar_of_dtype(primary_out.dtype())?);
        } else {
            let aux_aval = aval_to_shaped(&out_avals[out_idx])?;
            let ct_aval = AbstractValueRef::new(AdShapedAval(aux_aval.tangent_aval()));
            cts_in.push(Arc::new(Zero::new(ct_aval)) as CoreIrValue);
        }
    }

    let tangent_consts = lin
        .tangent_jaxpr
        .consts()
        .read()
        .expect("tangent jaxpr consts lock")
        .clone();
    let (cts_out, _logs) = run_backward_pass(
        &lin.tangent_jaxpr,
        &tangent_consts,
        &primals_in,
        &cts_in,
        &provider,
    )?;

    let mut grad_by_idx: HashMap<usize, CoreIrValue> = HashMap::with_capacity(nz_indices.len());
    for (&idx, ct) in nz_indices
        .iter()
        .zip(cts_out.into_iter().skip(residuals.len()))
    {
        grad_by_idx.insert(idx, ad::instantiate_zeros(ct, &provider)?);
    }
    let ordered_grads: Vec<CoreIrValue> = options
        .argnums
        .iter()
        .map(|idx| Arc::clone(&grad_by_idx[idx]))
        .collect();
    Ok((primary_value, aux_values, ordered_grads))
}

// ---------------------------------------------------------------------------
// `vmap`
// ---------------------------------------------------------------------------

/// Callable returned by [`vmap`] and [`vmap_with_options`].
#[derive(Clone)]
pub struct VmapFn<F> {
    fun: F,
    options: VmapOptions,
}

/// Vectorize `fun` along axis `0` (upstream `jax.vmap`).
pub fn vmap<F: JaxCallable>(fun: F) -> VmapFn<F> {
    vmap_with_options(fun, VmapOptions::default())
}

/// Vectorize `fun` with explicit [`VmapOptions`].
pub fn vmap_with_options<F: JaxCallable>(fun: F, options: VmapOptions) -> VmapFn<F> {
    VmapFn { fun, options }
}

impl<F: JaxCallable> VmapFn<F> {
    pub fn options(&self) -> &VmapOptions {
        &self.options
    }

    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        ensure_api_rules();
        let in_axes_opt: Vec<Option<isize>> = if self.options.in_axes.is_empty() {
            vec![Some(0); args.len()]
        } else if self.options.in_axes.len() == args.len() {
            self.options.in_axes.clone()
        } else {
            return Err(value_error(format!(
                "vmap in_axes length {} does not match {} arguments",
                self.options.in_axes.len(),
                args.len()
            )));
        };

        let mut mapped_sizes = Vec::new();
        let mut in_bdims = Vec::with_capacity(args.len());
        let mut unbatched_in_avals = Vec::with_capacity(args.len());

        for (arg, axis_spec) in args.iter().zip(in_axes_opt.iter()) {
            let shaped = shaped_array_of_value(arg)?;
            let mut dims = shaped_usize_dims(&shaped)?;
            match axis_spec {
                None => {
                    in_bdims.push(BatchDim::NotMapped);
                    unbatched_in_avals.push(shaped);
                }
                Some(ax) => {
                    let canon = batching::canonicalize_axis_usize(*ax, dims.len())?;
                    mapped_sizes.push(dims[canon]);
                    dims.remove(canon);
                    in_bdims.push(BatchDim::Axis(canon));
                    unbatched_in_avals.push(ShapedArray::new(
                        dims.into_iter().map(BigInt::from).collect(),
                        shaped.dtype(),
                        shaped.weak_type(),
                    ));
                }
            }
        }

        let axis_size = validate_vmap_axis_size(&mapped_sizes, self.options.axis_size)?;
        let (jaxpr, _consts) =
            trace_to_jaxpr(|vals| self.fun.call_values(vals), &unbatched_in_avals)?;
        let out_count = jaxpr.out_avals().len();

        let out_dests: Vec<OutAxisDest> = if self.options.out_axes.is_empty() {
            vec![OutAxisDest::Axis(0); out_count]
        } else if self.options.out_axes.len() == out_count {
            let mut dests = Vec::with_capacity(out_count);
            for (out_aval, &spec) in jaxpr.out_avals().iter().zip(self.options.out_axes.iter()) {
                match spec {
                    None => dests.push(OutAxisDest::NotMapped),
                    Some(ax) => {
                        let out_rank = shaped_usize_dims(&aval_to_shaped(out_aval)?)?.len();
                        let canon = batching::canonicalize_axis_usize(ax, out_rank + 1)?;
                        dests.push(OutAxisDest::Axis(canon));
                    }
                }
            }
            dests
        } else {
            return Err(value_error(format!(
                "vmap out_axes length {} does not match {} outputs",
                self.options.out_axes.len(),
                out_count
            )));
        };

        let axis_data = AxisData::new(self.options.axis_name.clone(), axis_size, None, None);
        let provider = ApiBatchProvider;
        let (batched_jaxpr, _out_batched) =
            batching::batch_jaxpr_axes(&jaxpr, &axis_data, &in_bdims, &out_dests, &provider)
                .map_err(jaxpr_err_to_core)?;

        let batched_consts = batched_jaxpr
            .consts()
            .read()
            .expect("batched jaxpr consts lock")
            .clone();
        let mut eval_bridge = ApiJaxprEvalBridge;
        let _trace_guard = push_active_dynamic_trace(find_active_dynamic_trace(args));
        core::eval_jaxpr(&batched_jaxpr, &batched_consts, args, false, &mut eval_bridge)
            .map_err(jaxpr_err_to_core)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call1(self, x)
    }

    pub fn call2(&self, x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call2(self, x, y)
    }
}

impl<F: JaxCallable> JaxCallable for VmapFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

// ---------------------------------------------------------------------------
// `remat` / `checkpoint`
// ---------------------------------------------------------------------------

/// Callable returned by [`remat`], [`remat_with_options`], [`checkpoint`], and
/// [`checkpoint_with_options`].
#[derive(Clone)]
pub struct RematFn<F> {
    fun: F,
    options: RematOptions,
}

/// Wrap `fun` for activation rematerialization (upstream `jax.remat`).
pub fn remat<F: JaxCallable>(fun: F) -> RematFn<F> {
    remat_with_options(fun, RematOptions::default())
}

/// Wrap `fun` for rematerialization with explicit [`RematOptions`].
pub fn remat_with_options<F: JaxCallable>(fun: F, options: RematOptions) -> RematFn<F> {
    RematFn { fun, options }
}

/// Alias for [`remat`] (upstream `jax.checkpoint`).
pub fn checkpoint<F: JaxCallable>(fun: F) -> RematFn<F> {
    remat(fun)
}

/// Alias for [`remat_with_options`].
pub fn checkpoint_with_options<F: JaxCallable>(fun: F, options: RematOptions) -> RematFn<F> {
    remat_with_options(fun, options)
}

impl<F: JaxCallable> RematFn<F> {
    pub fn options(&self) -> &RematOptions {
        &self.options
    }

    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        ensure_api_rules();
        let Some(dyn_trace) = find_active_dynamic_trace(args) else {
            return self.fun.call_values(args);
        };
        let in_avals: Vec<ShapedArray> = args
            .iter()
            .map(shaped_array_of_value)
            .collect::<Result<_, _>>()?;
        let (inner_jaxpr, consts) = trace_to_jaxpr(|vals| self.fun.call_values(vals), &in_avals)?;
        let inner_no_consts = if consts.is_empty() {
            inner_jaxpr
        } else {
            partial_eval::convert_constvars_jaxpr(&inner_jaxpr).map_err(jaxpr_err_to_core)?
        };
        let mut all_args = Vec::with_capacity(consts.len() + args.len());
        all_args.extend(consts);
        all_args.extend(args.iter().cloned());
        let parent: CoreIrValue = Arc::new(dyn_trace);
        let packed = ad_checkpoint::remat_bind(
            &all_args,
            inner_no_consts,
            self.options.prevent_cse,
            false,
            self.options.policy.clone(),
            Some(&parent),
            &ApiAdProvider,
        )?;
        ad::unpack_multi_values(&packed)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call1(self, x)
    }
}

impl<F: JaxCallable> JaxCallable for RematFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

// ---------------------------------------------------------------------------
// Device & backend helpers (backward-compatible)
// ---------------------------------------------------------------------------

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
            let mut outs = eval_primitive_host(lax::add_p(), args, JaxprParams::default())?;
            return Ok(EvalOutput::Single(
                outs.pop()
                    .ok_or_else(|| runtime_error("add_any returned no output"))?,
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
        let mut outs = eval_primitive_host(&prim, args, bind_params)?;
        if prim.multiple_results() {
            Ok(EvalOutput::Multiple(outs))
        } else {
            Ok(EvalOutput::Single(
                outs.pop()
                    .ok_or_else(|| runtime_error("single-result primitive returned no output"))?,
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
        let mut out = eval_primitive_host(lax::add_p(), &[x, y], JaxprParams::default())?;
        Ok(out.pop().expect("add returns 1 output"))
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
            let mut out = eval_primitive_host(lax::add_p(), args, JaxprParams::default())?;
            return Ok(out
                .pop()
                .ok_or_else(|| runtime_error("add_any returned no output"))?);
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
        let mut out = eval_primitive_host(primitive, args, params.clone())?;
        if primitive.multiple_results() {
            Ok(Arc::new(JaxprTuple::new(out)) as CoreIrValue)
        } else {
            Ok(out
                .pop()
                .ok_or_else(|| runtime_error("single-result primitive returned no output"))?)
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
            let mut out = eval_primitive_host(
                lax::add_p(),
                &[Arc::clone(x), Arc::clone(y)],
                JaxprParams::default(),
            )?;
            Ok(out.pop().expect("add returns 1 output"))
        });
        ad_util::register_raw_jaxval_adder(TypeId::of::<NdArrayValue>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<Array>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<DynamicJaxprTracer>(), adder);

        register_standard_ad_rules();
        register_standard_batching_rules();
    });
}

fn register_standard_ad_rules() {
    let empty_params = JaxprParams::default();

    // Linear arithmetic: add, sub, neg
    ad::deflinear2(
        &lax::add_p().as_primitive().expect("add"),
        Arc::new(|ct, _primals, _params, _provider| Ok(vec![Some(Arc::clone(&ct)), Some(ct)])),
    );
    ad::deflinear2(
        &lax::sub_p().as_primitive().expect("sub"),
        Arc::new(|ct, _primals, _params, provider| {
            let neg_ct = provider.eval_primitive(
                lax::neg_p(),
                std::slice::from_ref(&ct),
                &JaxprParams::default(),
            )?;
            Ok(vec![Some(ct), Some(neg_ct)])
        }),
    );
    ad::deflinear2(
        &lax::neg_p().as_primitive().expect("neg"),
        Arc::new(|ct, _primals, _params, provider| {
            let neg_ct = provider.eval_primitive(
                lax::neg_p(),
                std::slice::from_ref(&ct),
                &JaxprParams::default(),
            )?;
            Ok(vec![Some(neg_ct)])
        }),
    );

    // Bilinear: mul (conjugate non-cotangent operand for complex reverse-mode AD)
    ad::defbilinear(
        &lax::mul_p().as_primitive().expect("mul"),
        Arc::new(|ct, _x, y, _params, provider| {
            let y_c = maybe_conj(Arc::clone(y), provider)?;
            provider.eval_primitive(lax::mul_p(), &[ct, y_c], &JaxprParams::default())
        }),
        Arc::new(|ct, x, _y, _params, provider| {
            let x_c = maybe_conj(Arc::clone(x), provider)?;
            provider.eval_primitive(lax::mul_p(), &[x_c, ct], &JaxprParams::default())
        }),
    );

    // Division: div
    let div_prim = lax::div_p().as_primitive().expect("div");
    ad::register_jvp(
        &div_prim,
        Arc::new(|parent, primals, tangents, _params, provider| {
            let x = &primals[0];
            let y = &primals[1];
            let dx = &tangents[0];
            let dy = &tangents[1];
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::div_p(),
                &[Arc::clone(x), Arc::clone(y)],
                &JaxprParams::default(),
                provider,
            )?;
            let t_x = if ad::is_zero(dx) {
                None
            } else {
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::div_p(),
                    &[Arc::clone(dx), Arc::clone(y)],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let t_y = if ad::is_zero(dy) {
                None
            } else {
                let prod = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[Arc::clone(&out), Arc::clone(dy)],
                    &JaxprParams::default(),
                    provider,
                )?;
                let quot = ad::bind_primitive_with_parent(
                    parent,
                    lax::div_p(),
                    &[prod, Arc::clone(y)],
                    &JaxprParams::default(),
                    provider,
                )?;
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::neg_p(),
                    &[quot],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let tangent = match (t_x, t_y) {
                (None, None) => ad::p2tz_core(&out, provider)?,
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) => ad::bind_primitive_with_parent(
                    parent,
                    lax::add_p(),
                    &[a, b],
                    &JaxprParams::default(),
                    provider,
                )?,
            };
            Ok((out, tangent))
        }),
    );
    ad::register_transpose(
        &div_prim,
        Arc::new(|ct, primals, _params, provider| {
            if ad::is_undefined_primal(&primals[0]) && !ad::is_undefined_primal(&primals[1]) {
                if ad::is_zero(&ct) {
                    let up = (&*primals[0] as &dyn Any)
                        .downcast_ref::<UndefinedPrimal>()
                        .expect("checked undefined primal");
                    return Ok(vec![Some(Arc::new(Zero::new(up.aval.to_ct_aval()?))), None]);
                }
                let out = provider.eval_primitive(
                    lax::div_p(),
                    &[ct, Arc::clone(&primals[1])],
                    &JaxprParams::default(),
                )?;
                Ok(vec![Some(out), None])
            } else {
                Err(type_error(
                    "div transpose only defined for linear numerator argument",
                ))
            }
        }),
    );

    // Unary elementwise ops: exp, log, sin, cos, tanh, sqrt, square, abs, sign
    ad::defjvp2(
        &lax::exp_p().as_primitive().expect("exp"),
        vec![Some(Arc::new(|parent, g, ans, _primals, _params, provider| {
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, Arc::clone(ans)],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::log_p().as_primitive().expect("log"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            ad::bind_primitive_with_parent(
                parent,
                lax::div_p(),
                &[g, Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::sin_p().as_primitive().expect("sin"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            let c = ad::bind_primitive_with_parent(
                parent,
                lax::cos_p(),
                &[Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, c],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::cos_p().as_primitive().expect("cos"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            let s = ad::bind_primitive_with_parent(
                parent,
                lax::sin_p(),
                &[Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )?;
            let ns = ad::bind_primitive_with_parent(
                parent,
                lax::neg_p(),
                &[s],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, ns],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp2(
        &lax::tanh_p().as_primitive().expect("tanh"),
        vec![Some(Arc::new(|parent, g, ans, _primals, _params, provider| {
            let one = scalar_like_value(parent, ans, 1.0, provider)?;
            let sq = ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[Arc::clone(ans), Arc::clone(ans)],
                &JaxprParams::default(),
                provider,
            )?;
            let diff = ad::bind_primitive_with_parent(
                parent,
                lax::sub_p(),
                &[one, sq],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, diff],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp2(
        &lax::sqrt_p().as_primitive().expect("sqrt"),
        vec![Some(Arc::new(|parent, g, ans, _primals, _params, provider| {
            let two = scalar_like_value(parent, ans, 2.0, provider)?;
            let denom = ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[two, Arc::clone(ans)],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::div_p(),
                &[g, denom],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::square_p().as_primitive().expect("square"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            let two = scalar_like_value(parent, &primals[0], 2.0, provider)?;
            let two_x = ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[two, Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, two_x],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::abs_p().as_primitive().expect("abs"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            // Upstream lax._abs_jvp (real): select_n(x >= 0, -g, g) so d|0| = +1.
            let zero = scalar_like_value(parent, &primals[0], 0.0, provider)?;
            let ge = ad::bind_primitive_with_parent(
                parent,
                lax::ge_p(),
                &[Arc::clone(&primals[0]), zero],
                &JaxprParams::default(),
                provider,
            )?;
            let neg_g = ad::bind_primitive_with_parent(
                parent,
                lax::neg_p(),
                std::slice::from_ref(&g),
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                &[ge, neg_g, g],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::relu_p().as_primitive().expect("relu"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            // Upstream `jax/_src/nn/functions.py:105`: select(x > 0, g, 0).
            let zero = scalar_like_value(parent, &primals[0], 0.0, provider)?;
            let gt = ad::bind_primitive_with_parent(
                parent,
                lax::gt_p(),
                &[Arc::clone(&primals[0]), Arc::clone(&zero)],
                &JaxprParams::default(),
                provider,
            )?;
            let zero_g = scalar_like_value(parent, &g, 0.0, provider)?;
            ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                &[gt, zero_g, g],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp_zero(&lax::sign_p().as_primitive().expect("sign"));

    // Non-differentiable comparison and bitwise primitives
    for prim in [
        lax::eq_p(),
        lax::ne_p(),
        lax::lt_p(),
        lax::le_p(),
        lax::gt_p(),
        lax::ge_p(),
        lax::and_p(),
        lax::or_p(),
        lax::xor_p(),
    ] {
        ad::defjvp_zero(&prim.as_primitive().expect("cmp/bitwise prim"));
    }

    // max / min JVP matching upstream `jax/_src/lax/lax.py:6259-6270,12038-12045`
    // (`_balanced_cmp`: 1.0 if a > b, 0.5 if a == b, 0.0 if a < b or NaN).
    for (prim, is_max) in [(lax::max_p(), true), (lax::min_p(), false)] {
        ad::register_jvp(
            &prim.as_primitive().expect("max/min prim"),
            Arc::new(move |parent, primals, tangents, _params, provider| {
                let x = &primals[0];
                let y = &primals[1];
                let dx = &tangents[0];
                let dy = &tangents[1];
                let op = if is_max { lax::max_p() } else { lax::min_p() };
                let out = ad::bind_primitive_with_parent(
                    parent,
                    op,
                    &[Arc::clone(x), Arc::clone(y)],
                    &JaxprParams::default(),
                    provider,
                )?;
                if ad::is_zero(dx) && ad::is_zero(dy) {
                    let zero = ad::p2tz_core(&out, provider)?;
                    return Ok((out, zero));
                }
                let balanced_cmp = |a: &CoreIrValue, b: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
                    let gt_mask = ad::bind_primitive_with_parent(
                        parent,
                        lax::gt_p(),
                        &[Arc::clone(a), Arc::clone(b)],
                        &JaxprParams::default(),
                        provider,
                    )?;
                    let eq_mask = ad::bind_primitive_with_parent(
                        parent,
                        lax::eq_p(),
                        &[Arc::clone(a), Arc::clone(b)],
                        &JaxprParams::default(),
                        provider,
                    )?;
                    let zero = scalar_like_value(parent, a, 0.0, provider)?;
                    let half = scalar_like_value(parent, a, 0.5, provider)?;
                    let one = scalar_like_value(parent, a, 1.0, provider)?;
                    let eq_branch = ad::bind_primitive_with_parent(
                        parent,
                        lax::select_p(),
                        &[eq_mask, zero, half],
                        &JaxprParams::default(),
                        provider,
                    )?;
                    ad::bind_primitive_with_parent(
                        parent,
                        lax::select_p(),
                        &[gt_mask, eq_branch, one],
                        &JaxprParams::default(),
                        provider,
                    )
                };
                let lhs_term = if ad::is_zero(dx) {
                    None
                } else {
                    let w = if is_max {
                        balanced_cmp(x, y)?
                    } else {
                        balanced_cmp(y, x)?
                    };
                    Some(ad::bind_primitive_with_parent(
                        parent,
                        lax::mul_p(),
                        &[Arc::clone(dx), w],
                        &JaxprParams::default(),
                        provider,
                    )?)
                };
                let rhs_term = if ad::is_zero(dy) {
                    None
                } else {
                    let w = if is_max {
                        balanced_cmp(y, x)?
                    } else {
                        balanced_cmp(x, y)?
                    };
                    Some(ad::bind_primitive_with_parent(
                        parent,
                        lax::mul_p(),
                        &[Arc::clone(dy), w],
                        &JaxprParams::default(),
                        provider,
                    )?)
                };
                let tangent = match (lhs_term, rhs_term) {
                    (Some(l), Some(r)) => ad::bind_primitive_with_parent(
                        parent,
                        lax::add_p(),
                        &[l, r],
                        &JaxprParams::default(),
                        provider,
                    )?,
                    (Some(l), None) => l,
                    (None, Some(r)) => r,
                    (None, None) => unreachable!(),
                };
                Ok((out, tangent))
            }),
        );
    }

    // select_n JVP + transpose (2-case bool selector)
    let select_prim = lax::select_p().as_primitive().expect("select_n");
    ad::register_jvp(
        &select_prim,
        Arc::new(|parent, primals, tangents, _params, provider| {
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                primals,
                &JaxprParams::default(),
                provider,
            )?;
            if primals.len() != 3 || (ad::is_zero(&tangents[1]) && ad::is_zero(&tangents[2])) {
                let zero = ad::p2tz_core(&out, provider)?;
                return Ok((out, zero));
            }
            let df = if ad::is_zero(&tangents[1]) {
                ad::instantiate_zeros(Arc::clone(&tangents[1]), provider)?
            } else {
                Arc::clone(&tangents[1])
            };
            let dt = if ad::is_zero(&tangents[2]) {
                ad::instantiate_zeros(Arc::clone(&tangents[2]), provider)?
            } else {
                Arc::clone(&tangents[2])
            };
            let tangent = ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                &[Arc::clone(&primals[0]), df, dt],
                &JaxprParams::default(),
                provider,
            )?;
            Ok((out, tangent))
        }),
    );
    ad::register_transpose(
        &select_prim,
        Arc::new(|ct, primals, _params, provider| {
            if primals.len() != 3 || ad::is_undefined_primal(&primals[0]) {
                return Err(type_error("select_n transpose expects 2-case bool selector with concrete predicate"));
            }
            if ad::is_zero(&ct) {
                return Ok(vec![None; primals.len()]);
            }
            let zero = scalar_like_value(None, &ct, 0.0, provider)?;
            let ct_false = if ad::is_undefined_primal(&primals[1]) {
                Some(provider.eval_primitive(
                    lax::select_p(),
                    &[Arc::clone(&primals[0]), Arc::clone(&ct), Arc::clone(&zero)],
                    &JaxprParams::default(),
                )?)
            } else {
                None
            };
            let ct_true = if ad::is_undefined_primal(&primals[2]) {
                Some(provider.eval_primitive(
                    lax::select_p(),
                    &[Arc::clone(&primals[0]), zero, ct],
                    &JaxprParams::default(),
                )?)
            } else {
                None
            };
            Ok(vec![None, ct_false, ct_true])
        }),
    );

    // clamp(min, x, max) JVP
    ad::register_jvp(
        &lax::clamp_p().as_primitive().expect("clamp"),
        Arc::new(|parent, primals, tangents, _params, provider| {
            let (lo, x, hi) = (&primals[0], &primals[1], &primals[2]);
            let (dlo, dx, dhi) = (&tangents[0], &tangents[1], &tangents[2]);
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::clamp_p(),
                primals,
                &JaxprParams::default(),
                provider,
            )?;
            if ad::is_zero(dlo) && ad::is_zero(dx) && ad::is_zero(dhi) {
                let zero = ad::p2tz_core(&out, provider)?;
                return Ok((out, zero));
            }
            let zero = scalar_like_value(parent, &out, 0.0, provider)?;
            let mut acc: Option<CoreIrValue> = None;
            let mut add_term = |term: CoreIrValue| -> Result<(), CoreIrError> {
                acc = Some(match acc.take() {
                    None => term,
                    Some(prev) => ad::bind_primitive_with_parent(
                        parent,
                        lax::add_p(),
                        &[prev, term],
                        &JaxprParams::default(),
                        provider,
                    )?,
                });
                Ok(())
            };
            // Upstream `jax/_src/lax/lax.py:8724-8732`: strict inequalities on operand,
            // and `gt(lo, x) & lt(lo, hi)` on min (so min >= max selects max).
            if !ad::is_zero(dx) {
                let gt_lo = ad::bind_primitive_with_parent(parent, lax::gt_p(), &[Arc::clone(x), Arc::clone(lo)], &JaxprParams::default(), provider)?;
                let lt_hi = ad::bind_primitive_with_parent(parent, lax::lt_p(), &[Arc::clone(x), Arc::clone(hi)], &JaxprParams::default(), provider)?;
                let in_range = ad::bind_primitive_with_parent(parent, lax::and_p(), &[gt_lo, lt_hi], &JaxprParams::default(), provider)?;
                let t = ad::bind_primitive_with_parent(parent, lax::select_p(), &[in_range, Arc::clone(&zero), Arc::clone(dx)], &JaxprParams::default(), provider)?;
                add_term(t)?;
            }
            if !ad::is_zero(dlo) {
                let gt_x = ad::bind_primitive_with_parent(parent, lax::gt_p(), &[Arc::clone(lo), Arc::clone(x)], &JaxprParams::default(), provider)?;
                let lt_hi = ad::bind_primitive_with_parent(parent, lax::lt_p(), &[Arc::clone(lo), Arc::clone(hi)], &JaxprParams::default(), provider)?;
                let use_lo = ad::bind_primitive_with_parent(parent, lax::and_p(), &[gt_x, lt_hi], &JaxprParams::default(), provider)?;
                let t = ad::bind_primitive_with_parent(parent, lax::select_p(), &[use_lo, Arc::clone(&zero), Arc::clone(dlo)], &JaxprParams::default(), provider)?;
                add_term(t)?;
            }
            if !ad::is_zero(dhi) {
                let gt_hi = ad::bind_primitive_with_parent(parent, lax::gt_p(), &[Arc::clone(x), Arc::clone(hi)], &JaxprParams::default(), provider)?;
                let t = ad::bind_primitive_with_parent(parent, lax::select_p(), &[gt_hi, zero, Arc::clone(dhi)], &JaxprParams::default(), provider)?;
                add_term(t)?;
            }
            Ok((out, acc.expect("at least one nonzero tangent")))
        }),
    );

    // Power: pow
    ad::register_jvp(
        &lax::pow_p().as_primitive().expect("pow"),
        Arc::new(|parent, primals, tangents, _params, provider| {
            let x = &primals[0];
            let y = &primals[1];
            let dx = &tangents[0];
            let dy = &tangents[1];
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::pow_p(),
                &[Arc::clone(x), Arc::clone(y)],
                &JaxprParams::default(),
                provider,
            )?;
            let t_x = if ad::is_zero(dx) {
                None
            } else {
                // Upstream `jax/_src/lax/lax.py:5758-5762` (`_pow_jvp_lhs`):
                // select(y == 0, 0, replace_zero(y) * x^(y - 1)) so d(0^0)/dx = 0.
                let zero = scalar_like_value(parent, y, 0.0, provider)?;
                let one = scalar_like_value(parent, y, 1.0, provider)?;
                let is_zero_y = ad::bind_primitive_with_parent(
                    parent,
                    lax::eq_p(),
                    &[Arc::clone(y), Arc::clone(&zero)],
                    &JaxprParams::default(),
                    provider,
                )?;
                let y_safe = ad::bind_primitive_with_parent(
                    parent,
                    lax::select_p(),
                    &[Arc::clone(&is_zero_y), Arc::clone(y), Arc::clone(&one)],
                    &JaxprParams::default(),
                    provider,
                )?;
                let ym1 = ad::bind_primitive_with_parent(
                    parent,
                    lax::sub_p(),
                    &[Arc::clone(y), one],
                    &JaxprParams::default(),
                    provider,
                )?;
                let x_ym1 = ad::bind_primitive_with_parent(
                    parent,
                    lax::pow_p(),
                    &[Arc::clone(x), ym1],
                    &JaxprParams::default(),
                    provider,
                )?;
                let raw_coeff = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[y_safe, x_ym1],
                    &JaxprParams::default(),
                    provider,
                )?;
                let coeff = ad::bind_primitive_with_parent(
                    parent,
                    lax::select_p(),
                    &[is_zero_y, raw_coeff, zero],
                    &JaxprParams::default(),
                    provider,
                )?;
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[coeff, Arc::clone(dx)],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let t_y = if ad::is_zero(dy) {
                None
            } else {
                // Upstream lax._pow_jvp_rhs: replace x == 0 with 1 before log so
                // d(0^y)/dy = 0 * log(1) = 0 instead of 0 * (-inf) = NaN.
                let zero = scalar_like_value(parent, x, 0.0, provider)?;
                let one = scalar_like_value(parent, x, 1.0, provider)?;
                let is_zero_x = ad::bind_primitive_with_parent(
                    parent,
                    lax::eq_p(),
                    &[Arc::clone(x), zero],
                    &JaxprParams::default(),
                    provider,
                )?;
                let x_safe = ad::bind_primitive_with_parent(
                    parent,
                    lax::select_p(),
                    &[is_zero_x, Arc::clone(x), one],
                    &JaxprParams::default(),
                    provider,
                )?;
                let log_x = ad::bind_primitive_with_parent(
                    parent,
                    lax::log_p(),
                    &[x_safe],
                    &JaxprParams::default(),
                    provider,
                )?;
                let coeff = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[Arc::clone(&out), log_x],
                    &JaxprParams::default(),
                    provider,
                )?;
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[coeff, Arc::clone(dy)],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let tangent = match (t_x, t_y) {
                (None, None) => ad::p2tz_core(&out, provider)?,
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) => ad::bind_primitive_with_parent(
                    parent,
                    lax::add_p(),
                    &[a, b],
                    &JaxprParams::default(),
                    provider,
                )?,
            };
            Ok((out, tangent))
        }),
    );

    // Shape & reduction linear primitives: reduce_sum, broadcast_in_dim, reshape, transpose, squeeze
    ad::deflinear2(
        &lax::reduce_sum_p().as_primitive().expect("reduce_sum"),
        Arc::new(|ct, primals, params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("reduce_sum transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let axes = read_usize_tuple_param(params, "axes")?;
            let kept: Vec<usize> = (0..in_shape.len())
                .filter(|d| !axes.contains(d))
                .collect();
            let b_params = make_params(vec![
                ("shape", usizes_param(&in_shape)),
                ("broadcast_dimensions", usizes_param(&kept)),
            ]);
            let out = provider.eval_primitive(lax::broadcast_in_dim_p(), &[ct], &b_params)?;
            Ok(vec![Some(out)])
        }),
    );

    ad::deflinear2(
        &lax::broadcast_in_dim_p()
            .as_primitive()
            .expect("broadcast_in_dim"),
        Arc::new(|ct, primals, params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("broadcast_in_dim transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let out_shape = read_usize_tuple_param(params, "shape")?;
            let bdims = read_usize_tuple_param(params, "broadcast_dimensions")?;
            let mut sum_axes = Vec::new();
            for (d, &size) in out_shape.iter().enumerate() {
                if let Some(pos) = bdims.iter().position(|&b| b == d) {
                    if in_shape[pos] == 1 && size > 1 {
                        sum_axes.push(d);
                    }
                } else {
                    sum_axes.push(d);
                }
            }
            let mut res = ct;
            if !sum_axes.is_empty() {
                let r_params = make_params(vec![("axes", usizes_param(&sum_axes))]);
                res = provider.eval_primitive(lax::reduce_sum_p(), &[res], &r_params)?;
            }
            let cur_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, &res)?)?)?;
            if cur_shape != in_shape {
                let rs_params = make_params(vec![("new_sizes", usizes_param(&in_shape))]);
                res = provider.eval_primitive(lax::reshape_p(), &[res], &rs_params)?;
            }
            Ok(vec![Some(res)])
        }),
    );

    ad::deflinear2(
        &lax::reshape_p().as_primitive().expect("reshape"),
        Arc::new(|ct, primals, _params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("reshape transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let rs_params = make_params(vec![("new_sizes", usizes_param(&in_shape))]);
            let out = provider.eval_primitive(lax::reshape_p(), &[ct], &rs_params)?;
            Ok(vec![Some(out)])
        }),
    );

    ad::deflinear2(
        &lax::transpose_p().as_primitive().expect("transpose"),
        Arc::new(|ct, _primals, params, provider| {
            let perm = read_usize_tuple_param(params, "permutation")?;
            let mut inv = vec![0usize; perm.len()];
            for (i, &p) in perm.iter().enumerate() {
                inv[p] = i;
            }
            let t_params = make_params(vec![("permutation", usizes_param(&inv))]);
            let out = provider.eval_primitive(lax::transpose_p(), &[ct], &t_params)?;
            Ok(vec![Some(out)])
        }),
    );

    ad::deflinear2(
        &lax::squeeze_p().as_primitive().expect("squeeze"),
        Arc::new(|ct, primals, _params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("squeeze transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let rs_params = make_params(vec![("new_sizes", usizes_param(&in_shape))]);
            let out = provider.eval_primitive(lax::reshape_p(), &[ct], &rs_params)?;
            Ok(vec![Some(out)])
        }),
    );

    // Bilinear: dot_general
    ad::defbilinear(
        &lax::dot_general_p().as_primitive().expect("dot_general"),
        Arc::new(|ct, x_up, y, params, provider| {
            let ((lc, rc), (lb, rb)) =
                lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let x_shape = shaped_usize_dims(&aval_to_shaped(&undefined_or_val_aval(x_up, provider)?)?)?;
            let y_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, y)?)?)?;
            dot_general_transpose_side(ct, y, &x_shape, &y_shape, &lc, &rc, &lb, &rb, true, provider)
        }),
        Arc::new(|ct, x, y_up, params, provider| {
            let ((lc, rc), (lb, rb)) =
                lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let x_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, x)?)?)?;
            let y_shape = shaped_usize_dims(&aval_to_shaped(&undefined_or_val_aval(y_up, provider)?)?)?;
            dot_general_transpose_side(ct, x, &y_shape, &x_shape, &rc, &lc, &rb, &lb, false, provider)
        }),
    );

    // Linearize + reverse-mode transpose for `remat_p`
    let remat_prim = ad_checkpoint::remat_p().as_primitive().expect("remat");
    ad::register_linearize(
        &remat_prim,
        Arc::new(|parent, is_vjp, in_nzs, primals, params, provider| {
            let sub = params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat linearize requires a jaxpr parameter"))?;
            let out_count = sub.out_avals().len();
            let instantiate = vec![false; out_count];
            let lin = ad::linearize_jaxpr(&sub, in_nzs, &instantiate, &[false], is_vjp, provider)
                .map_err(jaxpr_err_to_core)?;
            let (fwd_no_consts, fwd_consts) =
                partial_eval::separate_consts(&lin.fwd_jaxpr).map_err(jaxpr_err_to_core)?;
            let mut fwd_args = fwd_consts;
            fwd_args.extend(primals.iter().cloned());
            let fwd_packed = ad_checkpoint::remat_bind(
                &fwd_args,
                fwd_no_consts,
                true,
                true,
                Some(ad_checkpoint::param_remat_policy(params)),
                parent,
                provider,
            )?;
            let fwd_outs = ad::unpack_multi_values(&fwd_packed)?;
            let (out_primals_slice, residuals_slice) = fwd_outs.split_at(out_count);
            let out_primals = out_primals_slice.to_vec();
            let residuals = residuals_slice.to_vec();
            let tangent_jaxpr = lin.tangent_jaxpr;
            let policy = ad_checkpoint::param_remat_policy(params);
            let linearized: ad::LinearizedFn = Box::new(
                move |tangent_parent, res, _sres, tangents, lin_provider| {
                    let mut args = Vec::with_capacity(res.len() + tangents.len());
                    args.extend(res.iter().cloned());
                    args.extend(tangents.iter().cloned());
                    ad_checkpoint::remat_bind(
                        &args,
                        tangent_jaxpr.clone(),
                        true,
                        true,
                        Some(policy.clone()),
                        tangent_parent,
                        lin_provider,
                    )
                },
            );
            Ok(ad::LinearizeRuleOutput {
                primal_out: Arc::new(JaxprTuple::new(out_primals)) as CoreIrValue,
                tangent_nzs_out: lin.out_nonzeros,
                residuals,
                structured_res: None,
                linearized,
            })
        }),
    );
    ad::register_transpose(
        &remat_prim,
        Arc::new(|ct, primals, params, provider| {
            let sub = params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat transpose requires a jaxpr parameter"))?;
            upgrade_jaxpr_vars_for_ct(&sub);
            let sub_consts = sub.consts().read().expect("sub jaxpr consts lock").clone();
            let cts_in = ad::unpack_multi_values(&ct)?;
            let (cts_out, _) = run_backward_pass(&sub, &sub_consts, primals, &cts_in, provider)?;
            Ok(cts_out.into_iter().map(Some).collect())
        }),
    );

    let _ = empty_params;
}

#[allow(clippy::too_many_arguments)]
fn dot_general_transpose_side(
    ct: CoreIrValue,
    other: &CoreIrValue,
    target_shape: &[usize],
    other_shape: &[usize],
    target_c: &[usize],
    other_c: &[usize],
    target_b: &[usize],
    other_b: &[usize],
    is_lhs: bool,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let target_free: Vec<usize> = (0..target_shape.len())
        .filter(|d| !target_b.contains(d) && !target_c.contains(d))
        .collect();
    let other_free: Vec<usize> = (0..other_shape.len())
        .filter(|d| !other_b.contains(d) && !other_c.contains(d))
        .collect();
    let b_len = target_b.len();
    let ct_other_free: Vec<usize> = if is_lhs {
        let start = b_len + target_free.len();
        (start..start + other_free.len()).collect()
    } else {
        (b_len..b_len + other_free.len()).collect()
    };
    let ct_batch: Vec<usize> = (0..b_len).collect();
    let other_conj = maybe_conj(Arc::clone(other), provider)?;
    let raw = if ct_other_free.is_empty() && other_free.is_empty() && ct_batch.is_empty() && target_free.is_empty() {
        // Scalar cotangent times `other` (e.g. transpose of 1-D inner product).
        let ct_bcast = if other_shape.is_empty() {
            ct
        } else {
            let b_params = make_params(vec![
                ("shape", usizes_param(other_shape)),
                ("broadcast_dimensions", usizes_param(&[])),
            ]);
            provider.eval_primitive(lax::broadcast_in_dim_p(), &[ct], &b_params)?
        };
        provider.eval_primitive(
            lax::mul_p(),
            &[ct_bcast, other_conj],
            &JaxprParams::default(),
        )?
    } else {
        let new_dims: DotDimensionNumbers =
            ((ct_other_free, other_free), (ct_batch, other_b.to_vec()));
        let dot_params = make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
        provider.eval_primitive(
            lax::dot_general_p(),
            &[ct, other_conj],
            &dot_params,
        )?
    };

    // Output axes of `raw` are ordered: [target_b..., target_free..., target_c...].
    let mut produced_axes = Vec::with_capacity(target_shape.len());
    produced_axes.extend_from_slice(target_b);
    produced_axes.extend_from_slice(&target_free);
    produced_axes.extend_from_slice(target_c);
    let is_identity = produced_axes.iter().enumerate().all(|(i, &ax)| i == ax);
    if is_identity {
        return Ok(raw);
    }
    let mut perm = vec![0usize; produced_axes.len()];
    for (pos, &orig_axis) in produced_axes.iter().enumerate() {
        perm[orig_axis] = pos;
    }
    let t_params = make_params(vec![("permutation", usizes_param(&perm))]);
    provider.eval_primitive(lax::transpose_p(), &[raw], &t_params)
}

fn broadcast_unbatched_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let da = if i + a.len() >= rank {
            a[i + a.len() - rank]
        } else {
            1
        };
        let db = if i + b.len() >= rank {
            b[i + b.len() - rank]
        } else {
            1
        };
        if da != db && da != 1 && db != 1 {
            return Err(value_error(format!(
                "incompatible shapes for broadcasting: {a:?} and {b:?}"
            )));
        }
        out.push(da.max(db));
    }
    Ok(out)
}

fn align_batched_operand(
    parent: Option<&CoreIrValue>,
    val: CoreIrValue,
    mapped: bool,
    cur_shape: &[usize],
    target_shape: &[usize],
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if cur_shape == target_shape {
        return Ok(val);
    }
    let unbatched_rank = if mapped {
        cur_shape.len() - 1
    } else {
        cur_shape.len()
    };
    let target_rank = target_shape.len();
    let mut bdims = Vec::with_capacity(cur_shape.len());
    if mapped {
        bdims.push(0);
    }
    let offset = target_rank - unbatched_rank;
    for i in 0..unbatched_rank {
        bdims.push(offset + i);
    }
    let b_params = make_params(vec![
        ("shape", usizes_param(target_shape)),
        ("broadcast_dimensions", usizes_param(&bdims)),
    ]);
    batching::bind_batch_primitive_with_parent(
        parent,
        lax::broadcast_in_dim_p(),
        &[val],
        &b_params,
        provider,
    )
}

/// Register a fancy batcher for binary elementwise primitives that emits
/// explicit `lax::broadcast_in_dim_p` so both operands always share identical
/// shapes in the resulting Jaxpr and StableHLO MLIR (never relying on implicit
/// size-1 or 0-D scalar broadcasting).
fn align_unmapped_host_or_batch(
    parent: Option<&CoreIrValue>,
    val: CoreIrValue,
    mapped: bool,
    cur_shape: &[usize],
    target_shape: &[usize],
    allow_implicit_host_broadcast: bool,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if allow_implicit_host_broadcast
        && !mapped
        && let Some(host) = val.downcast_ref::<NdArrayValue>()
    {
        if cur_shape.is_empty() || cur_shape.len() == target_shape.len() {
            return Ok(val);
        }
        let mut padded = vec![1isize; target_shape.len() - cur_shape.len()];
        padded.extend(cur_shape.iter().map(|&d| d as isize));
        let reshaped = host
            .reshape(&padded)
            .map_err(|e| value_error(e.to_string()))?;
        return Ok(Arc::new(reshaped) as CoreIrValue);
    }
    align_batched_operand(parent, val, mapped, cur_shape, target_shape, provider)
}

fn register_explicit_broadcast_batcher(
    prim: &core::Primitive,
    allow_implicit_host_broadcast: bool,
) {
    let prim_ref = PrimitiveRef::from(prim);
    batching::register_fancy_batcher(
        prim,
        Arc::new(move |parent, axis_data, args, dims, params, provider| {
            if args.len() != 2 || dims.len() != 2 {
                return Err(value_error(
                    "binary broadcast batcher expects exactly 2 operands",
                ));
            }
            let x_mapped = !dims[0].is_not_mapped();
            let y_mapped = !dims[1].is_not_mapped();
            if !x_mapped && !y_mapped {
                let sx = provider.shape(&args[0])?;
                let sy = provider.shape(&args[1])?;
                let (x_aligned, y_aligned) = if sx == sy {
                    (Arc::clone(&args[0]), Arc::clone(&args[1]))
                } else {
                    let target = broadcast_unbatched_shapes(&sx, &sy)?;
                    (
                        align_unmapped_host_or_batch(
                            parent,
                            Arc::clone(&args[0]),
                            false,
                            &sx,
                            &target,
                            allow_implicit_host_broadcast,
                            provider,
                        )?,
                        align_unmapped_host_or_batch(
                            parent,
                            Arc::clone(&args[1]),
                            false,
                            &sy,
                            &target,
                            allow_implicit_host_broadcast,
                            provider,
                        )?,
                    )
                };
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    &prim_ref,
                    &[x_aligned, y_aligned],
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }

            let x = match dims[0] {
                BatchDim::Axis(ax) => provider.moveaxis(parent, Arc::clone(&args[0]), ax, 0)?,
                _ => Arc::clone(&args[0]),
            };
            let y = match dims[1] {
                BatchDim::Axis(ax) => provider.moveaxis(parent, Arc::clone(&args[1]), ax, 0)?,
                _ => Arc::clone(&args[1]),
            };
            let sx = provider.shape(&x)?;
            let sy = provider.shape(&y)?;
            let x_unbatched = if x_mapped { &sx[1..] } else { &sx[..] };
            let y_unbatched = if y_mapped { &sy[1..] } else { &sy[..] };
            let target_unbatched = broadcast_unbatched_shapes(x_unbatched, y_unbatched)?;
            let mut target = Vec::with_capacity(1 + target_unbatched.len());
            target.push(axis_data.size);
            target.extend(target_unbatched);

            let x_aligned = align_unmapped_host_or_batch(
                parent,
                x,
                x_mapped,
                &sx,
                &target,
                allow_implicit_host_broadcast,
                provider,
            )?;
            let y_aligned = align_unmapped_host_or_batch(
                parent,
                y,
                y_mapped,
                &sy,
                &target,
                allow_implicit_host_broadcast,
                provider,
            )?;
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                &prim_ref,
                &[x_aligned, y_aligned],
                params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );
}

fn register_standard_batching_rules() {
    register_explicit_broadcast_batcher(ad_util::add_jaxvals_p(), false);

    // Broadcasting binary primitives (keep concrete unmapped NdArrayValues compact
    // so StableHLO lowering emits broadcast_in_dim instead of materializing on host)
    for prim in [
        lax::add_p(),
        lax::sub_p(),
        lax::mul_p(),
        lax::div_p(),
        lax::pow_p(),
        lax::max_p(),
        lax::min_p(),
        lax::eq_p(),
        lax::ne_p(),
        lax::lt_p(),
        lax::le_p(),
        lax::gt_p(),
        lax::ge_p(),
        lax::and_p(),
        lax::or_p(),
        lax::xor_p(),
        lax::atan2_p(),
        lax::rem_p(),
    ] {
        register_explicit_broadcast_batcher(&prim.as_primitive().expect("binary prim"), true);
    }

    // Vectorized unary primitives
    for prim in [
        lax::neg_p(),
        lax::abs_p(),
        lax::relu_p(),
        lax::sign_p(),
        lax::exp_p(),
        lax::log_p(),
        lax::sin_p(),
        lax::cos_p(),
        lax::tanh_p(),
        lax::sqrt_p(),
        lax::square_p(),
    ] {
        batching::defvectorized(&prim.as_primitive().expect("unary prim"));
    }

    // reduce_sum / reduce_max / reduce_min / reduce_prod batching
    for prim in [
        lax::reduce_sum_p(),
        lax::reduce_max_p(),
        lax::reduce_min_p(),
        lax::reduce_prod_p(),
    ] {
        let prim_ref = prim.clone();
        batching::register_primitive_batcher(
            &prim.as_primitive().expect("reduce prim"),
            Arc::new(move |parent, vals, dims, params, provider| {
                let x = &vals[0];
                let BatchDim::Axis(bdim) = dims[0] else {
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        &prim_ref,
                        vals,
                        params,
                        provider,
                    )?;
                    return Ok((out, vec![BatchDim::NotMapped]));
                };
                let axes = read_usize_tuple_param(params, "axes")?;
                let shifted: Vec<usize> = axes
                    .iter()
                    .map(|&a| if a >= bdim { a + 1 } else { a })
                    .collect();
                let before = axes.iter().filter(|&&a| a < bdim).count();
                let out_bdim = bdim - before;
                let new_params = make_params(vec![("axes", usizes_param(&shifted))]);
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    &prim_ref,
                    &[Arc::clone(x)],
                    &new_params,
                    provider,
                )?;
                Ok((out, vec![BatchDim::Axis(out_bdim)]))
            }),
        );
    }

    // sort batching: sort along `dimension` of the unbatched lanes; inserting the batch dim at
    // the front shifts non-negative dimensions by one (negative dims count from the end).
    batching::register_primitive_batcher(
        &lax::sort_p().as_primitive().expect("sort"),
        Arc::new(move |parent, vals, dims, params, provider| {
            let mapped: Vec<Option<usize>> = dims.iter().map(|d| d.as_axis()).collect();
            let Some(front) = mapped.iter().flatten().next().copied() else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::sort_p(),
                    vals,
                    params,
                    provider,
                )?;
                let n = if lax::sort_p()
                    .as_primitive()
                    .expect("sort")
                    .multiple_results()
                {
                    batching::unpack_multi_values(&out)?.len()
                } else {
                    1
                };
                return Ok((out, vec![BatchDim::NotMapped; n]));
            };
            if mapped.iter().flatten().any(|axis| *axis != front) {
                return Err(value_error(
                    "sort batching requires every operand on the same batch axis",
                ));
            }
            let mut moved = Vec::with_capacity(vals.len());
            for (value, dim) in vals.iter().zip(dims.iter()) {
                moved.push(if dim.is_not_mapped() {
                    Arc::clone(value)
                } else {
                    batching::bdim_at_front(parent, Arc::clone(value), dim, 0, None, provider)?
                });
            }
            // Python broadcasts unmapped operands (e.g. a constant index vector) to the batched
            // prototype shape, deleting the batch dimension from the target dims.
            let prototype_shape = provider.shape(&moved[mapped
                .iter()
                .position(|axis| axis.is_some())
                .expect("at least one mapped operand")])?;
            let target_dims: Vec<usize> = (1..prototype_shape.len()).collect();
            for (value, dim) in moved.iter_mut().zip(dims.iter()) {
                if dim.is_not_mapped() {
                    *value = lax::broadcast_in_dim(value, &prototype_shape, &target_dims)?;
                }
            }
            let dimension = lax::param_int(params, "dimension")
                .map_err(CoreIrError::Source)?
                .and_then(|value| isize::try_from(value).ok())
                .unwrap_or(-1);
            let stable = params
                .read()
                .expect("params lock poisoned")
                .get("is_stable")
                .and_then(|value| {
                    (&**value as &dyn std::any::Any)
                        .downcast_ref::<bool>()
                        .copied()
                })
                .unwrap_or(true);
            let num_keys = lax::param_int(params, "num_keys")
                .map_err(CoreIrError::Source)?
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(1);
            let shifted = if dimension >= 0 {
                dimension + 1
            } else {
                dimension
            };
            let new_params = make_params(vec![
                (
                    "dimension",
                    Arc::new(num_bigint::BigInt::from(shifted)) as CoreIrValue,
                ),
                ("is_stable", Arc::new(stable) as CoreIrValue),
                (
                    "num_keys",
                    Arc::new(num_bigint::BigInt::from(num_keys)) as CoreIrValue,
                ),
            ]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::sort_p(),
                &moved,
                &new_params,
                provider,
            )?;
            let n = batching::unpack_multi_values(&out)?.len();
            Ok((out, vec![BatchDim::Axis(0); n]))
        }),
    );

    // select_n batching
    batching::register_primitive_batcher(
        &lax::select_p().as_primitive().expect("select_n"),
        Arc::new(|parent, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::select_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }
            let mut moved = Vec::with_capacity(vals.len());
            let mut batch_size = None;
            for (v, d) in vals.iter().zip(dims.iter()) {
                if let BatchDim::Axis(ax) = *d {
                    let vf = batching::bdim_at_front(parent, Arc::clone(v), &BatchDim::Axis(ax), 0, None, provider)?;
                    batch_size.get_or_insert(provider.shape(&vf)?[0]);
                    moved.push((vf, true));
                } else {
                    moved.push((Arc::clone(v), false));
                }
            }
            let b = batch_size.expect("at least one mapped operand");
            let mut target_unbatched = Vec::new();
            for (v, mapped) in &moved {
                let s = provider.shape(v)?;
                let u = if *mapped { &s[1..] } else { &s[..] };
                target_unbatched = broadcast_unbatched_shapes(&target_unbatched, u)?;
            }
            let mut target = Vec::with_capacity(1 + target_unbatched.len());
            target.push(b);
            target.extend(target_unbatched);
            let mut aligned = Vec::with_capacity(moved.len());
            for (v, mapped) in moved {
                let s = provider.shape(&v)?;
                aligned.push(align_batched_operand(parent, v, mapped, &s, &target, provider)?);
            }
            let out = batching::bind_batch_primitive_with_parent(parent, lax::select_p(), &aligned, params, provider)?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // clamp batching
    batching::register_primitive_batcher(
        &lax::clamp_p().as_primitive().expect("clamp"),
        Arc::new(|parent, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::clamp_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }
            let mut moved = Vec::with_capacity(vals.len());
            let mut batch_size = None;
            for (v, d) in vals.iter().zip(dims.iter()) {
                if let BatchDim::Axis(ax) = *d {
                    let vf = batching::bdim_at_front(parent, Arc::clone(v), &BatchDim::Axis(ax), 0, None, provider)?;
                    batch_size.get_or_insert(provider.shape(&vf)?[0]);
                    moved.push((vf, true));
                } else {
                    moved.push((Arc::clone(v), false));
                }
            }
            let b = batch_size.expect("at least one mapped operand");
            let mut target_unbatched = Vec::new();
            for (v, mapped) in &moved {
                let s = provider.shape(v)?;
                let u = if *mapped { &s[1..] } else { &s[..] };
                target_unbatched = broadcast_unbatched_shapes(&target_unbatched, u)?;
            }
            let mut target = Vec::with_capacity(1 + target_unbatched.len());
            target.push(b);
            target.extend(target_unbatched);
            let mut aligned = Vec::with_capacity(moved.len());
            for (v, mapped) in moved {
                let s = provider.shape(&v)?;
                aligned.push(align_batched_operand(parent, v, mapped, &s, &target, provider)?);
            }
            let out = batching::bind_batch_primitive_with_parent(parent, lax::clamp_p(), &aligned, params, provider)?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // concatenate batching
    batching::register_primitive_batcher(
        &lax::concatenate_p().as_primitive().expect("concatenate"),
        Arc::new(|parent, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::concatenate_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }
            let mut moved = Vec::with_capacity(vals.len());
            let mut batch_size = None;
            for (v, d) in vals.iter().zip(dims.iter()) {
                if let BatchDim::Axis(ax) = *d {
                    let vf = batching::bdim_at_front(parent, Arc::clone(v), &BatchDim::Axis(ax), 0, None, provider)?;
                    batch_size.get_or_insert(provider.shape(&vf)?[0]);
                    moved.push((vf, true));
                } else {
                    moved.push((Arc::clone(v), false));
                }
            }
            let b = batch_size.expect("at least one mapped operand");
            let mut aligned = Vec::with_capacity(moved.len());
            for (v, mapped) in moved {
                if mapped {
                    aligned.push(v);
                } else {
                    let s = provider.shape(&v)?;
                    let mut target = Vec::with_capacity(1 + s.len());
                    target.push(b);
                    target.extend(&s);
                    aligned.push(align_batched_operand(parent, v, false, &s, &target, provider)?);
                }
            }
            let dim = read_usize_param_or_zero(params, "dimension")?;
            let new_params = make_params(vec![("dimension", Arc::new(BigInt::from(dim + 1)) as CoreIrValue)]);
            let out = batching::bind_batch_primitive_with_parent(parent, lax::concatenate_p(), &aligned, &new_params, provider)?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // rev batching
    batching::register_primitive_batcher(
        &lax::rev_p().as_primitive().expect("rev"),
        Arc::new(|parent, vals, dims, params, provider| {
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(parent, lax::rev_p(), vals, params, provider)?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let rev_dims = read_usize_tuple_param(params, "dimensions")?;
            let shifted: Vec<usize> = rev_dims
                .iter()
                .map(|&d| if d >= bdim { d + 1 } else { d })
                .collect();
            let new_params = make_params(vec![("dimensions", usizes_param(&shifted))]);
            let out = batching::bind_batch_primitive_with_parent(parent, lax::rev_p(), vals, &new_params, provider)?;
            Ok((out, vec![BatchDim::Axis(bdim)]))
        }),
    );

    // broadcast_in_dim batching
    batching::register_primitive_batcher(
        &lax::broadcast_in_dim_p()
            .as_primitive()
            .expect("broadcast_in_dim"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::broadcast_in_dim_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let x_front = batching::bdim_at_front(parent, Arc::clone(x), &BatchDim::Axis(bdim), 0, None, provider)?;
            let x_shape = provider.shape(&x_front)?;
            let batch_size = x_shape[0];
            let mut shape = read_usize_tuple_param(params, "shape")?;
            let bdims = read_usize_tuple_param(params, "broadcast_dimensions")?;
            shape.insert(0, batch_size);
            let mut new_bdims = Vec::with_capacity(bdims.len() + 1);
            new_bdims.push(0);
            new_bdims.extend(bdims.into_iter().map(|d| d + 1));
            let new_params = make_params(vec![
                ("shape", usizes_param(&shape)),
                ("broadcast_dimensions", usizes_param(&new_bdims)),
            ]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::broadcast_in_dim_p(),
                &[x_front],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // reshape batching
    batching::register_primitive_batcher(
        &lax::reshape_p().as_primitive().expect("reshape"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::reshape_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let x_front = batching::bdim_at_front(parent, Arc::clone(x), &BatchDim::Axis(bdim), 0, None, provider)?;
            let x_shape = provider.shape(&x_front)?;
            let batch_size = x_shape[0];
            let mut new_sizes = read_usize_tuple_param(params, "new_sizes")?;
            new_sizes.insert(0, batch_size);
            let new_params = make_params(vec![("new_sizes", usizes_param(&new_sizes))]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::reshape_p(),
                &[x_front],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // transpose batching
    batching::register_primitive_batcher(
        &lax::transpose_p().as_primitive().expect("transpose"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::transpose_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let x_front = batching::bdim_at_front(parent, Arc::clone(x), &BatchDim::Axis(bdim), 0, None, provider)?;
            let perm = read_usize_tuple_param(params, "permutation")?;
            let mut new_perm = Vec::with_capacity(perm.len() + 1);
            new_perm.push(0);
            new_perm.extend(perm.into_iter().map(|p| p + 1));
            let new_params = make_params(vec![("permutation", usizes_param(&new_perm))]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::transpose_p(),
                &[x_front],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );

    // squeeze batching
    batching::register_primitive_batcher(
        &lax::squeeze_p().as_primitive().expect("squeeze"),
        Arc::new(|parent, vals, dims, params, provider| {
            let x = &vals[0];
            let BatchDim::Axis(bdim) = dims[0] else {
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    lax::squeeze_p(),
                    vals,
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            };
            let sq_dims = read_usize_tuple_param(params, "dimensions")?;
            let shifted: Vec<usize> = sq_dims
                .iter()
                .map(|&d| if d >= bdim { d + 1 } else { d })
                .collect();
            let before = sq_dims.iter().filter(|&&d| d < bdim).count();
            let new_params = make_params(vec![("dimensions", usizes_param(&shifted))]);
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                lax::squeeze_p(),
                &[Arc::clone(x)],
                &new_params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(bdim - before)]))
        }),
    );

    // dot_general batching
    batching::register_primitive_batcher(
        &lax::dot_general_p().as_primitive().expect("dot_general"),
        Arc::new(|parent, vals, dims, params, provider| {
            let lhs = &vals[0];
            let rhs = &vals[1];
            let ((lc, rc), (lb, rb)) =
                lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let shift = |axes: &[usize], b: usize| -> Vec<usize> {
                axes.iter().map(|&a| if a >= b { a + 1 } else { a }).collect()
            };
            match (&dims[0], &dims[1]) {
                (BatchDim::Axis(l_ax), BatchDim::Axis(r_ax)) => {
                    let mut new_lb = vec![*l_ax];
                    new_lb.extend(shift(&lb, *l_ax));
                    let mut new_rb = vec![*r_ax];
                    new_rb.extend(shift(&rb, *r_ax));
                    let new_dims: DotDimensionNumbers =
                        ((shift(&lc, *l_ax), shift(&rc, *r_ax)), (new_lb, new_rb));
                    let new_params =
                        make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        &[Arc::clone(lhs), Arc::clone(rhs)],
                        &new_params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::Axis(0)]))
                }
                (BatchDim::Axis(l_ax), BatchDim::NotMapped) => {
                    let new_lc = shift(&lc, *l_ax);
                    let new_lb = shift(&lb, *l_ax);
                    let lhs_rank = provider.shape(lhs)?.len();
                    let free_before = (0..lhs_rank)
                        .filter(|d| !new_lb.contains(d) && !new_lc.contains(d) && d < l_ax)
                        .count();
                    let out_bdim = new_lb.len() + free_before;
                    let new_dims: DotDimensionNumbers = ((new_lc, rc), (new_lb, rb));
                    let new_params =
                        make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        &[Arc::clone(lhs), Arc::clone(rhs)],
                        &new_params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::Axis(out_bdim)]))
                }
                (BatchDim::NotMapped, BatchDim::Axis(r_ax)) => {
                    let new_rc = shift(&rc, *r_ax);
                    let new_rb = shift(&rb, *r_ax);
                    let lhs_rank = provider.shape(lhs)?.len();
                    let lhs_free_len = lhs_rank - lb.len() - lc.len();
                    let rhs_rank = provider.shape(rhs)?.len();
                    let rhs_free_before = (0..rhs_rank)
                        .filter(|d| !new_rb.contains(d) && !new_rc.contains(d) && d < r_ax)
                        .count();
                    let out_bdim = lb.len() + lhs_free_len + rhs_free_before;
                    let new_dims: DotDimensionNumbers = ((lc, new_rc), (lb, new_rb));
                    let new_params =
                        make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        &[Arc::clone(lhs), Arc::clone(rhs)],
                        &new_params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::Axis(out_bdim)]))
                }
                _ => {
                    let out = batching::bind_batch_primitive_with_parent(
                        parent,
                        lax::dot_general_p(),
                        vals,
                        params,
                        provider,
                    )?;
                    Ok((out, vec![BatchDim::NotMapped]))
                }
            }
        }),
    );
}

// ---------------------------------------------------------------------------
// Small internal helpers
// ---------------------------------------------------------------------------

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
