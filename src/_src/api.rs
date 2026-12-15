//! Top-level user-facing transformations (`jit`, `grad`, `value_and_grad`,
//! `jvp`, `linearize`, `vjp`, `vmap`, `jacfwd`, `jacrev`, `hessian`,
//! `make_jaxpr`, `eval_shape`, `disable_jit`, `named_scope`, `clear_caches`)
//! from `jax._src.api`.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, RwLock, Weak};

use indexmap::IndexMap;

use super::ad_util;
use super::api_util;
use super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprEqn, JaxprError,
    JaxprEvalProvider, JaxprParams, JaxprTuple, ShapeDtypeStruct, ShapedArray, SourceError,
    SourceErrorClass, TraceTag, eval_jaxpr,
};
use super::dtypes::DTypeKind;
use super::interpreters::ad::{self, AdProvider, JVPTracer, LinearizeTracer, UndefinedPrimal};
use super::interpreters::batching::{
    AxisData, BatchDim, BatchProvider, BatchTracer, OutAxisDest, batch_subtrace, matchaxis,
};
use super::interpreters::partial_eval::{
    DynamicJaxprTracer, JaxprTracer, PartialEvalRuntime, PartialEvalValueProvider,
    trace_to_jaxpr_dynamic,
};
use super::linear_util::{AuxOutThunk, WrappedFun, wrap_init};
use super::source_info_util::NameStack;
use super::stages::{
    ArgInfo, Compiled, CompilerOptions, Lowered, LoweringBackend, Traced, make_args_info,
};
use super::tree_util::{PyTreeDef, PyTreeTuple, PyTreeValue, tracing_registry, tree_unflatten};

fn read_out_tree(thunk: &AuxOutThunk, context: &str) -> Result<PyTreeDef, SourceError> {
    let out_tree_val =
        thunk().map_err(|err| SourceError::new(SourceErrorClass::RuntimeError, err.to_string()))?;
    out_tree_val
        .downcast_ref::<PyTreeDef>()
        .cloned()
        .ok_or_else(|| SourceError::new(SourceErrorClass::RuntimeError, context))
}

/// Sentinel value from `jax._src.api.NotSpecified`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NotSpecified;

thread_local! {
    static JIT_DISABLED_FLAG: Cell<bool> = const { Cell::new(false) };
    static NAMED_SCOPE_STACK: RefCell<NameStack> = RefCell::new(NameStack::new());
}

/// RAII scope guard returned by [`disable_jit`] restoring the prior setting on drop.
#[derive(Debug)]
pub struct DisableJitGuard {
    prev: bool,
}

impl Drop for DisableJitGuard {
    fn drop(&mut self) {
        JIT_DISABLED_FLAG.with(|flag| flag.set(self.prev));
    }
}

/// Temporarily enable or disable JIT compilation on the current thread.
pub fn disable_jit(disable: bool) -> DisableJitGuard {
    let prev = JIT_DISABLED_FLAG.with(|flag| {
        let old = flag.get();
        flag.set(disable);
        old
    });
    DisableJitGuard { prev }
}

/// Query whether JIT is currently disabled by [`disable_jit`] on this thread.
pub fn is_jit_disabled() -> bool {
    JIT_DISABLED_FLAG.with(Cell::get)
}

/// RAII scope guard returned by [`named_scope`] restoring the prior name stack on drop.
#[derive(Debug)]
pub struct NamedScopeGuard {
    prev: NameStack,
}

impl Drop for NamedScopeGuard {
    fn drop(&mut self) {
        NAMED_SCOPE_STACK.with(|stack| {
            *stack.borrow_mut() = self.prev.clone();
        });
    }
}

/// Push `name` onto the thread-local name stack for the lifetime of the guard.
pub fn named_scope(name: impl Into<String>) -> NamedScopeGuard {
    let name = name.into();
    let prev = NAMED_SCOPE_STACK.with(|stack| {
        let mut borrowed = stack.borrow_mut();
        let old = borrowed.clone();
        *borrowed = old.extend(name);
        old
    });
    NamedScopeGuard { prev }
}

/// Read the current thread-local [`NameStack`] established by [`named_scope`].
pub fn current_named_scope_stack() -> NameStack {
    NAMED_SCOPE_STACK.with(|stack| stack.borrow().clone())
}

type CacheClearHook = Box<dyn Fn() -> bool + Send + Sync>;
static CACHE_CLEARERS: LazyLock<RwLock<Vec<CacheClearHook>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

/// Register a callback invoked by [`clear_caches`]. Returning `false` prunes the hook.
pub fn register_cache_clearer(hook: CacheClearHook) {
    let mut guard = CACHE_CLEARERS
        .write()
        .expect("CACHE_CLEARERS lock poisoned");
    guard.push(hook);
}

/// Source `clear_caches`: clear compilation and tracing caches registered in the process.
pub fn clear_caches() {
    let mut guard = CACHE_CLEARERS
        .write()
        .expect("CACHE_CLEARERS lock poisoned");
    guard.retain(|hook| hook());
}

/// Options controlling [`jit`] / [`JittedFunction`].
#[derive(Clone, Debug, Default)]
pub struct JitOptions {
    pub static_argnums: Vec<isize>,
    pub static_argnames: Vec<String>,
    pub donate_argnums: Vec<isize>,
    pub donate_argnames: Vec<String>,
    pub keep_unused: bool,
    pub inline: bool,
    pub compiler_options: Option<CompilerOptions>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct JitCacheKey {
    in_tree: PyTreeDef,
    aval_reprs: Vec<String>,
    static_ptrs: Vec<usize>,
}

/// Cached compiled callable created by [`jit`].
pub struct JittedFunction {
    fun: WrappedFun,
    options: JitOptions,
    backend: Arc<dyn LoweringBackend>,
    pe_provider: Arc<dyn PartialEvalValueProvider>,
    pe_runtime: Arc<dyn PartialEvalRuntime>,
    cache: Arc<RwLock<HashMap<JitCacheKey, Compiled>>>,
}

struct JitTraceSetup {
    key: JitCacheKey,
    partial_fun: WrappedFun,
    dyn_args: Vec<PyTreeValue>,
    in_tree: PyTreeDef,
    in_avals: Vec<AbstractValueRef>,
    rebased_donate: Vec<usize>,
}

impl JittedFunction {
    pub fn options(&self) -> &JitOptions {
        &self.options
    }

    pub fn clear_cache(&self) {
        let drained: Vec<Compiled> = {
            let mut guard = self.cache.write().expect("JittedFunction cache poisoned");
            guard.drain().map(|(_, compiled)| compiled).collect()
        };
        drop(drained);
    }

    pub fn cache_size(&self) -> usize {
        self.cache
            .read()
            .expect("JittedFunction cache poisoned")
            .len()
    }

    fn split_args_and_trace_setup(
        &self,
        args: &[PyTreeValue],
    ) -> Result<JitTraceSetup, SourceError> {
        let static_positions =
            api_util::ensure_inbounds(false, args.len(), &self.options.static_argnums)?;
        let donate_positions =
            api_util::ensure_inbounds(false, args.len(), &self.options.donate_argnums)?;
        let rebased_donate = api_util::rebase_donate_argnums(&donate_positions, &static_positions)?;

        let mut dyn_args = Vec::new();
        let mut dyn_argnums = Vec::new();
        let mut static_ptrs = Vec::with_capacity(static_positions.len());
        for (i, arg) in args.iter().enumerate() {
            if static_positions.contains(&i) {
                static_ptrs.push(Arc::as_ptr(arg) as *const () as usize);
            } else {
                dyn_args.push(Arc::clone(arg));
                dyn_argnums.push(i as isize);
            }
        }

        let (partial_fun, _dyn_extracted) = if static_positions.is_empty() {
            (self.fun.clone(), dyn_args.clone())
        } else {
            let raw_args = args.to_vec();
            api_util::argnums_partial(&self.fun, &dyn_argnums, &raw_args, None, false)?
        };

        let dyn_tuple: PyTreeValue = Arc::new(PyTreeTuple(dyn_args.clone()));
        let (in_flat, in_tree) = tracing_registry().flatten(&dyn_tuple, None)?;
        let mut in_avals = Vec::with_capacity(in_flat.len());
        let mut aval_reprs = Vec::with_capacity(in_flat.len());
        for leaf in &in_flat {
            let aval = self
                .pe_provider
                .typeof_val(leaf)
                .map_err(jaxpr_core_err_to_source)?;
            aval_reprs.push(aval.str_short(false, false)?);
            in_avals.push(aval);
        }

        let key = JitCacheKey {
            in_tree: in_tree.clone(),
            aval_reprs,
            static_ptrs,
        };
        Ok(JitTraceSetup {
            key,
            partial_fun,
            dyn_args,
            in_tree,
            in_avals,
            rebased_donate,
        })
    }

    pub fn trace(&self, args: &[PyTreeValue]) -> Result<Traced, SourceError> {
        let JitTraceSetup {
            partial_fun,
            in_tree,
            in_avals,
            rebased_donate,
            ..
        } = self.split_args_and_trace_setup(args)?;
        let (flat_fun, out_tree_thunk) =
            api_util::flatten_fun_nokwargs(&partial_fun, in_tree.clone());
        let (jaxpr_raw, out_avals, consts) = trace_to_jaxpr_dynamic(
            &flat_fun,
            &in_avals,
            None,
            false,
            false,
            self.pe_provider.as_ref(),
            self.pe_runtime.as_ref(),
        )
        .map_err(jaxpr_err_to_source)?;
        let jaxpr = jaxpr_raw
            .with_consts(consts.clone())
            .map_err(jaxpr_err_to_source)?;
        let out_tree = read_out_tree(
            &out_tree_thunk,
            "flatten_fun_nokwargs did not store PyTreeDef",
        )?;
        let args_info: Vec<ArgInfo> = make_args_info(&in_tree, &in_avals, &rebased_donate)?;
        let out_info = build_out_shape_info(&out_tree, &out_avals)?;
        let traced_consts = jaxpr
            .consts()
            .read()
            .expect("Jaxpr consts poisoned")
            .clone();
        Ok(Traced {
            jaxpr,
            consts: traced_consts,
            in_tree,
            out_tree,
            args_info,
            out_info,
        })
    }

    pub fn lower(&self, args: &[PyTreeValue]) -> Result<Lowered, SourceError> {
        self.trace(args)?.lower(self.backend.as_ref())
    }

    pub fn eval_shape(&self, args: &[PyTreeValue]) -> Result<PyTreeValue, SourceError> {
        Ok(self.trace(args)?.out_info)
    }

    pub fn call(&self, args: &[PyTreeValue]) -> Result<PyTreeValue, SourceError> {
        if is_jit_disabled() {
            let empty_kwargs = IndexMap::new();
            return self.fun.call_wrapped(args, &empty_kwargs);
        }
        let JitTraceSetup { key, dyn_args, .. } = self.split_args_and_trace_setup(args)?;
        let cached = {
            let guard = self.cache.read().expect("JittedFunction cache poisoned");
            guard.get(&key).cloned()
        };
        let compiled = if let Some(hit) = cached {
            hit
        } else {
            let traced = self.trace(args)?;
            let lowered = traced.lower(self.backend.as_ref())?;
            let compiled = lowered.compile(self.options.compiler_options.as_ref())?;
            let previous = {
                let mut guard = self.cache.write().expect("JittedFunction cache poisoned");
                guard.insert(key, compiled.clone())
            };
            drop(previous);
            compiled
        };
        compiled.call_args(&dyn_args)
    }
}

/// Source `jax.jit`: wrap `fun` with explicit compilation options and backend providers.
pub fn jit(
    fun: WrappedFun,
    options: JitOptions,
    backend: Arc<dyn LoweringBackend>,
    pe_provider: Arc<dyn PartialEvalValueProvider>,
    pe_runtime: Arc<dyn PartialEvalRuntime>,
) -> JittedFunction {
    let cache = Arc::new(RwLock::new(HashMap::new()));
    let weak_cache: Weak<RwLock<HashMap<JitCacheKey, Compiled>>> = Arc::downgrade(&cache);
    register_cache_clearer(Box::new(move || {
        let Some(strong) = weak_cache.upgrade() else {
            return false;
        };
        let drained: Vec<Compiled> = {
            let mut guard = strong.write().expect("JittedFunction cache poisoned");
            guard.drain().map(|(_, compiled)| compiled).collect()
        };
        drop(drained);
        true
    }));
    JittedFunction {
        fun,
        options,
        backend,
        pe_provider,
        pe_runtime,
        cache,
    }
}

fn jaxpr_core_err_to_source(err: CoreIrError) -> SourceError {
    match err {
        CoreIrError::Source(s) => s,
        other => SourceError::new(
            other
                .source_class()
                .unwrap_or(SourceErrorClass::RuntimeError),
            other.to_string(),
        ),
    }
}

fn jaxpr_err_to_source(err: JaxprError) -> SourceError {
    match err {
        JaxprError::Source(s) => s,
        JaxprError::Core(c) => jaxpr_core_err_to_source(c),
        other => SourceError::new(SourceErrorClass::RuntimeError, other.to_string()),
    }
}

fn build_out_shape_info(
    out_tree: &PyTreeDef,
    out_avals: &[AbstractValueRef],
) -> Result<PyTreeValue, SourceError> {
    let descriptors: Vec<PyTreeValue> = out_avals
        .iter()
        .map(|aval| {
            if let Some(shaped) = aval.downcast_ref::<ShapedArray>() {
                Arc::new(ShapeDtypeStruct::like(shaped)) as PyTreeValue
            } else {
                Arc::new(aval.clone()) as PyTreeValue
            }
        })
        .collect();
    out_tree.unflatten(descriptors)
}

/// Source `make_jaxpr`: trace `fun` into a closed `Jaxpr` (optionally returning output shapes).
pub fn make_jaxpr(
    fun: &WrappedFun,
    static_argnums: &[isize],
    args: &[PyTreeValue],
    return_shape: bool,
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<(Jaxpr, Option<PyTreeValue>), SourceError> {
    let static_positions = api_util::ensure_inbounds(false, args.len(), static_argnums)?;
    let mut dyn_args = Vec::new();
    let mut dyn_argnums = Vec::new();
    for (i, arg) in args.iter().enumerate() {
        if !static_positions.contains(&i) {
            dyn_args.push(Arc::clone(arg));
            dyn_argnums.push(i as isize);
        }
    }
    let partial_fun = if static_positions.is_empty() {
        fun.clone()
    } else {
        api_util::argnums_partial(fun, &dyn_argnums, args, None, false)?.0
    };
    let dyn_tuple: PyTreeValue = Arc::new(PyTreeTuple(dyn_args));
    let (in_flat, in_tree) = tracing_registry().flatten(&dyn_tuple, None)?;
    let mut in_avals = Vec::with_capacity(in_flat.len());
    for leaf in &in_flat {
        in_avals.push(
            provider
                .typeof_val(leaf)
                .map_err(jaxpr_core_err_to_source)?,
        );
    }
    let (flat_fun, out_tree_thunk) = api_util::flatten_fun_nokwargs(&partial_fun, in_tree);
    let (jaxpr_raw, out_avals, consts) =
        trace_to_jaxpr_dynamic(&flat_fun, &in_avals, None, false, false, provider, runtime)
            .map_err(jaxpr_err_to_source)?;
    let closed_jaxpr = jaxpr_raw.with_consts(consts).map_err(jaxpr_err_to_source)?;
    let out_shape = if return_shape {
        let out_tree = read_out_tree(
            &out_tree_thunk,
            "make_jaxpr expected PyTreeDef output structure",
        )?;
        Some(build_out_shape_info(&out_tree, &out_avals)?)
    } else {
        None
    };
    Ok((closed_jaxpr, out_shape))
}

/// Source `eval_shape`: evaluate output [`ShapeDtypeStruct`] PyTree without running FLOPs.
pub fn eval_shape(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    provider: &dyn PartialEvalValueProvider,
    runtime: &dyn PartialEvalRuntime,
) -> Result<PyTreeValue, SourceError> {
    let (_jaxpr, out_shape) = make_jaxpr(fun, &[], args, true, provider, runtime)?;
    out_shape.ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::RuntimeError,
            "eval_shape did not produce output shape descriptor",
        )
    })
}

/// Inspect flat values for an ambient outer trace (`DynamicJaxprTrace`, `JVPTrace`, `LinearizeTrace`,
/// `JaxprTracer`, `BatchTracer`) so nested transforms compose through parent traces.
pub fn detect_parent_trace(values: &[CoreIrValue]) -> Option<CoreIrValue> {
    for val in values {
        let any_ref: &dyn Any = &**val;
        if let Some(t) = any_ref.downcast_ref::<DynamicJaxprTracer>() {
            return Some(Arc::new(t.trace().clone()));
        }
        if let Some(t) = any_ref.downcast_ref::<JVPTracer>() {
            return Some(Arc::new(t.trace().clone()));
        }
        if let Some(t) = any_ref.downcast_ref::<LinearizeTracer>() {
            return Some(Arc::new(t.trace().clone()));
        }
        if let Some(t) = any_ref.downcast_ref::<JaxprTracer>() {
            return Some(Arc::new(t.trace().clone()));
        }
        if let Some(t) = any_ref.downcast_ref::<BatchTracer>() {
            return Some(Arc::new(t.trace().clone()));
        }
    }
    None
}

struct AdEvalBridge<'a> {
    provider: &'a dyn AdProvider,
}

impl JaxprEvalProvider for AdEvalBridge<'_> {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &super::source_info_util::SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let parent = detect_parent_trace(args);
        let prim = eqn.primitive();
        let out = ad::bind_primitive_with_parent(
            parent.as_ref(),
            &prim,
            args,
            &bind_params,
            self.provider,
        )?;
        if prim.multiple_results() {
            if let Some(tuple) = out.downcast_ref::<JaxprTuple>() {
                Ok(EvalOutput::Multiple(tuple.items().to_vec()))
            } else {
                Ok(EvalOutput::Single(out))
            }
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

fn split_has_aux_wrapper(
    fun: &WrappedFun,
    has_aux: bool,
) -> (WrappedFun, Arc<Mutex<Option<PyTreeValue>>>) {
    let aux_slot: Arc<Mutex<Option<PyTreeValue>>> = Arc::new(Mutex::new(None));
    if !has_aux {
        return (fun.clone(), aux_slot);
    }
    let inner = fun.clone();
    let aux_ref = Arc::clone(&aux_slot);
    let wrapped = wrap_init(
        format!("{}_aux", fun.name()),
        Arc::new(move |args, kwargs| {
            let res = inner.call_wrapped(args, kwargs)?;
            let pair = if let Some(t) = res.downcast_ref::<JaxprTuple>() {
                t.items().to_vec()
            } else if let Some(t) = res.downcast_ref::<PyTreeTuple>() {
                t.0.clone()
            } else if let Some(v) = res.downcast_ref::<Vec<CoreIrValue>>() {
                v.clone()
            } else {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    "has_aux=true requires function to return a 2-tuple (output, aux)",
                ));
            };
            if pair.len() != 2 {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("has_aux=true expected 2-tuple, got {} elements", pair.len()),
                ));
            }
            let previous = {
                let mut guard = aux_ref.lock().expect("aux slot poisoned");
                guard.replace(Arc::clone(&pair[1]))
            };
            drop(previous);
            Ok(Arc::clone(&pair[0]))
        }),
        None,
        fun.debug_info().clone(),
    );
    (wrapped, aux_slot)
}

/// Source `jax.jvp`: compute forward-mode primal output and directional derivative.
pub fn jvp(
    fun: &WrappedFun,
    primals: &[PyTreeValue],
    tangents: &[PyTreeValue],
    has_aux: bool,
    ad_provider: &dyn AdProvider,
) -> Result<(PyTreeValue, PyTreeValue, Option<PyTreeValue>), SourceError> {
    if primals.len() != tangents.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "jvp primals length {} does not match tangents length {}",
                primals.len(),
                tangents.len()
            ),
        ));
    }
    let reg = tracing_registry();
    let primals_tuple: PyTreeValue = Arc::new(PyTreeTuple(primals.to_vec()));
    let tangents_tuple: PyTreeValue = Arc::new(PyTreeTuple(tangents.to_vec()));
    let (primals_flat, in_tree) = reg.flatten(&primals_tuple, None)?;
    let (tangents_flat, tangents_tree) = reg.flatten(&tangents_tuple, None)?;
    if in_tree != tangents_tree {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "jvp primal and tangent structures do not match",
        ));
    }

    let (base_fun, aux_slot) = split_has_aux_wrapper(fun, has_aux);
    let (flat_fun, out_tree_thunk) = api_util::flatten_fun_nokwargs(&base_fun, in_tree);
    let parent = detect_parent_trace(&primals_flat);
    let empty_kwargs = IndexMap::new();
    let instantiate = vec![true; primals_flat.len()];

    let (out_primals, out_tangents) = ad::jvp(
        |_jvp_trace, tracers_in| {
            let res = flat_fun
                .call_wrapped(tracers_in, &empty_kwargs)
                .map_err(CoreIrError::Source)?;
            if let Some(t) = res.downcast_ref::<JaxprTuple>() {
                Ok(t.items().to_vec())
            } else if let Some(v) = res.downcast_ref::<Vec<CoreIrValue>>() {
                Ok(v.clone())
            } else {
                Ok(vec![res])
            }
        },
        parent.as_ref(),
        &primals_flat,
        &tangents_flat,
        &instantiate,
        ad_provider,
    )
    .map_err(jaxpr_core_err_to_source)?;

    let out_tree = read_out_tree(&out_tree_thunk, "jvp flatten_fun did not produce PyTreeDef")?;
    let primal_out = tree_unflatten(&out_tree, out_primals)?;
    let tangent_out = tree_unflatten(&out_tree, out_tangents)?;
    let aux = aux_slot.lock().expect("aux slot poisoned").take();
    Ok((primal_out, tangent_out, aux))
}

/// Linearized tangent evaluator closure returned by [`linearize`].
pub type LinearizeFn =
    Box<dyn Fn(&[PyTreeValue]) -> Result<PyTreeValue, SourceError> + Send + Sync>;

/// Reverse-mode pullback closure returned by [`vjp`].
pub type VjpPullbackFn =
    Box<dyn Fn(PyTreeValue) -> Result<Vec<PyTreeValue>, SourceError> + Send + Sync>;

struct LinearizedArtifacts {
    primal_out: PyTreeValue,
    tangent_jaxpr: Jaxpr,
    residuals: Vec<CoreIrValue>,
    in_tree: PyTreeDef,
    out_tree: PyTreeDef,
    nzs_out: Vec<bool>,
    out_avals: Vec<AbstractValueRef>,
    aux: Option<PyTreeValue>,
}

fn prepare_linearize(
    fun: &WrappedFun,
    primals: &[PyTreeValue],
    has_aux: bool,
    provider: &dyn AdProvider,
) -> Result<LinearizedArtifacts, SourceError> {
    let reg = tracing_registry();
    let primals_tuple: PyTreeValue = Arc::new(PyTreeTuple(primals.to_vec()));
    let (primals_flat, in_tree) = reg.flatten(&primals_tuple, None)?;
    let mut in_avals = Vec::with_capacity(primals_flat.len());
    for leaf in &primals_flat {
        in_avals.push(ad::typeof_core(provider, leaf).map_err(jaxpr_core_err_to_source)?);
    }

    let (base_fun, aux_slot) = split_has_aux_wrapper(fun, has_aux);
    let (flat_fun, out_tree_thunk) = api_util::flatten_fun_nokwargs(&base_fun, in_tree.clone());
    let (jaxpr, out_avals, jaxpr_consts) =
        trace_to_jaxpr_dynamic(&flat_fun, &in_avals, None, false, false, provider, provider)
            .map_err(jaxpr_err_to_source)?;
    let closed_jaxpr = jaxpr
        .with_consts(jaxpr_consts.clone())
        .map_err(jaxpr_err_to_source)?;
    let out_tree = read_out_tree(
        &out_tree_thunk,
        "prepare_linearize missing output PyTreeDef",
    )?;

    let nonzeros = vec![true; primals_flat.len()];
    let lin = ad::linearize_jaxpr(
        &closed_jaxpr,
        &nonzeros,
        &vec![false; out_avals.len()],
        &[true],
        false,
        provider,
    )
    .map_err(jaxpr_err_to_source)?;

    let fwd_consts = lin
        .fwd_jaxpr
        .consts()
        .read()
        .expect("fwd_jaxpr consts poisoned")
        .clone();
    let mut eval_bridge = AdEvalBridge { provider };
    let fwd_outs = eval_jaxpr(
        &lin.fwd_jaxpr,
        &fwd_consts,
        &primals_flat,
        false,
        &mut eval_bridge,
    )
    .map_err(jaxpr_err_to_source)?;
    let mut all_fwd_args = Vec::with_capacity(jaxpr_consts.len() + primals_flat.len());
    all_fwd_args.extend(jaxpr_consts);
    all_fwd_args.extend(primals_flat);
    let num_out = out_avals.len();
    if fwd_outs.len() < num_out {
        return Err(SourceError::new(
            SourceErrorClass::RuntimeError,
            "fwd_jaxpr returned fewer outputs than out_avals",
        ));
    }
    let out_primals_flat = fwd_outs[..num_out].to_vec();
    let kept_res = &fwd_outs[num_out..];
    let mut kept_iter = kept_res.iter().cloned();
    let mut residuals = Vec::with_capacity(lin.fwds.len());
    for f in &lin.fwds {
        match f {
            None => residuals.push(kept_iter.next().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::RuntimeError,
                    "linearize residual mismatch (too few)",
                )
            })?),
            Some(idx) => residuals.push(Arc::clone(&all_fwd_args[*idx])),
        }
    }
    if kept_iter.next().is_some() {
        residuals.extend(kept_iter);
    }

    let primal_out = tree_unflatten(&out_tree, out_primals_flat)?;
    let aux = aux_slot.lock().expect("aux slot poisoned").take();
    Ok(LinearizedArtifacts {
        primal_out,
        tangent_jaxpr: lin.tangent_jaxpr,
        residuals,
        in_tree,
        out_tree,
        nzs_out: lin.out_nonzeros,
        out_avals,
        aux,
    })
}

/// Source `jax.linearize`: evaluate primals and stage a linear tangent callable `f_lin`.
pub fn linearize(
    fun: &WrappedFun,
    primals: &[PyTreeValue],
    has_aux: bool,
    ad_provider: Arc<dyn AdProvider>,
) -> Result<(PyTreeValue, LinearizeFn, Option<PyTreeValue>), SourceError> {
    let art = prepare_linearize(fun, primals, has_aux, ad_provider.as_ref())?;
    let expected_in_tree = art.in_tree;
    let out_tree = art.out_tree;
    let nzs_out = art.nzs_out;
    let out_avals = art.out_avals;
    let tangent_jaxpr = art.tangent_jaxpr;
    let residuals = art.residuals;

    let f_lin: LinearizeFn = Box::new(move |tangents: &[PyTreeValue]| {
        let reg = tracing_registry();
        let tup: PyTreeValue = Arc::new(PyTreeTuple(tangents.to_vec()));
        let (tangents_flat, td) = reg.flatten(&tup, None)?;
        if td != expected_in_tree {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "linearize tangent PyTree structure does not match primal input tree",
            ));
        }
        let mut all_in = Vec::with_capacity(residuals.len() + tangents_flat.len());
        all_in.extend(residuals.iter().cloned());
        all_in.extend(tangents_flat);

        let mut bridge = AdEvalBridge {
            provider: ad_provider.as_ref(),
        };
        let nz_outs = eval_jaxpr(&tangent_jaxpr, &[], &all_in, false, &mut bridge)
            .map_err(jaxpr_err_to_source)?;
        let mut nz_iter = nz_outs.into_iter();
        let mut full_tangents = Vec::with_capacity(nzs_out.len());
        for (nz, aval) in nzs_out.iter().zip(out_avals.iter()) {
            if *nz {
                full_tangents.push(nz_iter.next().ok_or_else(|| {
                    SourceError::new(
                        SourceErrorClass::RuntimeError,
                        "tangent_jaxpr output count mismatch",
                    )
                })?);
            } else {
                full_tangents.push(
                    ad_util::zeros_like_aval(aval, ad_provider.as_ref())
                        .map_err(jaxpr_core_err_to_source)?,
                );
            }
        }
        tree_unflatten(&out_tree, full_tangents)
    });

    Ok((art.primal_out, f_lin, art.aux))
}

/// Source `jax.vjp`: compute primal output and a reverse-mode pullback closure.
pub fn vjp(
    fun: &WrappedFun,
    primals: &[PyTreeValue],
    has_aux: bool,
    ad_provider: Arc<dyn AdProvider>,
) -> Result<(PyTreeValue, VjpPullbackFn, Option<PyTreeValue>), SourceError> {
    let art = prepare_linearize(fun, primals, has_aux, ad_provider.as_ref())?;
    let in_tree = art.in_tree;
    let out_tree = art.out_tree;
    let nzs_out = art.nzs_out;
    let tangent_jaxpr = art.tangent_jaxpr;
    let residuals = art.residuals;
    let res_len = residuals.len();

    let invars = tangent_jaxpr
        .invars()
        .read()
        .expect("tangent_jaxpr invars poisoned")
        .clone();
    if invars.len() < res_len {
        return Err(SourceError::new(
            SourceErrorClass::RuntimeError,
            "tangent_jaxpr has fewer invars than residuals",
        ));
    }
    let undef_avals: Vec<AbstractValueRef> = invars[res_len..].iter().map(|v| v.aval()).collect();

    let vjp_fun: VjpPullbackFn = Box::new(move |ct_out: PyTreeValue| {
        let reg = tracing_registry();
        let (ct_flat, ct_tree) = reg.flatten(&ct_out, None)?;
        if ct_tree != out_tree {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "vjp cotangent PyTree structure does not match primal output tree",
            ));
        }
        let nz_cts: Vec<CoreIrValue> = ct_flat
            .into_iter()
            .zip(nzs_out.iter())
            .filter_map(|(ct, &nz)| nz.then_some(ct))
            .collect();

        let mut primals_in = Vec::with_capacity(res_len + undef_avals.len());
        primals_in.extend(residuals.iter().cloned());
        for aval in &undef_avals {
            primals_in.push(Arc::new(UndefinedPrimal::new(aval.clone())) as CoreIrValue);
        }

        let (all_in_cts, _logs) = ad::backward_pass(
            &tangent_jaxpr,
            false,
            &[],
            &primals_in,
            &nz_cts,
            ad_provider.as_ref(),
        )
        .map_err(jaxpr_err_to_source)?;

        let arg_cts = &all_in_cts[res_len..];
        let mut materialized = Vec::with_capacity(arg_cts.len());
        for (ct, aval) in arg_cts.iter().zip(undef_avals.iter()) {
            if ad::is_zero(ct) || ad::is_symbolic_zero(ct) {
                materialized.push(
                    ad_util::zeros_like_aval(aval, ad_provider.as_ref())
                        .map_err(jaxpr_core_err_to_source)?,
                );
            } else {
                materialized.push(Arc::clone(ct));
            }
        }
        let unflat = tree_unflatten(&in_tree, materialized)?;
        if let Some(tup) = unflat.downcast_ref::<PyTreeTuple>() {
            Ok(tup.0.clone())
        } else if let Some(tup) = unflat.downcast_ref::<JaxprTuple>() {
            Ok(tup.items().to_vec())
        } else if let Some(vec) = unflat.downcast_ref::<Vec<PyTreeValue>>() {
            Ok(vec.clone())
        } else {
            Ok(vec![unflat])
        }
    });

    Ok((art.primal_out, vjp_fun, art.aux))
}

/// Callback interface extending [`AdProvider`] with unit cotangent, standard basis,
/// and vector-stacking support for [`grad`], [`jacfwd`], [`jacrev`], and [`hessian`].
pub trait ApiDiffProvider: AdProvider {
    fn ones_like(&self, aval: &AbstractValueRef) -> Result<CoreIrValue, SourceError> {
        if let Some(shaped) = aval.downcast_ref::<ShapedArray>() {
            if shaped.ndim() == 0 {
                return match shaped.dtype().kind() {
                    DTypeKind::RealFloating if shaped.dtype() == super::dtypes::DType::Float32 => {
                        Ok(Arc::new(1.0_f32))
                    }
                    DTypeKind::RealFloating => Ok(Arc::new(1.0_f64)),
                    _ => Err(SourceError::new(
                        SourceErrorClass::NotImplementedError,
                        "ApiDiffProvider::ones_like requires concrete provider for non-float dtype",
                    )),
                };
            }
        } else if let Ok(repr) = aval.source_repr() {
            if repr == "f64[]" {
                return Ok(Arc::new(1.0_f64));
            }
            if repr == "f32[]" {
                return Ok(Arc::new(1.0_f32));
            }
        }
        Err(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "ApiDiffProvider::ones_like requires an array-capable provider for non-scalar shapes",
        ))
    }

    fn standard_basis(
        &self,
        _leaves: &[CoreIrValue],
    ) -> Result<Option<Vec<Vec<CoreIrValue>>>, SourceError> {
        Ok(None)
    }

    fn stack_vectors(&self, vectors: Vec<CoreIrValue>) -> Result<CoreIrValue, SourceError> {
        Ok(Arc::new(vectors))
    }
}

fn build_standard_basis(
    provider: &Arc<dyn ApiDiffProvider>,
    leaves: &[CoreIrValue],
) -> Result<Vec<Vec<CoreIrValue>>, SourceError> {
    if let Some(custom) = provider.standard_basis(leaves)? {
        return Ok(custom);
    }
    let ad_prov: &dyn AdProvider = provider.as_ref();
    let ad_util_prov: &dyn ad_util::AdUtilProvider = provider.as_ref();
    let mut avals = Vec::with_capacity(leaves.len());
    let mut zeros = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let aval = ad::typeof_core(ad_prov, leaf).map_err(jaxpr_core_err_to_source)?;
        zeros
            .push(ad_util::zeros_like_aval(&aval, ad_util_prov).map_err(jaxpr_core_err_to_source)?);
        avals.push(aval);
    }
    let mut basis = Vec::with_capacity(leaves.len());
    for (i, aval) in avals.iter().enumerate() {
        let mut vec_i = zeros.clone();
        vec_i[i] = provider.ones_like(aval)?;
        basis.push(vec_i);
    }
    Ok(basis)
}

/// Configuration options for [`grad`] and [`value_and_grad`].
#[derive(Clone, Debug)]
pub struct GradOptions {
    pub argnums: Vec<isize>,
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

fn check_grad_input_dtype(
    aval: &AbstractValueRef,
    options: &GradOptions,
) -> Result<(), SourceError> {
    if let Some(shaped) = aval.downcast_ref::<ShapedArray>() {
        match shaped.dtype().kind() {
            DTypeKind::RealFloating => {
                if options.holomorphic {
                    return Err(SourceError::new(
                        SourceErrorClass::ValueError,
                        "grad with holomorphic=True requires complex-valued inputs",
                    ));
                }
            }
            DTypeKind::ComplexFloating => {}
            _ => {
                if !options.allow_int {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!(
                            "grad requires real- or complex-valued inputs (input dtype {}); pass allow_int=true to allow integer differentiation",
                            shaped.dtype().name()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_scalar_grad_output(aval: &AbstractValueRef) -> Result<(), SourceError> {
    if let Some(shaped) = aval.downcast_ref::<ShapedArray>()
        && !shaped.shape().is_empty()
    {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Gradient only defined for scalar-output functions. Output had shape: {:?}.",
                shaped.shape()
            ),
        ));
    }
    Ok(())
}

/// Source `jax.value_and_grad`: evaluate primal value (plus optional `aux`) and gradients w.r.t.
/// `options.argnums`.
pub fn value_and_grad(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    options: &GradOptions,
    provider: Arc<dyn ApiDiffProvider>,
) -> Result<(PyTreeValue, Vec<PyTreeValue>, Option<PyTreeValue>), SourceError> {
    let resolved_argnums = api_util::ensure_inbounds(false, args.len(), &options.argnums)?;
    if resolved_argnums.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "grad requires at least one argnum",
        ));
    }

    let mut diff_args = Vec::with_capacity(resolved_argnums.len());
    let reg = tracing_registry();
    for &idx in &resolved_argnums {
        let arg = Arc::clone(&args[idx]);
        let (leaves, _) = reg.flatten(&arg, None)?;
        for leaf in &leaves {
            let aval =
                ad::typeof_core(provider.as_ref(), leaf).map_err(jaxpr_core_err_to_source)?;
            check_grad_input_dtype(&aval, options)?;
        }
        diff_args.push(arg);
    }

    let argnums_isize: Vec<isize> = resolved_argnums.iter().map(|&i| i as isize).collect();
    let partial_fun = if resolved_argnums.len() == args.len()
        && resolved_argnums
            .iter()
            .enumerate()
            .all(|(i, &idx)| i == idx)
    {
        fun.clone()
    } else {
        api_util::argnums_partial(fun, &argnums_isize, args, None, false)?.0
    };

    let ad_prov: Arc<dyn AdProvider> = provider.clone();
    let (primal_out, pullback, aux) = vjp(&partial_fun, &diff_args, options.has_aux, ad_prov)?;

    let (out_leaves, out_tree) = reg.flatten(&primal_out, None)?;
    if out_leaves.len() != 1 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Gradient only defined for scalar-output functions. Output had {} leaves.",
                out_leaves.len()
            ),
        ));
    }
    let out_aval =
        ad::typeof_core(provider.as_ref(), &out_leaves[0]).map_err(jaxpr_core_err_to_source)?;
    check_scalar_grad_output(&out_aval)?;

    let unit_ct = provider.ones_like(&out_aval)?;
    let ct_tree = out_tree.unflatten(vec![unit_ct])?;
    let grads = pullback(ct_tree)?;
    Ok((primal_out, grads, aux))
}

/// Source `jax.grad`: return gradients of `fun` at `args` w.r.t. `options.argnums`.
pub fn grad(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    options: &GradOptions,
    provider: Arc<dyn ApiDiffProvider>,
) -> Result<(Vec<PyTreeValue>, Option<PyTreeValue>), SourceError> {
    let (_val, grads, aux) = value_and_grad(fun, args, options, provider)?;
    Ok((grads, aux))
}

/// Source `jax.jacfwd`: compute forward-mode Jacobian over basis tangents of selected `argnums`.
pub fn jacfwd(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    argnums: &[isize],
    provider: Arc<dyn ApiDiffProvider>,
) -> Result<Vec<CoreIrValue>, SourceError> {
    let resolved = api_util::ensure_inbounds(false, args.len(), argnums)?;
    let reg = tracing_registry();
    let mut jacobians = Vec::with_capacity(resolved.len());
    for idx in resolved {
        let target_arg = &args[idx];
        let (leaves, in_tree) = reg.flatten(target_arg, None)?;
        let basis = build_standard_basis(&provider, &leaves)?;
        let argnums_isize = [idx as isize];
        let partial_fun = if args.len() == 1 && idx == 0 {
            fun.clone()
        } else {
            api_util::argnums_partial(fun, &argnums_isize, args, None, false)?.0
        };
        let mut jvp_cols = Vec::with_capacity(basis.len());
        for tang_leaves in basis {
            let tang_tree = tree_unflatten(&in_tree, tang_leaves)?;
            let (_out, tangent_out, _) = jvp(
                &partial_fun,
                std::slice::from_ref(target_arg),
                &[tang_tree],
                false,
                provider.as_ref(),
            )?;
            jvp_cols.push(tangent_out);
        }
        jacobians.push(provider.stack_vectors(jvp_cols)?);
    }
    Ok(jacobians)
}

/// Source `jax.jacrev`: compute reverse-mode Jacobian over basis cotangents of the output.
pub fn jacrev(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    argnums: &[isize],
    provider: Arc<dyn ApiDiffProvider>,
) -> Result<Vec<CoreIrValue>, SourceError> {
    let resolved = api_util::ensure_inbounds(false, args.len(), argnums)?;
    let reg = tracing_registry();
    let mut diff_args = Vec::with_capacity(resolved.len());
    for &idx in &resolved {
        diff_args.push(Arc::clone(&args[idx]));
    }
    let argnums_isize: Vec<isize> = resolved.iter().map(|&i| i as isize).collect();
    let partial_fun =
        if resolved.len() == args.len() && resolved.iter().enumerate().all(|(i, &idx)| i == idx) {
            fun.clone()
        } else {
            api_util::argnums_partial(fun, &argnums_isize, args, None, false)?.0
        };
    let ad_prov: Arc<dyn AdProvider> = provider.clone();
    let (primal_out, pullback, _) = vjp(&partial_fun, &diff_args, false, ad_prov)?;
    let (out_leaves, out_tree) = reg.flatten(&primal_out, None)?;
    let out_basis = build_standard_basis(&provider, &out_leaves)?;

    let mut per_arg_rows: Vec<Vec<CoreIrValue>> =
        vec![Vec::with_capacity(out_basis.len()); resolved.len()];
    for ct_leaves in out_basis {
        let ct_tree = out_tree.unflatten(ct_leaves)?;
        let cts = pullback(ct_tree)?;
        for (i, ct) in cts.into_iter().enumerate() {
            per_arg_rows[i].push(ct);
        }
    }
    let mut stacked = Vec::with_capacity(per_arg_rows.len());
    for rows in per_arg_rows {
        stacked.push(provider.stack_vectors(rows)?);
    }
    Ok(stacked)
}

/// Source `jax.jacobian`: alias of [`jacrev`].
pub fn jacobian(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    argnums: &[isize],
    provider: Arc<dyn ApiDiffProvider>,
) -> Result<Vec<CoreIrValue>, SourceError> {
    jacrev(fun, args, argnums, provider)
}

/// Source `jax.hessian`: forward-over-reverse Hessian of scalar function `fun`.
pub fn hessian(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    argnums: &[isize],
    provider: Arc<dyn ApiDiffProvider>,
) -> Result<Vec<CoreIrValue>, SourceError> {
    let grad_fun_inner = fun.clone();
    let prov_inner = Arc::clone(&provider);
    let argnums_owned = argnums.to_vec();
    let grad_wrapped = wrap_init(
        format!("grad_{}", fun.name()),
        Arc::new(move |call_args, _kwargs| {
            let (grads, _) = grad(
                &grad_fun_inner,
                call_args,
                &GradOptions {
                    argnums: argnums_owned.clone(),
                    ..Default::default()
                },
                Arc::clone(&prov_inner),
            )?;
            if grads.len() == 1 {
                Ok(Arc::clone(&grads[0]))
            } else {
                Ok(Arc::new(PyTreeTuple(grads)))
            }
        }),
        None,
        fun.debug_info().with_unknown_names(),
    );
    jacfwd(&grad_wrapped, args, argnums, provider)
}

/// Source `jax.linear_transpose`: transpose linear `fun` around `primals` at output cotangent `ct_out`.
pub fn linear_transpose(
    fun: &WrappedFun,
    primals: &[PyTreeValue],
    ct_out: PyTreeValue,
    ad_provider: &dyn AdProvider,
) -> Result<Vec<PyTreeValue>, SourceError> {
    let reg = tracing_registry();
    let primals_tuple: PyTreeValue = Arc::new(PyTreeTuple(primals.to_vec()));
    let (primals_flat, in_tree) = reg.flatten(&primals_tuple, None)?;
    let mut in_avals = Vec::with_capacity(primals_flat.len());
    for leaf in &primals_flat {
        in_avals.push(ad::typeof_core(ad_provider, leaf).map_err(jaxpr_core_err_to_source)?);
    }

    let (flat_fun, _out_tree_thunk) = api_util::flatten_fun_nokwargs(fun, in_tree.clone());
    let (jaxpr, _out_avals, consts) = trace_to_jaxpr_dynamic(
        &flat_fun,
        &in_avals,
        None,
        false,
        false,
        ad_provider,
        ad_provider,
    )
    .map_err(jaxpr_err_to_source)?;

    let (ct_flat, _) = reg.flatten(&ct_out, None)?;
    let undef_primals: Vec<CoreIrValue> = in_avals
        .iter()
        .cloned()
        .map(|aval| Arc::new(UndefinedPrimal::new(aval)) as CoreIrValue)
        .collect();
    let (cts_in, _) = ad::backward_pass(
        &jaxpr,
        false,
        &consts,
        &undef_primals,
        &ct_flat,
        ad_provider,
    )
    .map_err(jaxpr_err_to_source)?;
    let unflat = tree_unflatten(&in_tree, cts_in)?;
    if let Some(tup) = unflat.downcast_ref::<PyTreeTuple>() {
        Ok(tup.0.clone())
    } else {
        Ok(vec![unflat])
    }
}

/// Source `jax.vmap`: vectorize `fun` over mapped input axes and align mapped output axes.
pub fn vmap(
    fun: &WrappedFun,
    args: &[PyTreeValue],
    in_axes: &[Option<isize>],
    out_axes: &[Option<isize>],
    axis_name: Option<String>,
    axis_size: Option<usize>,
    batch_provider: &dyn BatchProvider,
) -> Result<PyTreeValue, SourceError> {
    if in_axes.len() != args.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "vmap in_axes length {} must match args length {}",
                in_axes.len(),
                args.len()
            ),
        ));
    }

    let reg = tracing_registry();
    let mut child_tds = Vec::with_capacity(args.len());
    let mut in_flat = Vec::new();
    let mut in_dims = Vec::new();
    let mut inferred_size = axis_size;

    for (arg, &in_ax) in args.iter().zip(in_axes.iter()) {
        let (leaves, td) = reg.flatten(arg, None)?;
        child_tds.push(td);
        for leaf in leaves {
            match in_ax {
                None => in_dims.push(BatchDim::NotMapped),
                Some(ax) => {
                    let shape = batch_provider
                        .shape(&leaf)
                        .map_err(jaxpr_core_err_to_source)?;
                    let ndim = shape.len() as isize;
                    let norm_isize = if ax < 0 { ndim + ax } else { ax };
                    let norm = usize::try_from(norm_isize).map_err(|_| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            format!("vmap axis {ax} out of bounds for shape {shape:?}"),
                        )
                    })?;
                    if norm >= shape.len() {
                        return Err(SourceError::new(
                            SourceErrorClass::ValueError,
                            format!("vmap axis {ax} out of bounds for shape {shape:?}"),
                        ));
                    }
                    let dim_size = shape[norm];
                    match inferred_size {
                        None => inferred_size = Some(dim_size),
                        Some(prev) if prev != dim_size => {
                            return Err(SourceError::new(
                                SourceErrorClass::ValueError,
                                format!("vmap got inconsistent axis sizes: {prev} vs {dim_size}"),
                            ));
                        }
                        Some(_) => {}
                    }
                    in_dims.push(BatchDim::Axis(norm));
                }
            }
            in_flat.push(leaf);
        }
    }

    let size = inferred_size.ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::ValueError,
            "vmap requires at least one mapped input or explicit axis_size",
        )
    })?;
    let in_tree = PyTreeDef::tuple(reg, &child_tds);
    let (flat_fun, out_tree_thunk) = api_util::flatten_fun_nokwargs(fun, in_tree);
    let parent = detect_parent_trace(&in_flat);
    let axis_data = AxisData::new(axis_name, size, None, None);
    let empty_kwargs = IndexMap::new();

    let (out_vals, out_dims) = batch_subtrace(
        |_bt, traced_args| {
            let res = flat_fun
                .call_wrapped(traced_args, &empty_kwargs)
                .map_err(CoreIrError::Source)?;
            if let Some(t) = res.downcast_ref::<JaxprTuple>() {
                Ok(t.items().to_vec())
            } else if let Some(v) = res.downcast_ref::<Vec<CoreIrValue>>() {
                Ok(v.clone())
            } else {
                Ok(vec![res])
            }
        },
        parent.as_ref(),
        TraceTag::new(),
        axis_data.clone(),
        &in_dims,
        &in_flat,
        batch_provider,
    )
    .map_err(jaxpr_core_err_to_source)?;

    let out_tree = read_out_tree(
        &out_tree_thunk,
        "vmap flatten_fun did not produce PyTreeDef",
    )?;

    let mut aligned = Vec::with_capacity(out_vals.len());
    for (i, (val, src_dim)) in out_vals.into_iter().zip(out_dims.iter()).enumerate() {
        let spec = if out_axes.len() == 1 {
            out_axes[0]
        } else {
            out_axes.get(i).copied().unwrap_or(Some(0))
        };
        let dst = match spec {
            None => OutAxisDest::NotMapped,
            Some(ax) => {
                let norm = usize::try_from(ax).map_err(|_| {
                    SourceError::new(
                        SourceErrorClass::ValueError,
                        format!("vmap negative out_axis {ax} requires explicit rank"),
                    )
                })?;
                OutAxisDest::Axis(norm)
            }
        };
        let moved = matchaxis(
            parent.as_ref(),
            &axis_data,
            src_dim,
            &dst,
            val,
            false,
            batch_provider,
        )
        .map_err(jaxpr_core_err_to_source)?;
        aligned.push(moved);
    }

    tree_unflatten(&out_tree, aligned)
}

/// Explicit provider boundary for device buffer transfer and runtime lifecycle calls.
pub trait DeviceRuntimeProvider: Send + Sync {
    fn device_put(&self, x: &PyTreeValue, device: Option<&str>)
    -> Result<PyTreeValue, SourceError>;
    fn device_get(&self, x: &PyTreeValue) -> Result<PyTreeValue, SourceError>;
    fn block_until_ready(&self, x: &PyTreeValue) -> Result<PyTreeValue, SourceError>;
    fn copy_to_host_async(&self, x: &PyTreeValue) -> Result<(), SourceError>;
    fn effects_barrier(&self) -> Result<(), SourceError>;
    fn live_arrays(&self, platform: Option<&str>) -> Result<Vec<CoreIrValue>, SourceError>;
}

pub fn device_put(
    x: &PyTreeValue,
    device: Option<&str>,
    provider: &dyn DeviceRuntimeProvider,
) -> Result<PyTreeValue, SourceError> {
    provider.device_put(x, device)
}

pub fn device_get(
    x: &PyTreeValue,
    provider: &dyn DeviceRuntimeProvider,
) -> Result<PyTreeValue, SourceError> {
    provider.device_get(x)
}

pub fn block_until_ready(
    x: &PyTreeValue,
    provider: &dyn DeviceRuntimeProvider,
) -> Result<PyTreeValue, SourceError> {
    provider.block_until_ready(x)
}

pub fn copy_to_host_async(
    x: &PyTreeValue,
    provider: &dyn DeviceRuntimeProvider,
) -> Result<(), SourceError> {
    provider.copy_to_host_async(x)
}

pub fn effects_barrier(provider: &dyn DeviceRuntimeProvider) -> Result<(), SourceError> {
    provider.effects_barrier()
}

pub fn live_arrays(
    platform: Option<&str>,
    provider: &dyn DeviceRuntimeProvider,
) -> Result<Vec<CoreIrValue>, SourceError> {
    provider.live_arrays(platform)
}
