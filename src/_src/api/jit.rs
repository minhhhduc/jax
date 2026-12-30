//! JIT compilation, StableHLO lowering, and eager primitive dispatch.
//!
//! R-26 submodule behind the `_src::api` facade.

use super::*;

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
            let shape = crate::_src::core::aval_shape(&aval)?;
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
        &ApiPartialEvalValueProvider,
        &ApiPartialEvalRuntime,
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
                    if let Some(d) = arg.device()?
                        && d.client().as_ptr() == client.as_ptr()
                    {
                        found = Some(d);
                        break;
                    }
                }
                match found.or_else(|| {
                    crate::api::current_default_device()
                        .filter(|d| d.client().as_ptr() == client.as_ptr())
                }) {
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
                    const_buffers.push(core_value_to_device_array(client, &target_device, c)?);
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
        let (_target_device, entry) = self.resolve_entry_and_exec_args(client, device, args)?;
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
        let mut out = self.exec_entry(&entry, args)?;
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
        entry: &CachedJitEntry,
        args: &[&Array],
    ) -> Result<Vec<Array>, CoreIrError> {
        if entry.const_buffers.is_empty() {
            return entry.compiled.call(args, None);
        }
        let mut exec_args: Vec<&Array> =
            Vec::with_capacity(entry.const_buffers.len() + args.len());
        exec_args.extend(entry.const_buffers.iter());
        exec_args.extend(args.iter().copied());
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
        let (_target_device, entry) = self.resolve_entry_and_exec_args(client, device, args)?;
        self.exec_entry(&entry, args)
    }

    /// Execute on device-backed [`Array`] inputs (using their owning PJRT
    /// client) or on the active default device / [`default_cpu_backend`].
    pub fn call(&self, args: &[&Array]) -> Result<Vec<Array>, CoreIrError> {
        for arg in args {
            if let Some(dev) = arg.device()? {
                let client = dev.client();
                return self.call_on(&client, Some(&dev), args);
            }
        }
        if let Some(dev) = crate::api::current_default_device() {
            let client = dev.client();
            return self.call_on(&client, Some(&dev), args);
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
        if args.iter().any(is_traced_value) {
            return self.fun.call_values(args);
        }
        if DISABLE_JIT_DEPTH.with(|depth| depth.get() > 0) {
            return self.fun.call_values(args);
        }
        let mut target_client_device: Option<(PjrtClient, PjrtDevice)> = None;
        let mut arrays = Vec::with_capacity(args.len());
        for arg in args {
            if let Some(arr) = arg.downcast_ref::<Array>() {
                arrays.push(arr.clone());
                continue;
            }
            if !is_typed_scalar_value(arg) {
                return Err(type_error("jit expects Array concrete operands"));
            }
            if target_client_device.is_none() {
                let resolved = match args
                    .iter()
                    .find_map(|a| a.downcast_ref::<Array>())
                    .map(|a| a.device())
                    .transpose()?
                    .flatten()
                {
                    Some(dev) => (dev.client(), dev),
                    None => default_device_or_cpu()?,
                };
                target_client_device = Some(resolved);
            }
            let (client, device) = target_client_device
                .as_ref()
                .expect("initialized target client and device");
            let uploaded = upload_typed_scalar_on_device(client, device, arg)
                .ok_or_else(|| type_error("jit expects Array concrete operands"))??;
            arrays.push(uploaded);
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
        if let Some(list) = any.downcast_ref::<crate::_src::tree_util::RustTreeList>() {
            let mut items = Vec::with_capacity(list.0.len());
            for elem in &list.0 {
                items.push(render(elem)?);
            }
            return Some(format!("[{}]", items.join(",")));
        }
        if let Some(jaxpr) = any.downcast_ref::<Jaxpr>() {
            return Some(format!("jaxpr@{:p}", jaxpr));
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
            crate::_src::core::MemorySpace,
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
    trace_primitive(&primitive, args, params)?.ok_or_else(|| {
        let name = primitive.name().unwrap_or_else(|_| "<unknown>".to_owned());
        let kinds: Vec<&str> = args
            .iter()
            .map(|arg| {
                let any = &**arg as &dyn std::any::Any;
                if any.downcast_ref::<crate::_src::interpreters::partial_eval::DynamicJaxprTracer>().is_some() {
                    "tracer"
                } else if any.downcast_ref::<crate::_src::array::Array>().is_some() {
                    "array"
                } else {
                    "other"
                }
            })
            .collect();
        runtime_error(format!(
            "primitive {name} body executed without a trace (args: {kinds:?})"
        ))
    })
}

/// Compile and run one primitive through XLA exactly like Python's eager dispatch.
/// `None` means inputs are traced (bind into the active trace instead).
pub fn primitive_values(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Option<Result<Vec<CoreIrValue>, CoreIrError>> {
    if args.iter().any(is_traced_value) {
        return None;
    }
    let has_device_arg = args.iter().any(|arg| {
        (&**arg as &dyn Any)
            .downcast_ref::<crate::_src::array::Array>()
            .is_some()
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
    struct RestorePrimitiveState {
        prev_pending: Option<(PrimitiveRef, JaxprParams)>,
        prev_disable_jit: usize,
    }
    impl Drop for RestorePrimitiveState {
        fn drop(&mut self) {
            PENDING_PRIMITIVE.with(|slot| {
                *slot.borrow_mut() = self.prev_pending.take();
            });
            DISABLE_JIT_DEPTH.with(|depth| depth.set(self.prev_disable_jit));
        }
    }
    // Mirror `jax/_src/dispatch.py::apply_primitive`: single-primitive XLA
    // execution temporarily clears `disable_jit` and restores it on exit.
    let _restore = RestorePrimitiveState {
        prev_pending: PENDING_PRIMITIVE.with(|slot| {
            slot.borrow_mut()
                .replace((primitive.clone(), params.clone()))
        }),
        prev_disable_jit: DISABLE_JIT_DEPTH.with(|depth| depth.replace(0)),
    };
    Some(entry.call_values(args))
}


// ---------------------------------------------------------------------------
// `grad`, `value_and_grad`, `jvp`, `vjp`
// ---------------------------------------------------------------------------

