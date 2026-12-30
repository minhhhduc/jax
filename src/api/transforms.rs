use super::*;

pub fn jvp_array<F, R>(
    fun: F,
    primals: &[&Array],
    tangents: &[&Array],
) -> Result<(R, R), CoreIrError>
where
    F: Fn(&[Array]) -> R,
    R: ArrayOutput,
{
    let (out_primals, out_tangents) = core::jvp(
        SliceCallable { fun },
        &arrays_to_core(primals)?,
        &arrays_to_core(tangents)?,
    )?;
    Ok((
        R::from_arrays(core_to_arrays(out_primals)?)?,
        R::from_arrays(core_to_arrays(out_tangents)?)?,
    ))
}

/// Reverse-mode VJP for `Array`-facing callables, delegating to [`core::vjp`].
#[allow(clippy::type_complexity)]
pub fn vjp_array<F, R>(
    fun: F,
    primals: &[&Array],
) -> Result<(R, Box<dyn Fn(&[&Array]) -> Result<Vec<Array>, CoreIrError>>), CoreIrError>
where
    F: Fn(&[Array]) -> R,
    R: ArrayOutput,
{
    let (out_primals, pullback) = core::vjp(SliceCallable { fun }, &arrays_to_core(primals)?)?;
    let primals_out = R::from_arrays(core_to_arrays(out_primals)?)?;
    let vjp_fn = Box::new(move |cotangents: &[&Array]| {
        core_to_arrays(pullback.call(&arrays_to_core(cotangents)?)?)
    });
    Ok((primals_out, vjp_fn))
}

/// Compute output [`ShapedArray`] specs for an `Array`-facing callable without execution.
pub fn eval_shape_array<F, R, A>(fun: F, inputs: &[A]) -> Result<Vec<ShapedArray>, CoreIrError>
where
    F: FnOnce(&[Array]) -> R,
    R: ArrayOutput,
    A: IntoShapedAval,
{
    let avals: Vec<_> = inputs.iter().map(IntoShapedAval::to_shaped_array).collect();
    core::eval_shape(
        |args| fun(&core_to_arrays(args.to_vec())?).into_values(),
        &avals,
    )
}

/// Trace an `Array`-facing callable into a [`Jaxpr`].
pub fn make_jaxpr_array<F, R, A>(fun: F, inputs: &[A]) -> Result<Jaxpr, CoreIrError>
where
    F: FnOnce(&[Array]) -> R,
    R: ArrayOutput,
    A: IntoShapedAval,
{
    let avals: Vec<_> = inputs.iter().map(IntoShapedAval::to_shaped_array).collect();
    core::make_jaxpr(
        |args| fun(&core_to_arrays(args.to_vec())?).into_values(),
        &avals,
    )
}

struct TreeCallable<F, P> {
    fun: Rc<F>,
    template: P,
}

impl<P: ArrayTree, F: Fn(&P) -> Array> JaxCallable for TreeCallable<F, P> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let arrays = args
            .iter()
            .cloned()
            .map(Array::from_core)
            .collect::<Result<Vec<_>, _>>()?;
        let mut iter = arrays.into_iter();
        let params = self.template.unflatten_arrays(&mut iter)?;
        if iter.next().is_some() {
            return Err(runtime_error("unexpected extra leaves in array tree"));
        }
        (self.fun)(&params).into_values()
    }
}

/// Differentiate a scalar-output function taking `&[Array]` with respect to `options.argnums` in one AD pass.
pub fn grad_many<'a, F>(fun: F, options: core::GradOptions) -> Box<dyn Fn(&[&Array]) -> Vec<Array> + 'a>
where
    F: Fn(&[Array]) -> Array + 'a,
{
    let transformed = core::grad_with_options(SliceCallable { fun }, options);
    Box::new(move |args: &[&Array]| or_panic(call_values(&transformed, args)))
}

/// Return `(value, grads)` for a scalar-output function taking `&[Array]` in one AD pass.
pub fn value_and_grad_many<'a, F>(
    fun: F,
    options: core::GradOptions,
) -> Box<dyn Fn(&[&Array]) -> (Array, Vec<Array>) + 'a>
where
    F: Fn(&[Array]) -> Array + 'a,
{
    let transformed = core::value_and_grad_with_options(SliceCallable { fun }, options);
    Box::new(move |args: &[&Array]| {
        or_panic((|| {
            let values = args
                .iter()
                .map(|arg| arg.to_core())
                .collect::<Result<Vec<_>, _>>()?;
            let (value, grads) = transformed.call(&values)?;
            let value = Array::from_core(value)?;
            let grads = grads
                .into_iter()
                .map(Array::from_core)
                .collect::<Result<Vec<_>, _>>()?;
            Ok((value, grads))
        })())
    })
}

/// Differentiate a scalar-output function with respect to every leaf of an `ArrayTree` in one AD pass.
pub fn grad_tree<'a, P, F>(fun: F) -> Box<dyn Fn(&P) -> P + 'a>
where
    P: ArrayTree + 'a,
    F: Fn(&P) -> Array + 'a,
{
    let fun = Rc::new(fun);
    Box::new(move |params: &P| {
        or_panic((|| {
            let mut leaves = Vec::new();
            params.flatten_arrays(&mut leaves);
            let options = core::GradOptions::new().with_argnums((0..leaves.len()).collect::<Vec<_>>());
            let values = leaves
                .iter()
                .map(Array::to_core)
                .collect::<Result<Vec<_>, _>>()?;
            let callable = TreeCallable {
                fun: Rc::clone(&fun),
                template: params.clone(),
            };
            let grads = core::grad_with_options(callable, options)
                .call(&values)?
                .into_iter()
                .map(Array::from_core)
                .collect::<Result<Vec<_>, _>>()?;
            let mut iter = grads.into_iter();
            let result = params.unflatten_arrays(&mut iter)?;
            if iter.next().is_some() {
                return Err(runtime_error("unexpected extra gradient leaves in array tree"));
            }
            Ok(result)
        })())
    })
}

/// Return `(value, grad_tree)` for a scalar-output function over any `ArrayTree` in one AD pass.
pub fn value_and_grad_tree<'a, P, F>(fun: F) -> Box<dyn Fn(&P) -> (Array, P) + 'a>
where
    P: ArrayTree + 'a,
    F: Fn(&P) -> Array + 'a,
{
    let fun = Rc::new(fun);
    Box::new(move |params: &P| {
        or_panic((|| {
            let mut leaves = Vec::new();
            params.flatten_arrays(&mut leaves);
            let options = core::GradOptions::new().with_argnums((0..leaves.len()).collect::<Vec<_>>());
            let values = leaves
                .iter()
                .map(Array::to_core)
                .collect::<Result<Vec<_>, _>>()?;
            let callable = TreeCallable {
                fun: Rc::clone(&fun),
                template: params.clone(),
            };
            let (value, grads) = core::value_and_grad_with_options(callable, options).call(&values)?;
            let value = Array::from_core(value)?;
            let grads = grads
                .into_iter()
                .map(Array::from_core)
                .collect::<Result<Vec<_>, _>>()?;
            let mut iter = grads.into_iter();
            let grad_tree = params.unflatten_arrays(&mut iter)?;
            if iter.next().is_some() {
                return Err(runtime_error("unexpected extra gradient leaves in array tree"));
            }
            Ok((value, grad_tree))
        })())
    })
}

pub(super) struct Adapter<F, Signature> {
    pub(super) fun: F,
    signature: PhantomData<fn() -> Signature>,
}

impl<F, Signature> Adapter<F, Signature> {
    pub(super) fn new(fun: F) -> Self {
        Self {
            fun,
            signature: PhantomData,
        }
    }
}

pub(super) fn call_values<C: JaxCallable>(fun: &C, args: &[&Array]) -> Result<Vec<Array>, CoreIrError> {
    let values = args
        .iter()
        .map(|arg| arg.to_core())
        .collect::<Result<Vec<_>, _>>()?;
    fun.call_values(&values)?
        .into_iter()
        .map(Array::from_core)
        .collect()
}


type Signature = Vec<(Vec<usize>, crate::_src::dtypes::DType)>;
type CacheKey = (usize, usize, Signature);

struct CachedExecutable {
    executable: PjrtLoadedExecutable,
    constants: Vec<crate::_src::array::Array>,
    output_specs: Vec<(Vec<usize>, crate::_src::dtypes::DType)>,
}

pub(super) struct NaturalJit<C> {
    fun: core::JitFn<C>,
    cache: RefCell<(u64, Option<CacheKey>, HashMap<CacheKey, Rc<CachedExecutable>>)>,
}

impl<C> NaturalJit<C> {
    pub(super) fn new(fun: core::JitFn<C>) -> Self {
        Self {
            fun,
            cache: RefCell::new((
                CACHE_GENERATION.load(Ordering::Acquire),
                None,
                HashMap::new(),
            )),
        }
    }
}

fn cache_key_matches(key: &CacheKey, client_ptr: usize, device_ptr: usize, args: &[&Array]) -> bool {
    key.0 == client_ptr
        && key.1 == device_ptr
        && key.2.len() == args.len()
        && key
            .2
            .iter()
            .zip(args)
            .all(|((shape, dtype), arg)| *dtype == arg.dtype() && shape.as_slice() == arg.shape())
}

fn const_value_to_device_array(
    client: &PjrtClient,
    device: &PjrtDevice,
    value: &CoreIrValue,
) -> Result<crate::_src::array::Array, CoreIrError> {
    let any = &**value as &dyn std::any::Any;
    if let Some(native) = any.downcast_ref::<crate::_src::array::Array>() {
        return crate::_src::dispatch::device_to_device(client, device, native);
    }
    if let Some(array) = any.downcast_ref::<Array>() {
        return crate::_src::dispatch::device_to_device(client, device, array.native()?);
    }
    if let Some(&b) = any.downcast_ref::<bool>() {
        return core::device_put(client, device, ndarray::arr0(b).into_dyn().view());
    }
    if let Some(v) = any.downcast_ref::<crate::_src::literals::TypedFloat>() {
        return match v.dtype() {
            DType::Float32 => {
                core::device_put(client, device, ndarray::arr0(v.value() as f32).into_dyn().view())
            }
            DType::Float64 => {
                core::device_put(client, device, ndarray::arr0(v.value()).into_dyn().view())
            }
            other => Err(crate::_src::core::type_error(format!(
                "unsupported scalar literal dtype for PJRT transfer: {other}"
            ))),
        };
    }
    if let Some(v) = any.downcast_ref::<crate::_src::literals::TypedComplex>() {
        let (re, im) = v.value();
        return match v.dtype() {
            DType::Complex64 => core::device_put(
                client,
                device,
                ndarray::arr0(num_complex::Complex32::new(re as f32, im as f32))
                    .into_dyn()
                    .view(),
            ),
            DType::Complex128 => core::device_put(
                client,
                device,
                ndarray::arr0(num_complex::Complex64::new(re, im))
                    .into_dyn()
                    .view(),
            ),
            other => Err(crate::_src::core::type_error(format!(
                "unsupported complex literal dtype for PJRT transfer: {other}"
            ))),
        };
    }
    if let Some(v) = any.downcast_ref::<crate::_src::literals::TypedInt>() {
        let n = v.value();
        return match v.dtype() {
            DType::Int8 => i8::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows int8")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Int16 => i16::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows int16")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Int32 => i32::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows int32")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Int64 => i64::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows int64")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint8 => u8::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows uint8")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint16 => u16::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows uint16")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint32 => u32::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows uint32")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint64 => u64::try_from(n)
                .map_err(|_| crate::_src::core::value_error(format!("integer literal {n} overflows uint64")))
                .and_then(|x| core::device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            other => Err(crate::_src::core::type_error(format!(
                "unsupported integer literal dtype for PJRT transfer: {other}"
            ))),
        };
    }
    Err(runtime_error("jit constant must be a concrete array"))
}

pub(super) fn call_jit<C: JaxCallable>(
    fun: &NaturalJit<C>,
    args: &[&Array],
) -> Result<Vec<Array>, CoreIrError> {
    if DISABLE_JIT_DEPTH.with(|depth| depth.get() > 0)
        || args.iter().any(|arg| arg.as_native().is_none())
    {
        return call_values(&fun.fun, args);
    }
    let mut selected_device = None;
    for arg in args {
        if let Some(device) = arg.device()? {
            selected_device = Some(device);
            break;
        }
    }
    let device = match selected_device.or_else(current_default_device) {
        Some(device) => device,
        None => core::default_cpu_backend()
            .map_err(|err| runtime_error(format!("default PJRT CPU backend unavailable: {err}")))?
            .local_devices()
            .map_err(|err| runtime_error(format!("PJRT local_devices error: {err}")))?
            .into_iter()
            .next()
            .ok_or_else(|| {
                runtime_error("PJRT client exposes no addressable device for jit execution")
            })?,
    };
    let client = device.client();
    let client_ptr = client.as_ptr() as usize;
    let device_ptr = device.as_ptr() as usize;
    let entry = {
        let mut cache = fun.cache.borrow_mut();
        let generation = CACHE_GENERATION.load(Ordering::Acquire);
        if cache.0 != generation {
            cache.0 = generation;
            cache.1 = None;
            cache.2.clear();
        }
        if cache
            .1
            .as_ref()
            .is_some_and(|k| cache_key_matches(k, client_ptr, device_ptr, args))
        {
            let last_key = cache.1.as_ref().expect("checked last_key");
            Some(Rc::clone(
                cache.2.get(last_key).expect("cached last executable"),
            ))
        } else {
            let key: CacheKey = (
                client_ptr,
                device_ptr,
                args.iter()
                    .map(|arg| (arg.shape().to_vec(), arg.dtype()))
                    .collect(),
            );
            if let Some(existing) = cache.2.get(&key) {
                let entry = Rc::clone(existing);
                cache.1 = Some(key);
                Some(entry)
            } else {
                None
            }
        }
    };
    let entry = match entry {
        Some(entry) => entry,
        None => {
            let key: CacheKey = (
                client_ptr,
                device_ptr,
                args.iter()
                    .map(|arg| (arg.shape().to_vec(), arg.dtype()))
                    .collect(),
            );
            let trace_generation = CACHE_GENERATION.load(Ordering::Acquire);
            let avals = args
                .iter()
                .map(|arg| arg.shaped_array())
                .collect::<Vec<_>>();
            let (jaxpr, constants) = fun.fun.trace(&avals)?;
            let options = fun.fun.options();
            let (text, remaining_const_indices) =
                crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo_with_consts(
                    options.module_name.as_deref().unwrap_or("jit_fn"),
                    &jaxpr,
                    &constants,
                )?;
            let text = normalize_reductions(&text)?;
            let serialized = options
                .compile_options
                .map(|options| options.serialize())
                .unwrap_or_default();
            let executable = crate::_src::compiler::compile_stablehlo(&client, &text, &serialized)
                .map_err(|err| runtime_error(format!("PJRT compile error: {err}")))?;
            let output_specs = jaxpr
                .outvars()
                .read()
                .expect("jaxpr outvars lock poisoned")
                .iter()
                .map(|var| {
                    let aval = var.aval();
                    let cmp = aval.comparison().ok_or_else(|| {
                        runtime_error("jit output must be a shaped abstract value")
                    })?;
                    let shape = crate::_src::core::aval_shape(&aval)?;
                    Ok((shape, cmp.dtype))
                })
                .collect::<Result<Vec<_>, CoreIrError>>()?;
            let constants = remaining_const_indices
                .into_iter()
                .map(|i| {
                    let value = constants.get(i).ok_or_else(|| {
                        runtime_error(format!("missing const value for index {i}"))
                    })?;
                    const_value_to_device_array(&client, &device, value)
                })
                .collect::<Result<Vec<_>, CoreIrError>>()?;
            let entry = Rc::new(CachedExecutable {
                executable,
                constants,
                output_specs,
            });
            let mut cache = fun.cache.borrow_mut();
            let generation = CACHE_GENERATION.load(Ordering::Acquire);
            if cache.0 != generation {
                cache.0 = generation;
                cache.1 = None;
                cache.2.clear();
            }
            if cache.0 == trace_generation {
                cache.2.insert(key.clone(), Rc::clone(&entry));
                cache.1 = Some(key);
            }
            entry
        }
    };
    let mut native = Vec::with_capacity(entry.constants.len() + args.len());
    native.extend(entry.constants.iter());
    for arg in args {
        native.push(arg.native()?);
    }
    // Pass `None` for `execute_device`, matching upstream `jaxlib/pjit.cc:862`
    // (`/*devices=*/std::nullopt`) for compiled non-portable executables.
    let buffers =
        crate::_src::dispatch::execute_compiled_raw(&entry.executable, &native, None)?;
    if buffers.len() != entry.output_specs.len() {
        return Err(output_error(entry.output_specs.len(), buffers.len()));
    }
    Ok(buffers
        .into_iter()
        .zip(&entry.output_specs)
        .map(|(buffer, (shape, dtype))| {
            Array::from_buffer_with_spec(buffer, shape.clone(), *dtype)
        })
        .collect())
}

// The legacy frontend records a reducer name; PJRT requires its StableHLO region.
pub(super) fn normalize_reductions(text: &str) -> Result<String, CoreIrError> {
    let mut output = String::with_capacity(text.len());
    for (index, line) in text.lines().enumerate() {
        let Some((result, rest)) = line.split_once(" = stablehlo.reduce ") else {
            output.push_str(line);
            output.push('\n');
            continue;
        };
        let invalid = || runtime_error(format!("invalid reduction descriptor: {line}"));
        let (arg, rest) = rest
            .split_once(" {dimensions = dense<[")
            .ok_or_else(invalid)?;
        let (axes, rest) = rest.split_once("]> : tensor<").ok_or_else(invalid)?;
        let (_, rest) = rest.split_once(", reducer = \"").ok_or_else(invalid)?;
        let (reducer, types) = rest.split_once("\"} : ").ok_or_else(invalid)?;
        let (input_type, output_type) = types.split_once(" -> ").ok_or_else(invalid)?;
        let mut dtype = input_type
            .strip_prefix("tensor<")
            .and_then(|ty| ty.strip_suffix('>'))
            .ok_or_else(invalid)?;
        while let Some((dimension, tail)) = dtype.split_once('x') {
            if !dimension.chars().all(|ch| ch.is_ascii_digit() || ch == '?') {
                break;
            }
            dtype = tail;
        }
        let floating = dtype.starts_with('f') || dtype == "bf16";
        let (operation, identity) = match reducer {
            "sum" => ("add", if floating { "0.0" } else { "0" }),
            "prod" => ("multiply", if floating { "1.0" } else { "1" }),
            "max" => (
                "maximum",
                match dtype {
                    "f16" => "0xFC00",
                    "bf16" => "0xFF80",
                    "f32" => "0xFF800000",
                    "f64" => "0xFFF0000000000000",
                    "i1" => "false",
                    "i8" => "-128",
                    "i16" => "-32768",
                    "i32" => "-2147483648",
                    "i64" => "-9223372036854775808",
                    _ => "0",
                },
            ),
            "min" => (
                "minimum",
                match dtype {
                    "f16" => "0x7C00",
                    "bf16" => "0x7F80",
                    "f32" => "0x7F800000",
                    "f64" => "0x7FF0000000000000",
                    "i1" => "true",
                    "i8" => "127",
                    "i16" => "32767",
                    "i32" => "2147483647",
                    "i64" => "9223372036854775807",
                    "ui8" => "255",
                    "ui16" => "65535",
                    "ui32" => "4294967295",
                    "ui64" => "18446744073709551615",
                    _ => "0",
                },
            ),
            "and" => (
                "and",
                match dtype {
                    "i1" => "true",
                    "ui1" => "1",
                    "ui2" => "3",
                    "ui4" => "15",
                    "ui8" => "255",
                    "ui16" => "65535",
                    "ui32" => "4294967295",
                    "ui64" => "18446744073709551615",
                    _ => "-1",
                },
            ),
            "or" => ("or", if dtype == "i1" { "false" } else { "0" }),
            "xor" => ("xor", if dtype == "i1" { "false" } else { "0" }),
            _ => {
                return Err(runtime_error(format!(
                    "unsupported public JIT reduction descriptor: {reducer}"
                )));
            }
        };
        let axes = if axes.trim().is_empty() {
            "array<i64>".to_owned()
        } else {
            format!("array<i64: {axes}>")
        };
        let scalar = format!("tensor<{dtype}>");
        output.push_str(&format!(
            "    %__jax_reduce_init_{index} = stablehlo.constant dense<{identity}> : {scalar}\n\
             {result} = \"stablehlo.reduce\"({arg}, %__jax_reduce_init_{index}) ({{\n\
             ^bb0(%lhs: {scalar}, %rhs: {scalar}):\n\
                 %reduced = stablehlo.{operation} %lhs, %rhs : {scalar}\n\
                 stablehlo.return %reduced : {scalar}\n\
             }}) {{dimensions = {axes}}} : ({input_type}, {scalar}) -> {output_type}\n"
        ));
    }
    Ok(output)
}
