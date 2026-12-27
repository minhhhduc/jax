//! Public callable adapters over the existing tracing, AD, batching and PJRT APIs.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use jaxlib::pjrt_client::PjrtDevice;
use jaxlib::pjrt_executable::PjrtLoadedExecutable;

use crate::_src::api::{self as core, JaxCallable};
use crate::_src::core::{
    CoreIrError, CoreIrValue, Jaxpr, ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage};
use crate::_src::numpy::lax_numpy;
use crate::Array;
use crate::array::or_panic;

/// Concrete array reference accepted by [`device_get`] and [`block_until_ready`].
pub trait DeviceArrayRef {
    fn to_host_array(&self) -> Result<HostArray, CoreIrError>;
    fn await_ready(&self) -> Result<(), CoreIrError>;
}

impl DeviceArrayRef for Array {
    fn to_host_array(&self) -> Result<HostArray, CoreIrError> {
        match self.as_native() {
            Some(native) => core::device_get(native),
            None => self.to_host(),
        }
    }

    fn await_ready(&self) -> Result<(), CoreIrError> {
        match self.as_native() {
            Some(native) => core::block_until_ready(native),
            None => self.block_until_ready(),
        }
    }
}

impl DeviceArrayRef for crate::_src::array::Array {
    fn to_host_array(&self) -> Result<HostArray, CoreIrError> {
        core::device_get(self)
    }

    fn await_ready(&self) -> Result<(), CoreIrError> {
        core::block_until_ready(self)
    }
}

/// Copy a [`jax::Array`](Array) or native [`_src::array::Array`](crate::_src::array::Array)
/// back to host storage as a [`HostArray`].
pub fn device_get<A: DeviceArrayRef + ?Sized>(array: &A) -> Result<HostArray, CoreIrError> {
    array.to_host_array()
}

/// Block until a [`jax::Array`](Array) or native
/// [`_src::array::Array`](crate::_src::array::Array)'s ready event completes.
pub fn block_until_ready<A: DeviceArrayRef + ?Sized>(array: &A) -> Result<(), CoreIrError> {
    array.await_ready()
}

/// Input shape/dtype specification accepted by [`eval_shape_array`] and [`make_jaxpr_array`].
pub trait IntoShapedAval {
    fn to_shaped_array(&self) -> ShapedArray;
}

impl IntoShapedAval for ShapedArray {
    fn to_shaped_array(&self) -> ShapedArray {
        self.clone()
    }
}

impl IntoShapedAval for Array {
    fn to_shaped_array(&self) -> ShapedArray {
        self.shaped_array()
    }
}

impl<T: IntoShapedAval + ?Sized> IntoShapedAval for &T {
    fn to_shaped_array(&self) -> ShapedArray {
        (**self).to_shaped_array()
    }
}

static CACHE_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Clear executable caches belonging to both public and legacy transforms.
pub fn clear_caches() {
    CACHE_GENERATION.fetch_add(1, Ordering::AcqRel);
    core::clear_caches();
}

thread_local! {
    static DISABLE_JIT_DEPTH: Cell<usize> = const { Cell::new(0) };
    static DEFAULT_DEVICE: RefCell<Option<PjrtDevice>> = const { RefCell::new(None) };
}

/// Return the thread-local default PJRT device installed by [`default_device`], if any.
pub fn current_default_device() -> Option<PjrtDevice> {
    DEFAULT_DEVICE.with(|cell| cell.borrow().clone())
}

/// Run `fun` with `device` installed as the thread-local default PJRT device
/// (upstream `jax.default_device`). Pass `None` to clear an outer override.
pub fn default_device<R>(device: impl Into<Option<PjrtDevice>>, fun: impl FnOnce() -> R) -> R {
    struct Guard(Option<PjrtDevice>);
    impl Drop for Guard {
        fn drop(&mut self) {
            DEFAULT_DEVICE.with(|cell| *cell.borrow_mut() = self.0.take());
        }
    }
    let prev = DEFAULT_DEVICE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), device.into()));
    let _guard = Guard(prev);
    fun()
}

/// Run a closure with JIT disabled for both public and legacy callables.
pub fn disable_jit<R>(fun: impl FnOnce() -> R) -> R {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DISABLE_JIT_DEPTH.with(|depth| depth.set(depth.get() - 1));
        }
    }
    DISABLE_JIT_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let _guard = Guard;
    core::disable_jit(fun)
}

fn output_error(expected: usize, actual: usize) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("expected {expected} array outputs, got {actual}"),
    ))
}

/// Output representation shared by the public transform adapters.
#[doc(hidden)]
pub trait ArrayOutput: Sized {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError>;
    fn from_arrays(arrays: Vec<Array>) -> Result<Self, CoreIrError>;
}

impl ArrayOutput for Array {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.to_core()?])
    }

    fn from_arrays(mut arrays: Vec<Array>) -> Result<Self, CoreIrError> {
        if arrays.len() != 1 {
            return Err(output_error(1, arrays.len()));
        }
        Ok(arrays.pop().expect("checked output count"))
    }
}

impl ArrayOutput for (Array, Array) {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.0.to_core()?, self.1.to_core()?])
    }

    fn from_arrays(mut arrays: Vec<Array>) -> Result<Self, CoreIrError> {
        if arrays.len() != 2 {
            return Err(output_error(2, arrays.len()));
        }
        let second = arrays.pop().expect("checked output count");
        let first = arrays.pop().expect("checked output count");
        Ok((first, second))
    }
}

macro_rules! tuple_array_output {
    ($count:expr; $($idx:tt : $var:ident),+) => {
        impl ArrayOutput for ($(tuple_array_output!(@ty $var)),+) {
            fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
                Ok(vec![$(self.$idx.to_core()?),+])
            }

            fn from_arrays(arrays: Vec<Array>) -> Result<Self, CoreIrError> {
                if arrays.len() != $count {
                    return Err(output_error($count, arrays.len()));
                }
                let mut it = arrays.into_iter();
                Ok(($({ let _ = stringify!($var); it.next().expect("checked output count") }),+))
            }
        }
    };
    (@ty $var:ident) => { Array };
}

tuple_array_output!(3; 0: a, 1: b, 2: c);
tuple_array_output!(4; 0: a, 1: b, 2: c, 3: d);
tuple_array_output!(5; 0: a, 1: b, 2: c, 3: d, 4: e);
tuple_array_output!(6; 0: a, 1: b, 2: c, 3: d, 4: e, 5: f);

impl ArrayOutput for Vec<Array> {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.iter().map(Array::to_core).collect()
    }

    fn from_arrays(arrays: Vec<Array>) -> Result<Self, CoreIrError> {
        Ok(arrays)
    }
}

/// Tree of `Array` leaves supported by `grad_tree` / `value_and_grad_tree`.
pub trait ArrayTree: Clone {
    fn flatten_arrays(&self, out: &mut Vec<Array>);
    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError>;
}

impl ArrayTree for Array {
    fn flatten_arrays(&self, out: &mut Vec<Array>) {
        out.push(self.clone());
    }

    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError> {
        iter.next().ok_or_else(|| output_error(1, 0))
    }
}

impl<T: ArrayTree> ArrayTree for Vec<T> {
    fn flatten_arrays(&self, out: &mut Vec<Array>) {
        for item in self {
            item.flatten_arrays(out);
        }
    }

    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError> {
        self.iter()
            .map(|item| item.unflatten_arrays(iter))
            .collect()
    }
}

impl<T: ArrayTree, const N: usize> ArrayTree for [T; N] {
    fn flatten_arrays(&self, out: &mut Vec<Array>) {
        for item in self {
            item.flatten_arrays(out);
        }
    }

    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError> {
        let items = self
            .iter()
            .map(|item| item.unflatten_arrays(iter))
            .collect::<Result<Vec<_>, _>>()?;
        items
            .try_into()
            .map_err(|_| runtime_error("array tree length mismatch"))
    }
}

macro_rules! tuple_array_tree {
    ($($idx:tt : $ty:ident),+) => {
        impl<$($ty: ArrayTree),+> ArrayTree for ($($ty),+) {
            fn flatten_arrays(&self, out: &mut Vec<Array>) {
                $(self.$idx.flatten_arrays(out);)+
            }

            fn unflatten_arrays(
                &self,
                iter: &mut impl Iterator<Item = Array>,
            ) -> Result<Self, CoreIrError> {
                Ok(($(self.$idx.unflatten_arrays(iter)?),+))
            }
        }
    };
}

tuple_array_tree!(0: T0, 1: T1);
tuple_array_tree!(0: T0, 1: T1, 2: T2);
tuple_array_tree!(0: T0, 1: T1, 2: T2, 3: T3);
tuple_array_tree!(0: T0, 1: T1, 2: T2, 3: T3, 4: T4);
tuple_array_tree!(0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5);

struct SliceCallable<F> {
    fun: F,
}

impl<F, R> JaxCallable for SliceCallable<F>
where
    F: Fn(&[Array]) -> R,
    R: ArrayOutput,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let arrays = args
            .iter()
            .cloned()
            .map(Array::from_core)
            .collect::<Result<Vec<_>, _>>()?;
        (self.fun)(&arrays).into_values()
    }
}

fn arrays_to_core(arrays: &[&Array]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    arrays.iter().map(|a| a.to_core()).collect()
}

fn core_to_arrays(values: Vec<CoreIrValue>) -> Result<Vec<Array>, CoreIrError> {
    values.into_iter().map(Array::from_core).collect()
}

/// Forward-mode JVP for `Array`-facing callables, delegating to [`core::jvp`].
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

struct Adapter<F, Signature> {
    fun: F,
    signature: PhantomData<fn() -> Signature>,
}

impl<F, Signature> Adapter<F, Signature> {
    fn new(fun: F) -> Self {
        Self {
            fun,
            signature: PhantomData,
        }
    }
}

fn call_values<C: JaxCallable>(fun: &C, args: &[&Array]) -> Result<Vec<Array>, CoreIrError> {
    let values = args
        .iter()
        .map(|arg| arg.to_core())
        .collect::<Result<Vec<_>, _>>()?;
    fun.call_values(&values)?
        .into_iter()
        .map(Array::from_core)
        .collect()
}

fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}

type Signature = Vec<(Vec<usize>, crate::_src::dtypes::DType)>;
type CacheKey = (usize, usize, Signature);

struct CachedExecutable {
    executable: PjrtLoadedExecutable,
    constants: Vec<crate::_src::array::Array>,
    output_specs: Vec<(Vec<usize>, crate::_src::dtypes::DType)>,
}

struct NaturalJit<C> {
    fun: core::JitFn<C>,
    cache: RefCell<(u64, Option<CacheKey>, HashMap<CacheKey, Rc<CachedExecutable>>)>,
}

impl<C> NaturalJit<C> {
    fn new(fun: core::JitFn<C>) -> Self {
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

fn call_jit<C: JaxCallable>(
    fun: &NaturalJit<C>,
    args: &[&Array],
) -> Result<Vec<Array>, CoreIrError> {
    // Same rule as `_src::api::JitFn::call_values`: fall back to eager evaluation only when
    // there is no device buffer *and* no PJRT backend. Using "any host argument" instead made
    // `jax::jit` skip compilation whenever a caller passed plain host arrays, while the
    // `_src` jit path compiled the same call.
    if DISABLE_JIT_DEPTH.with(|depth| depth.get() > 0) {
        return call_values(&fun.fun, args);
    }
    if !args.iter().any(|arg| arg.as_native().is_some())
        && core::default_cpu_backend().is_err()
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
                    let shape = crate::_src::lax::eval::aval_shape(&aval)?;
                    Ok((shape, cmp.dtype))
                })
                .collect::<Result<Vec<_>, CoreIrError>>()?;
            let constants = remaining_const_indices
                .into_iter()
                .map(|i| {
                    let value = constants.get(i).ok_or_else(|| {
                        runtime_error(format!("missing const value for index {i}"))
                    })?;
                    let host = crate::_src::lax::eval::value_as_host_array(value)?;
                    core::device_put(&client, &device, &host)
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
    let mut staged = Vec::new();
    let mut native = Vec::with_capacity(entry.constants.len() + args.len());
    native.extend(entry.constants.iter());
    if args.iter().all(|arg| arg.is_on_device()) {
        for arg in args {
            native.push(arg.as_native().expect("concrete input"));
        }
    } else {
        staged.reserve(args.len());
        for arg in args {
            if arg.is_on_device() {
                staged.push(None);
            } else if let Some(host) = arg.as_host() {
                staged.push(Some(core::device_put(&client, &device, host)?));
            } else {
                staged.push(Some(core::device_put(&client, &device, &arg.to_host()?)?));
            }
        }
        for (arg, staged) in args.iter().zip(&staged) {
            native.push(
                staged
                    .as_ref()
                    .or_else(|| arg.as_native())
                    .expect("concrete input"),
            );
        }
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
fn normalize_reductions(text: &str) -> Result<String, CoreIrError> {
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

/// Dispatch marker preserving the legacy slice-callable API.
#[doc(hidden)]
pub struct Legacy;

macro_rules! transform {
    ($trait:ident, $name:ident, $with_options:ident, $options:ty, $legacy:ident) => {
        #[doc(hidden)]
        pub trait $trait<'a, Signature> {
            type Output;
            fn transform(self, options: $options) -> Self::Output;
        }

        pub fn $name<'a, F, Signature>(fun: F) -> F::Output
        where
            F: $trait<'a, Signature>,
        {
            fun.transform(<$options>::default())
        }

        pub fn $with_options<'a, F, Signature>(fun: F, options: $options) -> F::Output
        where
            F: $trait<'a, Signature>,
        {
            fun.transform(options)
        }

        impl<'a, F: JaxCallable> $trait<'a, Legacy> for F {
            type Output = core::$legacy<F>;
            fn transform(self, options: $options) -> Self::Output {
                core::$with_options(self, options)
            }
        }
    };
}

transform!(JitTransform, jit, jit_with_options, core::JitOptions, JitFn);
transform!(
    GradTransform,
    grad,
    grad_with_options,
    core::GradOptions,
    GradFn
);
transform!(
    ValueAndGradTransform,
    value_and_grad,
    value_and_grad_with_options,
    core::GradOptions,
    ValueAndGradFn
);
transform!(
    VmapTransform,
    vmap,
    vmap_with_options,
    core::VmapOptions,
    VmapFn
);
transform!(
    RematTransform,
    remat,
    remat_with_options,
    core::RematOptions,
    RematFn
);
transform!(
    CheckpointTransform,
    checkpoint,
    checkpoint_with_options,
    core::RematOptions,
    RematFn
);

macro_rules! natural_transform {
    ($trait:ident, $with_options:ident, $options:ty, $output:ty, $call:ident; $($arg:ident),+) => {
        impl<'a, F, R> $trait<'a, fn($(natural_transform!(@ty $arg)),+) -> R> for F
        where F: Fn($(natural_transform!(@ty $arg)),+) -> R + 'a,
              R: ArrayOutput + 'a {
            type Output = Box<dyn Fn($(natural_transform!(@ty $arg)),+) -> $output + 'a>;
            fn transform(self, options: $options) -> Self::Output {
                let adapter: Adapter<_, fn($(natural_transform!(@ty $arg)),+) -> R> = Adapter::new(self);
                let transformed = natural_transform!(@executor $call, core::$with_options(adapter, options));
                Box::new(move |$($arg),+| {
                    or_panic(<$output>::from_arrays(or_panic($call(&transformed, &[$($arg),+]))))
                })
            }
        }
    };
    (@ty $arg:ident) => { &Array };
    (@executor call_jit, $value:expr) => { NaturalJit::new($value) };
    (@executor call_values, $value:expr) => { $value };
}

macro_rules! natural_arity {
    ($count:expr; $($arg:ident),+) => {
        impl<F, R> JaxCallable for Adapter<F, fn($(natural_transform!(@ty $arg)),+) -> R>
        where F: Fn($(natural_transform!(@ty $arg)),+) -> R, R: ArrayOutput {
            fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                if args.len() != $count {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("expected {} array arguments, got {}", $count, args.len()),
                    )));
                }
                let mut arrays = args.iter().cloned().map(Array::from_core);
                $(let $arg = arrays.next().expect("checked argument count")?;)+
                (self.fun)($(&$arg),+).into_values()
            }
        }

        natural_transform!(JitTransform, jit_with_options, core::JitOptions, R, call_jit; $($arg),+);
        natural_transform!(GradTransform, grad_with_options, core::GradOptions, Array, call_values; $($arg),+);
        natural_transform!(ValueAndGradTransform, value_and_grad_with_options, core::GradOptions, (Array, Array), call_values; $($arg),+);
        natural_transform!(VmapTransform, vmap_with_options, core::VmapOptions, R, call_values; $($arg),+);
        natural_transform!(RematTransform, remat_with_options, core::RematOptions, R, call_values; $($arg),+);
        natural_transform!(CheckpointTransform, checkpoint_with_options, core::RematOptions, R, call_values; $($arg),+);
    };
}

natural_arity!(1; a);
natural_arity!(2; a, b);
natural_arity!(3; a, b, c);
natural_arity!(4; a, b, c, d);
natural_arity!(5; a, b, c, d, e);
natural_arity!(6; a, b, c, d, e, f);

/// Wrapper pairing a single function returning `(primal_out, vjp_fn)` with
/// `grad` / `value_and_grad` via [`core::custom_vjp`] (upstream `jax.custom_gradient`).
pub struct CustomGradient<F> {
    fun: F,
}

/// Construct a [`CustomGradient`] wrapper (upstream `jax.custom_gradient`).
pub fn custom_gradient<F>(fun: F) -> CustomGradient<F> {
    CustomGradient { fun }
}

impl<F> CustomGradient<F> {
    /// Invoke the primal output of the wrapped function, discarding its VJP pullback.
    pub fn call<Args, Out, Vjp>(&self, args: Args) -> Out
    where
        F: Fn(Args) -> (Out, Vjp),
    {
        (self.fun)(args).0
    }

    /// Invoke the wrapped function returning `(primal_out, vjp_fn)`.
    pub fn call_with_vjp<Args, Out, Vjp>(&self, args: Args) -> (Out, Vjp)
    where
        F: Fn(Args) -> (Out, Vjp),
    {
        (self.fun)(args)
    }
}

impl<F, Vjp> JaxCallable for CustomGradient<F>
where
    F: Fn(&[CoreIrValue]) -> (Vec<CoreIrValue>, Vjp),
    Vjp: FnOnce(&[CoreIrValue]) -> Vec<CoreIrValue>,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok((self.fun)(args).0)
    }

    fn custom_vjp_value_and_grad(
        &self,
        args: &[CoreIrValue],
        options: &core::GradOptions,
    ) -> Option<Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError>> {
        let cv = core::custom_vjp(|xs: &[CoreIrValue]| Ok((self.fun)(xs).0)).defvjp(
            |xs: &[CoreIrValue]| (self.fun)(xs),
            |vjp: Vjp, cts: &[CoreIrValue]| vjp(cts),
        );
        cv.custom_vjp_value_and_grad(args, options)
    }
}

fn custom_gradient_array_vjp<'a, F, Vjp>(
    fun: F,
) -> core::CustomVjp<
    impl Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> + 'a,
    impl Fn(&[CoreIrValue]) -> (Vec<CoreIrValue>, Vjp) + 'a,
    impl Fn(Vjp, &[CoreIrValue]) -> Vec<CoreIrValue> + 'a,
>
where
    F: Fn(&Array) -> (Array, Vjp) + 'a,
    Vjp: FnOnce(&Array) -> Array + 'a,
{
    let fun = Rc::new(fun);
    let fun_primal = Rc::clone(&fun);
    core::custom_vjp(move |args: &[CoreIrValue]| {
        if args.len() != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("expected 1 array argument, got {}", args.len()),
            )));
        }
        let x = Array::from_core(args[0].clone())?;
        (fun_primal)(&x).0.into_values()
    })
    .defvjp(
        move |args: &[CoreIrValue]| {
            let x = or_panic(Array::from_core(args[0].clone()));
            let (y, vjp) = (fun)(&x);
            (or_panic(y.into_values()), vjp)
        },
        |vjp: Vjp, cts: &[CoreIrValue]| {
            let g = or_panic(Array::from_core(cts[0].clone()));
            or_panic(vjp(&g).into_values())
        },
    )
}

impl<'a, F, Vjp> GradTransform<'a, fn(&Array) -> Array> for CustomGradient<F>
where
    F: Fn(&Array) -> (Array, Vjp) + 'a,
    Vjp: FnOnce(&Array) -> Array + 'a,
{
    type Output = Box<dyn Fn(&Array) -> Array + 'a>;

    fn transform(self, options: core::GradOptions) -> Self::Output {
        let transformed = core::grad_with_options(custom_gradient_array_vjp(self.fun), options);
        Box::new(move |x: &Array| {
            or_panic(Array::from_arrays(or_panic(call_values(&transformed, &[x]))))
        })
    }
}

impl<'a, F, Vjp> ValueAndGradTransform<'a, fn(&Array) -> Array> for CustomGradient<F>
where
    F: Fn(&Array) -> (Array, Vjp) + 'a,
    Vjp: FnOnce(&Array) -> Array + 'a,
{
    type Output = Box<dyn Fn(&Array) -> (Array, Array) + 'a>;

    fn transform(self, options: core::GradOptions) -> Self::Output {
        let transformed =
            core::value_and_grad_with_options(custom_gradient_array_vjp(self.fun), options);
        Box::new(move |x: &Array| {
            or_panic(<(Array, Array)>::from_arrays(or_panic(call_values(
                &transformed,
                &[x],
            ))))
        })
    }
}

struct RcUnaryCallable<F>(Rc<F>);

impl<F: Fn(&Array) -> Array> JaxCallable for RcUnaryCallable<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        if args.len() != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("expected 1 array argument, got {}", args.len()),
            )));
        }
        let x = Array::from_core(args[0].clone())?;
        (self.0)(&x).into_values()
    }
}

fn basis_array(
    shape: &[usize],
    dtype: DType,
    index: Option<usize>,
) -> Result<CoreIrValue, CoreIrError> {
    let size: usize = shape.iter().product();
    let storage = match dtype {
        DType::Float64 => {
            let mut data = vec![0.0_f64; size];
            if let Some(i) = index {
                data[i] = 1.0;
            }
            HostStorage::F64(data)
        }
        DType::Float32 => {
            let mut data = vec![0.0_f32; size];
            if let Some(i) = index {
                data[i] = 1.0;
            }
            HostStorage::F32(data)
        }
        DType::Complex64 => {
            let mut data = vec![num_complex::Complex32::new(0.0, 0.0); size];
            if let Some(i) = index {
                data[i] = num_complex::Complex32::new(1.0, 0.0);
            }
            HostStorage::C64(data)
        }
        DType::Complex128 => {
            let mut data = vec![num_complex::Complex64::new(0.0, 0.0); size];
            if let Some(i) = index {
                data[i] = num_complex::Complex64::new(1.0, 0.0);
            }
            HostStorage::C128(data)
        }
        other => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("jacobian requires floating or complex dtype, got {other}"),
            )));
        }
    };
    Ok(Arc::new(
        HostArray::from_storage(shape.to_vec(), storage)
            .map_err(|e| runtime_error(e.to_string()))?,
    ) as CoreIrValue)
}

/// Jacobian of `fun` evaluated via reverse-mode AD (`core::vjp`), returning an
/// `Array` with shape `[...out_shape, ...in_shape]`.
pub fn jacrev<'a, F>(fun: F) -> Box<dyn Fn(&Array) -> Array + 'a>
where
    F: Fn(&Array) -> Array + 'a,
{
    let fun = Rc::new(fun);
    Box::new(move |x: &Array| {
        or_panic((|| {
            let x_val = x.to_core()?;
            let in_shape = x.shape().to_vec();
            let (out_primals, pullback) = core::vjp(RcUnaryCallable(Rc::clone(&fun)), &[x_val])?;
            let y = Array::from_core(
                out_primals
                    .into_iter()
                    .next()
                    .ok_or_else(|| output_error(1, 0))?,
            )?;
            let out_shape = y.shape().to_vec();
            let out_dtype = y.dtype();
            let out_size = y.size();
            let jac_shape: Vec<usize> = out_shape.iter().chain(&in_shape).copied().collect();
            if out_size == 0 {
                return Array::from_core(basis_array(&jac_shape, x.dtype(), None)?);
            }
            if out_shape.is_empty() {
                let one = basis_array(&[], out_dtype, Some(0))?;
                let mut grads = pullback.call1(&one)?;
                return Array::from_core(grads.pop().ok_or_else(|| output_error(1, 0))?);
            }
            let mut rows = Vec::with_capacity(out_size);
            for i in 0..out_size {
                let ct = basis_array(&out_shape, out_dtype, Some(i))?;
                let mut grads = pullback.call1(&ct)?;
                rows.push(grads.pop().ok_or_else(|| output_error(1, 0))?);
            }
            let stacked = lax_numpy::stack(&rows, 0)?;
            let jac_isize: Vec<isize> = jac_shape.iter().map(|&d| d as isize).collect();
            Array::from_core(lax_numpy::reshape(&stacked, &jac_isize)?)
        })())
    })
}

/// Jacobian of `fun` evaluated via forward-mode AD (`core::jvp`), returning an
/// `Array` with shape `[...out_shape, ...in_shape]`.
pub fn jacfwd<'a, F>(fun: F) -> Box<dyn Fn(&Array) -> Array + 'a>
where
    F: Fn(&Array) -> Array + 'a,
{
    let fun = Rc::new(fun);
    Box::new(move |x: &Array| {
        or_panic((|| {
            let x_val = x.to_core()?;
            let in_shape = x.shape().to_vec();
            let in_dtype = x.dtype();
            let in_size = x.size();
            if in_size == 0 {
                let y = fun(x);
                let jac_shape: Vec<usize> = y.shape().iter().chain(&in_shape).copied().collect();
                return Array::from_core(basis_array(&jac_shape, y.dtype(), None)?);
            }
            if in_shape.is_empty() {
                let one = basis_array(&[], in_dtype, Some(0))?;
                let (_, mut tangents) =
                    core::jvp(RcUnaryCallable(Rc::clone(&fun)), &[x_val], &[one])?;
                return Array::from_core(tangents.pop().ok_or_else(|| output_error(1, 0))?);
            }
            let mut cols = Vec::with_capacity(in_size);
            let mut out_shape = Vec::new();
            for j in 0..in_size {
                let tangent = basis_array(&in_shape, in_dtype, Some(j))?;
                let (primals_out, mut tangents_out) = core::jvp(
                    RcUnaryCallable(Rc::clone(&fun)),
                    std::slice::from_ref(&x_val),
                    &[tangent],
                )?;
                if j == 0 {
                    let y = Array::from_core(
                        primals_out
                            .into_iter()
                            .next()
                            .ok_or_else(|| output_error(1, 0))?,
                    )?;
                    out_shape = y.shape().to_vec();
                }
                cols.push(tangents_out.pop().ok_or_else(|| output_error(1, 0))?);
            }
            let stacked = lax_numpy::stack(&cols, -1)?;
            let jac_isize: Vec<isize> = out_shape
                .iter()
                .chain(&in_shape)
                .map(|&d| d as isize)
                .collect();
            Array::from_core(lax_numpy::reshape(&stacked, &jac_isize)?)
        })())
    })
}

/// Alias of [`jacrev`] matching `jax.jacobian`.
pub fn jacobian<'a, F>(fun: F) -> Box<dyn Fn(&Array) -> Array + 'a>
where
    F: Fn(&Array) -> Array + 'a,
{
    jacrev(fun)
}

/// Hessian of `fun` via forward-over-reverse AD (`jacfwd(jacrev(fun))`).
pub fn hessian<'a, F>(fun: F) -> Box<dyn Fn(&Array) -> Array + 'a>
where
    F: Fn(&Array) -> Array + 'a,
{
    let rev = jacrev(fun);
    jacfwd(move |x| rev(x))
}

#[cfg(test)]
mod tests {
    use super::normalize_reductions;

    #[test]
    fn legacy_reduction_descriptor_serializes_a_native_region() {
        let text = "    %v1 = stablehlo.reduce %arg0 {dimensions = dense<[0, 1]> : tensor<2xi64>, reducer = \"sum\"} : tensor<2x3xf32> -> tensor<f32>";
        let normalized = normalize_reductions(text).unwrap();
        assert!(normalized.contains("stablehlo.constant dense<0.0> : tensor<f32>"));
        assert!(normalized.contains("\"stablehlo.reduce\"(%arg0, %__jax_reduce_init_0)"));
        assert!(normalized.contains("stablehlo.add %lhs, %rhs : tensor<f32>"));
        assert!(normalized.contains("dimensions = array<i64: 0, 1>"));
        assert!(!normalized.contains("reducer ="));
        assert!(normalize_reductions("%v = stablehlo.reduce broken").is_err());
    }

    #[test]
    fn valid_stablehlo_reduce_passes_through_unchanged() {
        let valid = "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n    %v1 = \"stablehlo.reduce\"(%arg0, %init) ({\n    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n      %reduced = stablehlo.add %lhs, %rhs : tensor<f32>\n      stablehlo.return %reduced : tensor<f32>\n    }) {dimensions = array<i64: 0>} : (tensor<3xf32>, tensor<f32>) -> tensor<f32>\n";
        assert_eq!(normalize_reductions(valid).unwrap(), valid);
    }

    #[test]
    fn legacy_bool_bitwise_reductions_use_boolean_identities() {
        for (reducer, identity) in [("and", "true"), ("or", "false"), ("xor", "false")] {
            let text = format!(
                "    %v1 = stablehlo.reduce %arg0 {{dimensions = dense<[0]> : tensor<1xi64>, reducer = \"{reducer}\"}} : tensor<4xi1> -> tensor<i1>"
            );
            let normalized = normalize_reductions(&text).unwrap();
            let expected = format!("stablehlo.constant dense<{identity}> : tensor<i1>");
            assert!(normalized.contains(&expected), "{normalized}");
            assert!(
                normalized.contains(&format!("stablehlo.{reducer} %lhs, %rhs : tensor<i1>")),
                "{normalized}"
            );
        }
    }

    #[test]
    fn legacy_unsigned_and_reduction_uses_unsigned_max_identity() {
        let text = "    %v1 = stablehlo.reduce %arg0 {dimensions = dense<[0]> : tensor<1xi64>, reducer = \"and\"} : tensor<4xui8> -> tensor<ui8>";
        let normalized = normalize_reductions(text).unwrap();
        assert!(
            normalized.contains("stablehlo.constant dense<255> : tensor<ui8>"),
            "{normalized}"
        );
        assert!(!normalized.contains("dense<-1>"), "{normalized}");
    }

    #[test]
    fn phase2_ad_and_batching_regressions() {
        use crate::_src::api::{
            GradOptions, JaxCallable, grad, jvp, value_and_grad_with_options, vmap,
        };
        use crate::_src::core::{CoreIrError, CoreIrValue, JaxprParams};
        use crate::_src::host_array::{HostArray, HostStorage};
        use crate::_src::lax::eval::eval_primitive_host;
        use crate::_src::lax::lax;
        use std::sync::Arc;

        let f32_scalar = |v: f32| -> CoreIrValue {
            Arc::new(HostArray::from_storage(vec![], HostStorage::F32(vec![v])).unwrap())
        };
        let to_f32 = |v: &CoreIrValue| -> Vec<f32> {
            match v.downcast_ref::<HostArray>().unwrap().storage() {
                HostStorage::F32(xs) => xs.clone(),
                other => panic!("expected F32, got {other:?}"),
            }
        };

        // 1. jvp(abs, [0.0], [1.0]) == 1.0 (not 0.0)
        let abs_fn = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(lax::abs_p(), args, JaxprParams::default())
        };
        let (_, tangents) = jvp(abs_fn, &[f32_scalar(0.0)], &[f32_scalar(1.0)]).unwrap();
        assert_eq!(to_f32(&tangents[0]), vec![1.0]);

        // 2. jvp(|y| 0.0^y, [2.0], [1.0]) == 0.0 and jvp(|x| x^0.0, [0.0], [1.0]) == 0.0
        let pow_zero_base = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(
                lax::pow_p(),
                &[f32_scalar(0.0), Arc::clone(&args[0])],
                JaxprParams::default(),
            )
        };
        let (_, tangents) = jvp(pow_zero_base, &[f32_scalar(2.0)], &[f32_scalar(1.0)]).unwrap();
        assert_eq!(to_f32(&tangents[0]), vec![0.0]);
        let pow_zero_exp = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(
                lax::pow_p(),
                &[Arc::clone(&args[0]), f32_scalar(0.0)],
                JaxprParams::default(),
            )
        };
        let (_, tangents) = jvp(pow_zero_exp, &[f32_scalar(0.0)], &[f32_scalar(1.0)]).unwrap();
        assert_eq!(to_f32(&tangents[0]), vec![0.0]);

        // 2b. clamp JVP matches lax.py:8724-8732 (strict bounds on x, min < max on lo)
        let clamp_fn = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(lax::clamp_p(), args, JaxprParams::default())
        };
        let (_, t) = jvp(
            clamp_fn,
            &[f32_scalar(1.0), f32_scalar(1.0), f32_scalar(3.0)],
            &[f32_scalar(0.0), f32_scalar(1.0), f32_scalar(0.0)],
        )
        .unwrap();
        assert_eq!(to_f32(&t[0]), vec![0.0]);
        let (_, t) = jvp(
            clamp_fn,
            &[f32_scalar(5.0), f32_scalar(2.0), f32_scalar(3.0)],
            &[f32_scalar(1.0), f32_scalar(0.0), f32_scalar(0.0)],
        )
        .unwrap();
        assert_eq!(to_f32(&t[0]), vec![0.0]);

        // 3. grad(max(x, 0.0)) matches JAX 0.12.1 `_balanced_cmp` (0.5 at tie, 0.0 at NaN)
        let max_zero = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(
                lax::max_p(),
                &[Arc::clone(&args[0]), f32_scalar(0.0)],
                JaxprParams::default(),
            )
        };
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(2.0)).unwrap()), vec![1.0]);
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(-2.0)).unwrap()), vec![0.0]);
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(0.0)).unwrap()), vec![0.5]);
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(f32::NAN)).unwrap()), vec![0.0]);

        // 3b. grad(nn::relu) matches jax/_src/nn/functions.py:105 (0.0 at 0.0 and NaN)
        let nn_relu = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            Ok(vec![
                crate::_src::nn::functions::relu(&args[0]).map_err(CoreIrError::Source)?,
            ])
        };
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(2.0)).unwrap()), vec![1.0]);
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(-2.0)).unwrap()), vec![0.0]);
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(0.0)).unwrap()), vec![0.0]);
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(f32::NAN)).unwrap()), vec![0.0]);

        // 4. value_and_grad(has_aux=true) preserves aux and skips Zero cotangent in backward_pass3
        let with_aux = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            let x = Arc::clone(&args[0]);
            let y = eval_primitive_host(
                lax::mul_p(),
                &[Arc::clone(&x), Arc::clone(&x)],
                JaxprParams::default(),
            )?
            .pop()
            .unwrap();
            let aux = eval_primitive_host(
                lax::add_p(),
                &[x, f32_scalar(10.0)],
                JaxprParams::default(),
            )?
            .pop()
            .unwrap();
            Ok(vec![y, aux])
        };
        let vag = value_and_grad_with_options(with_aux, GradOptions::new().with_has_aux(true));
        let (val, aux, grads) = vag.call_with_aux(&[f32_scalar(3.0)]).unwrap();
        assert_eq!(to_f32(&val), vec![9.0]);
        assert_eq!(aux.len(), 1);
        assert_eq!(to_f32(&aux[0]), vec![13.0]);
        assert_eq!(to_f32(&grads[0]), vec![6.0]);
        let packed = vag.call_values(&[f32_scalar(3.0)]).unwrap();
        assert_eq!(packed.len(), 3);
        assert_eq!(to_f32(&packed[0]), vec![9.0]);
        assert_eq!(to_f32(&packed[1]), vec![13.0]);
        assert_eq!(to_f32(&packed[2]), vec![6.0]);

        // 5. vmap over reduce_max and rev
        let mat: CoreIrValue = Arc::new(
            HostArray::from_storage(vec![2, 3], HostStorage::F32(vec![1.0, 5.0, 2.0, 9.0, 3.0, 4.0]))
                .unwrap(),
        );
        let row_max = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            Ok(vec![lax::reduce_max(&args[0], &[0])?])
        };
        assert_eq!(to_f32(&vmap(row_max).call1(&mat).unwrap()), vec![5.0, 9.0]);

        let row_rev = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            let params = JaxprParams::default();
            params.write().expect("params lock").insert(
                "dimensions".to_owned(),
                Arc::new(crate::_src::tree_util::RustTreeTuple(vec![Arc::new(
                    num_bigint::BigInt::from(0),
                ) as crate::_src::tree_util::RustTreeValue])) as CoreIrValue,
            );
            eval_primitive_host(lax::rev_p(), args, params)
        };
        assert_eq!(
            to_f32(&vmap(row_rev).call1(&mat).unwrap()),
            vec![2.0, 5.0, 1.0, 4.0, 3.0, 9.0]
        );
    }

    #[test]
    fn jacobian_and_hessian_array_api() {
        use crate::numpy as jnp;
        use crate::{hessian, jacfwd, jacobian, jacrev};

        let close = |actual: &[f32], expected: &[f32], tol: f32| {
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
                assert!((a - e).abs() <= tol, "idx {i}: actual={a} expected={e}");
            }
        };

        // Vector -> Vector: f(x) = [x0^2 + x0*x1, 3*x0 + x1^2]
        // J(x) = [[2*x0 + x1, x0], [3, 2*x1]]; at x = [2, 5]: [[9, 2], [3, 10]]
        let f = |x: &crate::Array| {
            let w = jnp::array([[2.0_f32, 0.0], [0.0, 1.0]]);
            let lin = jnp::matmul(&w, x);
            jnp::add(&jnp::multiply(x, x), &lin)
        };
        let x = jnp::array([2.0_f32, 5.0]);
        // f(x) = [x0^2 + 2*x0, x1^2 + x1] => J = [[2*x0 + 2, 0], [0, 2*x1 + 1]] = [[6, 0], [0, 11]]
        let jr = jacrev(f)(&x);
        let jf = jacfwd(f)(&x);
        let jb = jacobian(f)(&x);
        assert_eq!(jr.shape(), &[2, 2]);
        assert_eq!(jf.shape(), &[2, 2]);
        assert_eq!(jb.shape(), &[2, 2]);
        close(&jr.as_f32_vec().unwrap(), &[6.0, 0.0, 0.0, 11.0], 1e-4);
        close(&jf.as_f32_vec().unwrap(), &[6.0, 0.0, 0.0, 11.0], 1e-4);
        close(&jb.as_f32_vec().unwrap(), &[6.0, 0.0, 0.0, 11.0], 1e-4);

        // Non-diagonal vector -> vector: f(x) = A @ (x * x)
        let a_mat = jnp::array([[1.0_f32, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let g = move |x: &crate::Array| jnp::matmul(&a_mat, &jnp::multiply(x, x));
        // J[i, j] = A[i, j] * 2 * x[j]; at x = [2, 3]: [[4, 12], [12, 24], [20, 36]]
        let xv = jnp::array([2.0_f32, 3.0]);
        let g_jr = jacrev(&g)(&xv);
        let g_jf = jacfwd(&g)(&xv);
        assert_eq!(g_jr.shape(), &[3, 2]);
        assert_eq!(g_jf.shape(), &[3, 2]);
        let expected_g = [4.0, 12.0, 12.0, 24.0, 20.0, 36.0];
        close(&g_jr.as_f32_vec().unwrap(), &expected_g, 1e-4);
        close(&g_jf.as_f32_vec().unwrap(), &expected_g, 1e-4);

        // Scalar -> Scalar: f(x) = x^3 => f'(3) = 27, f''(3) = 18
        let cube = |x: &crate::Array| jnp::multiply(&jnp::multiply(x, x), x);
        let s = jnp::array(3.0_f32);
        assert_eq!(jacrev(cube)(&s).shape(), &[] as &[usize]);
        close(&jacrev(cube)(&s).as_f32_vec().unwrap(), &[27.0], 1e-4);
        close(&jacfwd(cube)(&s).as_f32_vec().unwrap(), &[27.0], 1e-4);
        assert_eq!(hessian(cube)(&s).shape(), &[] as &[usize]);
        close(&hessian(cube)(&s).as_f32_vec().unwrap(), &[18.0], 1e-4);

        // Hessian of non-diagonal quadratic: f(x) = x^T Q x with Q = [[2, 1], [1, 3]]
        // H = Q + Q^T = [[4, 2], [2, 6]]
        let q = jnp::array([[2.0_f32, 1.0], [1.0, 3.0]]);
        let quad = move |x: &crate::Array| jnp::dot(x, &jnp::matmul(&q, x));
        let h = hessian(quad)(&jnp::array([1.0_f32, -2.0]));
        assert_eq!(h.shape(), &[2, 2]);
        close(&h.as_f32_vec().unwrap(), &[4.0, 2.0, 2.0, 6.0], 1e-4);
    }

    #[test]
    fn scipy_array_wrappers_smoke() {
        use crate::numpy as jnp;
        use crate::scipy::{fft, integrate, linalg, ndimage, signal};

        let v = jnp::array([1.0_f32, 2.0, 3.0, 4.0]);
        let d = fft::dct(&v, 2, None, -1, Some("ortho"));
        let r = fft::idct(&d, 2, None, -1, Some("ortho"));
        assert_eq!(r.shape(), &[4]);
        let ds = fft::dst(&v, 2, None, -1, Some("ortho"));
        let rs = fft::idst(&ds, 2, None, -1, Some("ortho"));
        assert_eq!(rs.shape(), &[4]);

        let m2 = jnp::array([[1.0_f32, 2.0], [3.0, 4.0]]);
        assert_eq!(fft::idctn(&fft::dctn(&m2, 2, None, None, Some("ortho")), 2, None, None, Some("ortho")).shape(), &[2, 2]);
        assert_eq!(fft::idstn(&fft::dstn(&m2, 2, None, None, Some("ortho")), 2, None, None, Some("ortho")).shape(), &[2, 2]);

        let k = jnp::array([1.0_f32, 2.0]);
        assert_eq!(signal::convolve(&v, &k, "same").shape(), &[4]);
        assert_eq!(signal::correlate(&v, &k, "same").shape(), &[4]);

        let trap1 = integrate::trapezoid(&v, None, 1.0, -1);
        assert_eq!(trap1.shape(), &[] as &[usize]);
        let xs = jnp::array([0.0_f32, 1.0, 2.0, 3.0]);
        let trap2 = integrate::trapezoid(&v, Some(&xs), 1.0, -1);
        assert_eq!(trap2.shape(), &[] as &[usize]);

        let tri = jnp::array([[2.0_f32, 0.0], [1.0, 4.0]]);
        let rhs = jnp::array([4.0_f32, 10.0]);
        assert_eq!(linalg::solve_triangular(&tri, &rhs, true, false, false).shape(), &[2]);

        let spd = jnp::array([[4.0_f32, 1.0], [1.0, 3.0]]);
        let (p, l, u) = linalg::lu(&spd);
        assert_eq!((p.shape(), l.shape(), u.shape()), (&[2, 2][..], &[2, 2][..], &[2, 2][..]));
        let (pl, u2) = linalg::lu_permute_l(&spd);
        assert_eq!((pl.shape(), u2.shape()), (&[2, 2][..], &[2, 2][..]));
        let (q, r_qr) = linalg::qr(&spd, "full", false);
        assert_eq!((q.unwrap().shape(), r_qr.shape()), (&[2, 2][..], &[2, 2][..]));
        let (w, vecs) = linalg::eigh(&spd, None, true, false);
        assert_eq!((w.shape(), vecs.unwrap().shape()), (&[2][..], &[2, 2][..]));
        let (su, ss, svh) = linalg::svd(&spd, true, true);
        assert_eq!((su.unwrap().shape(), ss.shape(), svh.unwrap().shape()), (&[2, 2][..], &[2][..], &[2, 2][..]));

        let coords = jnp::array([0.5_f32, 1.5]);
        assert_eq!(ndimage::map_coordinates(&v, &coords, 1, "nearest", 0.0).shape(), &[2]);
        let cy = jnp::array([0.0_f32, 1.0]);
        let cx = jnp::array([0.0_f32, 1.0]);
        assert_eq!(ndimage::map_coordinates_nd(&m2, &[cy, cx], 1, "nearest", 0.0).shape(), &[2]);
    }

    #[test]
    fn device_get_block_until_ready_and_array_trace_ad_helpers() {
        use crate::_src::array::Array as NativeArray;
        use crate::_src::dtypes::DType;
        use crate::_src::host_array::{HostArray, HostStorage};
        use crate::numpy as jnp;
        use crate::{
            Array, block_until_ready, device_get, eval_shape_array, jvp_array, make_jaxpr_array,
            vjp_array,
        };

        // 1. Both `&jax::Array` and `&jax::_src::array::Array` work with identical return types.
        let host = HostArray::from_vec_f32(vec![1.0, 2.0, 3.0]);
        let pub_arr = Array::from_host(host.clone());
        let native_arr = NativeArray::from_host(host);
        block_until_ready(&pub_arr).unwrap();
        block_until_ready(&native_arr).unwrap();
        assert_eq!(
            device_get(&pub_arr).unwrap().storage(),
            &HostStorage::F32(vec![1.0, 2.0, 3.0])
        );
        assert_eq!(
            device_get(&native_arr).unwrap().storage(),
            &HostStorage::F32(vec![1.0, 2.0, 3.0])
        );
        let f_pub: fn(&Array) -> Result<HostArray, crate::_src::core::CoreIrError> = device_get;
        let f_nat: fn(&NativeArray) -> Result<HostArray, crate::_src::core::CoreIrError> =
            device_get;
        assert_eq!(f_pub(&pub_arr).unwrap().shape(), f_nat(&native_arr).unwrap().shape());

        // 2. jvp_array: f(x) = x^2 at x=[2, 3], t=[1, 4] => y=[4, 9], dy=[4, 24]
        let x = jnp::array([2.0_f32, 3.0]);
        let t = jnp::array([1.0_f32, 4.0]);
        let (y, dy): (Array, Array) = jvp_array(|xs| &xs[0] * &xs[0], &[&x], &[&t]).unwrap();
        assert_eq!(y.as_f32_vec().unwrap(), vec![4.0, 9.0]);
        assert_eq!(dy.as_f32_vec().unwrap(), vec![4.0, 24.0]);

        // 3. vjp_array: f(x, y) = x * y + x at x=[2, 3], y=[4, 5], ct=[1, 1] => dx=[5, 6], dy=[2, 3]
        let y_in = jnp::array([4.0_f32, 5.0]);
        let (out, vjp_fn): (Array, _) =
            vjp_array(|xs| &xs[0] * &xs[1] + &xs[0], &[&x, &y_in]).unwrap();
        assert_eq!(out.as_f32_vec().unwrap(), vec![10.0, 18.0]);
        let ct = jnp::array([1.0_f32, 1.0]);
        let grads = vjp_fn(&[&ct]).unwrap();
        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].as_f32_vec().unwrap(), vec![5.0, 6.0]);
        assert_eq!(grads[1].as_f32_vec().unwrap(), vec![2.0, 3.0]);

        // 4. eval_shape_array & make_jaxpr_array accept both `&Array` and `ShapedArray`.
        let a = jnp::array([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let b = jnp::array([[1.0_f32, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let shapes = eval_shape_array(|xs| jnp::matmul(&xs[0], &xs[1]), &[&a, &b]).unwrap();
        assert_eq!(shapes.len(), 1);
        assert_eq!(shapes[0].dtype(), DType::Float32);
        assert_eq!(shapes[0].shape().len(), 2);

        let jaxpr = make_jaxpr_array(
            |xs| {
                // Traced Array returns ConcretizationTypeError instead of panicking via Deref.
                assert!(device_get(&xs[0]).is_err());
                assert!(block_until_ready(&xs[0]).is_err());
                &xs[0] + &xs[1]
            },
            &[x.shaped_array(), y_in.shaped_array()],
        )
        .unwrap();
        assert_eq!(jaxpr.eqns().read().unwrap().len(), 1);
    }

    #[test]
    fn shard_map_default_device_and_custom_gradient_top_level() {
        use crate::numpy as jnp;
        use crate::{
            Array, ShardMapOptions, current_default_device, custom_gradient, default_device, grad,
            shard_map, value_and_grad,
        };

        // 1. Top-level jax::shard_map re-export
        let sm = shard_map(|x: &Array| x * 2.0f32, ShardMapOptions::default());
        let x = jnp::array([1.0f32, 2.0, 3.0]);
        assert_eq!(sm.apply(&x).as_f32_vec().unwrap(), vec![2.0, 4.0, 6.0]);

        // 2. jax::default_device thread-local scope
        assert!(current_default_device().is_none());
        let inner = default_device(None, || {
            assert!(current_default_device().is_none());
            42
        });
        assert_eq!(inner, 42);
        if let Ok(backend) = crate::default_cpu_backend() {
            if let Ok(devs) = crate::local_devices(&backend) {
                if let Some(dev) = devs.into_iter().next() {
                    let expected_ptr = dev.as_ptr();
                    default_device(dev, || {
                        assert_eq!(
                            current_default_device().expect("installed default device").as_ptr(),
                            expected_ptr
                        );
                        default_device(None, || {
                            assert!(current_default_device().is_none());
                        });
                        assert_eq!(
                            current_default_device().expect("restored default device").as_ptr(),
                            expected_ptr
                        );
                    });
                    assert!(current_default_device().is_none());
                }
            }
        }

        // 3. jax::custom_gradient with Array-facing grad & value_and_grad
        let f = custom_gradient(|a: &Array| {
            let y = a * a;
            let saved = a.clone();
            (y, move |g: &Array| g * (&saved * 10.0f32))
        });
        let s = jnp::array(3.0f32);
        assert_eq!(f.call(&s).as_f32_vec().unwrap(), vec![9.0]);
        let g = grad(f)(&s);
        assert_eq!(g.as_f32_vec().unwrap(), vec![30.0]);

        let f2 = custom_gradient(|a: &Array| {
            let y = a + 5.0f32;
            (y, |g: &Array| g * 7.0f32)
        });
        let (val, gr) = value_and_grad(f2)(&s);
        assert_eq!(val.as_f32_vec().unwrap(), vec![8.0]);
        assert_eq!(gr.as_f32_vec().unwrap(), vec![7.0]);

        // 4. jax::custom_gradient with CoreIrValue-facing grad
        let f_core = custom_gradient(|args: &[crate::_src::core::CoreIrValue]| {
            let y = crate::_src::lax::lax::mul(&args[0], &args[0]).unwrap();
            let saved = args[0].clone();
            (vec![y], move |cts: &[crate::_src::core::CoreIrValue]| {
                let scale = jnp::array(5.0f32).to_core().unwrap();
                let prod = crate::_src::lax::lax::mul(&saved, &scale).unwrap();
                vec![crate::_src::lax::lax::mul(&cts[0], &prod).unwrap()]
            })
        });
        let sc = s.to_core().unwrap();
        let gc = grad(f_core).call1(&sc).unwrap();
        assert_eq!(Array::from_core(gc).unwrap().as_f32_vec().unwrap(), vec![15.0]);
    }
}
