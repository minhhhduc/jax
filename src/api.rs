//! Public callable adapters over the existing tracing, AD, batching and PJRT APIs.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use jaxlib::pjrt_executable::PjrtLoadedExecutable;

use crate::_src::api::{self as core, JaxCallable};
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::Array;
use crate::array::or_panic;

static CACHE_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Clear executable caches belonging to both public and legacy transforms.
pub fn clear_caches() {
    CACHE_GENERATION.fetch_add(1, Ordering::AcqRel);
    core::clear_caches();
}

thread_local! {
    static DISABLE_JIT_DEPTH: Cell<usize> = const { Cell::new(0) };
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
}

struct NaturalJit<C> {
    fun: core::JitFn<C>,
    cache: RefCell<(u64, HashMap<CacheKey, CachedExecutable>)>,
}

impl<C> NaturalJit<C> {
    fn new(fun: core::JitFn<C>) -> Self {
        Self {
            fun,
            cache: RefCell::new((CACHE_GENERATION.load(Ordering::Acquire), HashMap::new())),
        }
    }
}

fn call_jit<C: JaxCallable>(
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
    let device = match selected_device {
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
    let key = (
        client.as_ptr() as usize,
        device.as_ptr() as usize,
        args.iter()
            .map(|arg| (arg.shape().to_vec(), arg.dtype()))
            .collect(),
    );
    let mut cache = fun.cache.borrow_mut();
    let generation = CACHE_GENERATION.load(Ordering::Acquire);
    if cache.0 != generation {
        cache.0 = generation;
        cache.1.clear();
    }
    if !cache.1.contains_key(&key) {
        let avals = args
            .iter()
            .map(|arg| arg.shaped_array())
            .collect::<Vec<_>>();
        let (jaxpr, constants) = fun.fun.trace(&avals)?;
        let options = fun.fun.options();
        let text = crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo(
            options.module_name.as_deref().unwrap_or("jit_fn"),
            &jaxpr,
        )?;
        let text = normalize_reductions(&text)?;
        let serialized = options
            .compile_options
            .map(|options| options.serialize())
            .unwrap_or_default();
        let executable = crate::_src::compiler::compile_stablehlo(&client, &text, &serialized)
            .map_err(|err| runtime_error(format!("PJRT compile error: {err}")))?;
        let constants = constants
            .iter()
            .map(|value| {
                let host = crate::_src::lax::eval::value_as_host_array(value)?;
                core::device_put(&client, &device, &host)
            })
            .collect::<Result<Vec<_>, CoreIrError>>()?;
        cache.1.insert(
            key.clone(),
            CachedExecutable {
                executable,
                constants,
            },
        );
    }
    let entry = cache.1.get(&key).expect("inserted compiled executable");
    let staged = args
        .iter()
        .map(|arg| {
            if arg.is_on_device() {
                Ok(None)
            } else {
                core::device_put(&client, &device, &arg.to_host()?).map(Some)
            }
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let mut native = entry.constants.iter().collect::<Vec<_>>();
    for (arg, staged) in args.iter().zip(&staged) {
        native.push(
            staged
                .as_ref()
                .or_else(|| arg.as_native())
                .expect("concrete input"),
        );
    }
    crate::_src::dispatch::execute_compiled(&entry.executable, &native, Some(&device))
        .map(|arrays| arrays.into_iter().map(Array::from_native).collect())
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
            "and" => ("and", "-1"),
            "or" => ("or", "0"),
            "xor" => ("xor", "0"),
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
}
