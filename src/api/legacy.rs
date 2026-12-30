use super::*;
use super::transforms::*;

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

fn validate_jacobian_dtype(dtype: DType) -> Result<(), CoreIrError> {
    if matches!(
        dtype,
        DType::Float16
            | DType::Bfloat16
            | DType::Float32
            | DType::Float64
            | DType::Complex64
            | DType::Complex128
    ) {
        Ok(())
    } else {
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("jacobian requires floating or complex dtype, got {dtype}"),
        )))
    }
}

fn put_basis_on_device<T: PjrtElement>(
    device: &PjrtDevice,
    shape: &[usize],
    index: Option<usize>,
    zero: T,
    one: T,
) -> Result<CoreIrValue, CoreIrError> {
    let size: usize = shape.iter().product();
    let mut data = vec![zero; size];
    if let Some(i) = index {
        data[i] = one;
    }
    let host = ArrayD::from_shape_vec(ndarray::IxDyn(shape), data)
        .map_err(|e| runtime_error(e.to_string()))?;
    let client = device.client();
    let arr = core::device_put(&client, device, host.view())?;
    Ok(Arc::new(arr) as CoreIrValue)
}

fn basis_array(
    shape: &[usize],
    dtype: DType,
    index: Option<usize>,
    device: Option<&PjrtDevice>,
    traced_eye: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    validate_jacobian_dtype(dtype)?;
    if let Some(dev) = device {
        return match dtype {
            DType::Float64 => put_basis_on_device(dev, shape, index, 0.0_f64, 1.0_f64),
            DType::Float32 => put_basis_on_device(dev, shape, index, 0.0_f32, 1.0_f32),
            DType::Float16 | DType::Bfloat16 => {
                let base = put_basis_on_device(dev, shape, index, 0.0_f32, 1.0_f32)?;
                lax_numpy::astype(&base, dtype)
            }
            DType::Complex64 => put_basis_on_device(
                dev,
                shape,
                index,
                num_complex::Complex32::new(0.0, 0.0),
                num_complex::Complex32::new(1.0, 0.0),
            ),
            DType::Complex128 => put_basis_on_device(
                dev,
                shape,
                index,
                num_complex::Complex64::new(0.0, 0.0),
                num_complex::Complex64::new(1.0, 0.0),
            ),
            _ => unreachable!("validated above"),
        };
    }
    let Some(i) = index else {
        return crate::_src::lax::lax::empty(shape, dtype);
    };
    let size: usize = shape.iter().product();
    let target: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
    let row = match traced_eye {
        Some(eye) => crate::_src::lax::lax::slice(eye, &[i, 0], &[i + 1, size], None)?,
        None => {
            let eye = lax_numpy::eye(size, dtype)?;
            if size == 1 {
                eye
            } else {
                crate::_src::lax::lax::slice(&eye, &[i, 0], &[i + 1, size], None)?
            }
        }
    };
    lax_numpy::reshape(&row, &target)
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
            let device = x
                .as_native()
                .map(|native| native.device())
                .transpose()?
                .flatten();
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
                return Array::from_core(basis_array(
                    &jac_shape,
                    x.dtype(),
                    None,
                    device.as_ref(),
                    None,
                )?);
            }
            if out_shape.is_empty() {
                let one = basis_array(&[], out_dtype, Some(0), device.as_ref(), None)?;
                let mut grads = pullback.call1(&one)?;
                return Array::from_core(grads.pop().ok_or_else(|| output_error(1, 0))?);
            }
            let traced_eye = if device.is_none() {
                validate_jacobian_dtype(out_dtype)?;
                Some(lax_numpy::eye(out_size, out_dtype)?)
            } else {
                None
            };
            let mut rows = Vec::with_capacity(out_size);
            for i in 0..out_size {
                let ct = basis_array(
                    &out_shape,
                    out_dtype,
                    Some(i),
                    device.as_ref(),
                    traced_eye.as_ref(),
                )?;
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
            let device = x
                .as_native()
                .map(|native| native.device())
                .transpose()?
                .flatten();
            let in_shape = x.shape().to_vec();
            let in_dtype = x.dtype();
            let in_size = x.size();
            if in_size == 0 {
                let y = fun(x);
                let jac_shape: Vec<usize> = y.shape().iter().chain(&in_shape).copied().collect();
                return Array::from_core(basis_array(
                    &jac_shape,
                    y.dtype(),
                    None,
                    device.as_ref(),
                    None,
                )?);
            }
            if in_shape.is_empty() {
                let one = basis_array(&[], in_dtype, Some(0), device.as_ref(), None)?;
                let (_, mut tangents) =
                    core::jvp(RcUnaryCallable(Rc::clone(&fun)), &[x_val], &[one])?;
                return Array::from_core(tangents.pop().ok_or_else(|| output_error(1, 0))?);
            }
            let traced_eye = if device.is_none() {
                validate_jacobian_dtype(in_dtype)?;
                Some(lax_numpy::eye(in_size, in_dtype)?)
            } else {
                None
            };
            let mut cols = Vec::with_capacity(in_size);
            let mut out_shape = Vec::new();
            for j in 0..in_size {
                let tangent = basis_array(
                    &in_shape,
                    in_dtype,
                    Some(j),
                    device.as_ref(),
                    traced_eye.as_ref(),
                )?;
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

