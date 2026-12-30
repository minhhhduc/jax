use super::*;
use super::ops::single_result;

/// Single operand or operand sequence accepted by [`reduce_window`], [`cond`], and [`while_loop`].
pub trait LaxOperands {
    type Output;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError>;
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, name: &str) -> Self::Output;
}

fn finish_array_vec(result: Result<Vec<CoreIrValue>, CoreIrError>) -> Vec<Array> {
    or_panic(result.and_then(|vs| vs.into_iter().map(Array::from_core).collect()))
}

impl LaxOperands for Array {
    type Output = Array;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.to_core()?])
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, name: &str) -> Self::Output {
        or_panic(
            result
                .and_then(|v| single_result(v, name))
                .and_then(Array::from_core),
        )
    }
}

impl LaxOperands for CoreIrValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.clone()])
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, name: &str) -> Self::Output {
        result.and_then(|v| single_result(v, name))
    }
}

impl LaxOperands for [Array] {
    type Output = Vec<Array>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.iter().map(Array::to_core).collect()
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        finish_array_vec(result)
    }
}

impl LaxOperands for [&Array] {
    type Output = Vec<Array>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.iter().map(|a| a.to_core()).collect()
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        finish_array_vec(result)
    }
}

impl LaxOperands for [CoreIrValue] {
    type Output = Result<Vec<CoreIrValue>, CoreIrError>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(self.to_vec())
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        result
    }
}

impl LaxOperands for [&CoreIrValue] {
    type Output = Result<Vec<CoreIrValue>, CoreIrError>;
    fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(self.iter().map(|v| (*v).clone()).collect())
    }
    fn finish_outputs(result: Result<Vec<CoreIrValue>, CoreIrError>, _name: &str) -> Self::Output {
        result
    }
}

macro_rules! impl_lax_operands_seq {
    ($($($lt:lifetime)? : $ty:ty),+ $(,)?) => {
        $(
            impl<$($lt)?> LaxOperands for Vec<$ty> {
                type Output = <[$ty] as LaxOperands>::Output;
                fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    self.as_slice().core_values()
                }
                fn finish_outputs(
                    result: Result<Vec<CoreIrValue>, CoreIrError>,
                    name: &str,
                ) -> Self::Output {
                    <[$ty] as LaxOperands>::finish_outputs(result, name)
                }
            }
            impl<$($lt,)? const N: usize> LaxOperands for [$ty; N] {
                type Output = <[$ty] as LaxOperands>::Output;
                fn core_values(&self) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    self.as_slice().core_values()
                }
                fn finish_outputs(
                    result: Result<Vec<CoreIrValue>, CoreIrError>,
                    name: &str,
                ) -> Self::Output {
                    <[$ty] as LaxOperands>::finish_outputs(result, name)
                }
            }
        )+
    };
}

impl_lax_operands_seq!(: Array, 'a: &'a Array, : CoreIrValue, 'a: &'a CoreIrValue);

#[allow(clippy::too_many_arguments)]
pub fn reduce_window<A: LaxOperands + ?Sized, I: LaxOperands + ?Sized>(
    operands: &A,
    init_values: &I,
    computation: &ReduceComputation,
    window_dimensions: &[usize],
    window_strides: Option<&[usize]>,
    padding: &PaddingSpec<'_>,
    base_dilation: Option<&[usize]>,
    window_dilation: Option<&[usize]>,
) -> A::Output {
    A::finish_outputs(
        (|| {
            let ops = operands.core_values()?;
            let inits = init_values.core_values()?;
            core_win::reduce_window(
                &ops,
                &inits,
                computation,
                window_dimensions,
                window_strides,
                padding,
                base_dilation,
                window_dilation,
            )
        })(),
        "reduce_window",
    )
}

pub fn cond<A: LaxOperands + ?Sized>(
    index: usize,
    operands: &A,
    branches: &[Jaxpr],
) -> A::Output {
    A::finish_outputs(
        operands
            .core_values()
            .and_then(|ops| core_lax::cond(index, &ops, branches)),
        "cond",
    )
}

pub fn while_loop<A: LaxOperands + ?Sized>(
    cond_jaxpr: &Jaxpr,
    body_jaxpr: &Jaxpr,
    cond_nconsts: usize,
    body_nconsts: usize,
    operands: &A,
) -> A::Output {
    A::finish_outputs(
        operands.core_values().and_then(|ops| {
            core_lax::while_loop(cond_jaxpr, body_jaxpr, cond_nconsts, body_nconsts, &ops)
        }),
        "while_loop",
    )
}

/// Sort one or more operands along `dimension` (`jax.lax.sort`).
pub fn sort<A: LaxOperands + ?Sized>(
    operands: &A,
    dimension: isize,
    is_stable: bool,
    num_keys: usize,
) -> A::Output {
    A::finish_outputs(
        operands
            .core_values()
            .and_then(|ops| core_lax::sort(&ops, dimension, is_stable, num_keys)),
        "sort",
    )
}

/// Operand type supporting pair-valued lax outputs such as [`sort_key_val`].
#[doc(hidden)]
pub trait LaxPairOperand: NumpyOperand {
    type PairOutput;
    fn finish_pair(result: Result<(CoreIrValue, CoreIrValue), CoreIrError>) -> Self::PairOutput;
}

macro_rules! impl_lax_pair_core {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LaxPairOperand for $ty {
                type PairOutput = Result<(CoreIrValue, CoreIrValue), CoreIrError>;
                fn finish_pair(result: Self::PairOutput) -> Self::PairOutput {
                    result
                }
            }
        )+
    };
}
impl_lax_pair_core!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);

macro_rules! impl_lax_pair_array {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LaxPairOperand for $ty {
                type PairOutput = (Array, Array);
                fn finish_pair(
                    result: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::PairOutput {
                    or_panic(result.and_then(|(k, v)| Ok((Array::from_core(k)?, Array::from_core(v)?))))
                }
            }
        )+
    };
}
impl_lax_pair_array!(Array, &Array);

/// Sort `keys` and apply the same permutation to `values` (`jax.lax.sort_key_val`).
pub fn sort_key_val<K: LaxPairOperand + ?Sized, V: NumpyOperand + ?Sized>(
    keys: &K,
    values: &V,
    dimension: isize,
    is_stable: bool,
) -> K::PairOutput {
    K::finish_pair((|| {
        let k = keys.core_value()?;
        let v = values.core_value()?;
        core_lax::sort_key_val(&k, &v, dimension, is_stable)
    })())
}

/// Scalar integer index accepted by [`switch`].
pub trait SwitchIndex {
    fn to_switch_index(&self) -> Result<isize, &'static str>;
}

macro_rules! impl_switch_int {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SwitchIndex for $ty {
                fn to_switch_index(&self) -> Result<isize, &'static str> {
                    Ok(*self as isize)
                }
            }
        )+
    };
}
impl_switch_int!(isize, i32, i64, usize);

impl SwitchIndex for Array {
    fn to_switch_index(&self) -> Result<isize, &'static str> {
        if self.as_native().is_none() {
            return Err("switch index must be a concrete scalar integer");
        }
        if !self.shape().is_empty() {
            return Err("switch index must be a scalar");
        }
        macro_rules! read_int {
            ($ty:ty) => {
                self.to_host::<$ty>()
                    .map_err(|_| "switch index must be a concrete scalar integer")?
                    .first()
                    .copied()
                    .map(|v| v as isize)
                    .ok_or("switch index must be a scalar")
            };
        }
        match self.dtype() {
            DType::Int8 => read_int!(i8),
            DType::Int16 => read_int!(i16),
            DType::Int32 => read_int!(i32),
            DType::Int64 => read_int!(i64),
            DType::Uint8 => read_int!(u8),
            DType::Uint16 => read_int!(u16),
            DType::Uint32 => read_int!(u32),
            DType::Uint64 => read_int!(u64),
            _ => Err("switch index must have an integer dtype"),
        }
    }
}

impl<T: SwitchIndex + ?Sized> SwitchIndex for &T {
    fn to_switch_index(&self) -> Result<isize, &'static str> {
        (**self).to_switch_index()
    }
}

/// Multi-branch selection with upstream index clamping (`jax.lax.switch`).
pub fn switch<I: SwitchIndex, T, R, F>(
    index: I,
    branches: &[F],
    operand: T,
) -> Result<R, &'static str>
where
    F: Fn(T) -> R,
{
    if branches.is_empty() {
        return Err("Empty branch sequence");
    }
    let idx = (index.to_switch_index()? as i32).clamp(0, (branches.len() - 1) as i32) as usize;
    Ok(branches[idx](operand))
}

fn slice_axis0(xs: &Array, i: usize) -> Array {
    let shape = xs.shape();
    let mut starts = vec![0usize; shape.len()];
    starts[0] = i;
    let mut limits = shape.to_vec();
    limits[0] = i + 1;
    squeeze(&slice(xs, &starts, &limits, None), &[0])
}

fn stack_axis0(ys: &[Array]) -> Array {
    let expanded: Vec<Array> = ys
        .iter()
        .map(|y| {
            let mut new_shape = Vec::with_capacity(y.ndim() + 1);
            new_shape.push(1isize);
            new_shape.extend(y.shape().iter().map(|&d| d as isize));
            reshape(y, &new_shape)
        })
        .collect();
    concatenate(&expanded, 0)
}

/// Input sequence accepted by [`scan`]: either a [`jax::Array`](Array) (scanned along axis 0,
/// stacking `Array` outputs along axis 0) or any generic [`IntoIterator`] (returning `Vec<Y>`).
pub trait ScanInput<Y> {
    type Item;
    type Output;
    fn run_scan<C, F>(self, f: F, init: C) -> (C, Self::Output)
    where
        F: Fn(C, Self::Item) -> (C, Y);
}

impl<I, Y> ScanInput<Y> for I
where
    I: IntoIterator,
{
    type Item = I::Item;
    type Output = Vec<Y>;

    fn run_scan<C, F>(self, f: F, init: C) -> (C, Vec<Y>)
    where
        F: Fn(C, Self::Item) -> (C, Y),
    {
        crate::_src::lax::control_flow::loops::scan(f, init, self)
    }
}

impl ScanInput<Array> for &Array {
    type Item = Array;
    type Output = Array;

    fn run_scan<C, F>(self, f: F, init: C) -> (C, Array)
    where
        F: Fn(C, Array) -> (C, Array),
    {
        if self.ndim() == 0 {
            or_panic::<()>(Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "scan over Array requires rank >= 1",
            ))));
        }
        let n = self.shape()[0];
        let elems = (0..n).map(|i| slice_axis0(self, i));
        let (carry, ys) = crate::_src::lax::control_flow::loops::scan(f, init, elems);
        let stacked = if ys.is_empty() {
            empty_array(&[0], self.dtype())
        } else {
            stack_axis0(&ys)
        };
        (carry, stacked)
    }
}

impl ScanInput<Array> for Array {
    type Item = Array;
    type Output = Array;

    fn run_scan<C, F>(self, f: F, init: C) -> (C, Array)
    where
        F: Fn(C, Array) -> (C, Array),
    {
        (&self).run_scan(f, init)
    }
}

/// Scan `f` across leading axis of an [`Array`] (returning `(carry, stacked_ys)`) or across
/// any generic `IntoIterator` (returning `(carry, Vec<Y>)`) (`jax.lax.scan`).
pub fn scan<C, S, Y, F>(f: F, init: C, xs: S) -> (C, S::Output)
where
    S: ScanInput<Y>,
    F: Fn(C, S::Item) -> (C, Y),
{
    xs.run_scan(f, init)
}

/// Map `f` over axis-0 slices of `xs` and stack the results along axis 0 (`jax.lax.map`).
pub fn map<F>(f: F, xs: &Array) -> Array
where
    F: Fn(&Array) -> Array,
{
    if xs.ndim() == 0 {
        or_panic::<()>(Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "lax.map requires an array with rank >= 1",
        ))));
    }
    let n = xs.shape()[0];
    if n == 0 {
        let elem_shape: Vec<num_bigint::BigInt> = xs.shape()[1..]
            .iter()
            .map(|&d| num_bigint::BigInt::from(d))
            .collect();
        let elem_aval = crate::_src::core::ShapedArray::new(elem_shape, xs.dtype(), false);
        let out_aval = or_panic(crate::eval_shape_array(|args| f(&args[0]), &[elem_aval]));
        let mut out_shape = vec![0usize];
        let dtype = if let Some(first) = out_aval.first() {
            out_shape.extend(
                first
                    .shape()
                    .iter()
                    .map(|d| d.to_string().parse::<usize>().unwrap_or(0)),
            );
            first.dtype()
        } else {
            xs.dtype()
        };
        return empty_array(&out_shape, dtype);
    }
    let ys: Vec<Array> = (0..n).map(|i| f(&slice_axis0(xs, i))).collect();
    stack_axis0(&ys)
}

/// Scalar boolean predicate accepted by [`cond_array`] and [`while_loop_array`].
pub trait CondPred {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError>;
    fn as_traced_array(&self) -> Option<&Array> {
        None
    }
}

fn scalar_array_bool(array: &Array) -> Result<Option<bool>, CoreIrError> {
    if array.as_native().is_none() {
        return Ok(None);
    }
    if !array.shape().is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("predicate must be a scalar, got shape {:?}", array.shape()),
        )));
    }
    if array.dtype() != DType::Bool {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("predicate must have bool dtype, got {}", array.dtype()),
        )));
    }
    let host = array.to_host::<bool>()?;
    host.first().copied().map(Some).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "predicate must be a scalar",
        ))
    })
}

impl CondPred for bool {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError> {
        Ok(Some(*self))
    }
}

impl CondPred for Array {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError> {
        scalar_array_bool(self)
    }
    fn as_traced_array(&self) -> Option<&Array> {
        Some(self)
    }
}

impl<T: CondPred + ?Sized> CondPred for &T {
    fn as_concrete_bool(&self) -> Result<Option<bool>, CoreIrError> {
        (**self).as_concrete_bool()
    }
    fn as_traced_array(&self) -> Option<&Array> {
        (**self).as_traced_array()
    }
}

/// Conditional execution over [`Array`] closures (`jax.lax.cond(pred, true_fun, false_fun, operand)`).
pub fn cond_array<P, F1, F2>(pred: P, true_fun: F1, false_fun: F2, operand: &Array) -> Array
where
    P: CondPred,
    F1: FnOnce(&Array) -> Array,
    F2: FnOnce(&Array) -> Array,
{
    match or_panic(pred.as_concrete_bool()) {
        Some(true) => true_fun(operand),
        Some(false) => false_fun(operand),
        // Python's `lax.cond` binds `cond_p` with `(false_jaxpr, true_jaxpr)` and an int32 index,
        // so a traced predicate becomes real control flow instead of evaluating both branches.
        None => {
            let predicate = pred.as_traced_array().expect("traced predicate array");
            let pred_core = or_panic(predicate.to_core());
            let operand_core = or_panic(operand.to_core());
            let operand_aval = operand.shaped_array();
            let mut true_fn = Some(true_fun);
            let (true_jaxpr, _) = or_panic(crate::_src::api::trace_to_jaxpr(
                move |args| {
                    let fun = true_fn.take().expect("true branch traced once");
                    let out = fun(&Array::from_core(args[0].clone())?);
                    Ok(vec![out.to_core()?])
                },
                std::slice::from_ref(&operand_aval),
            ));
            let mut false_fn = Some(false_fun);
            let (false_jaxpr, _) = or_panic(crate::_src::api::trace_to_jaxpr(
                move |args| {
                    let fun = false_fn.take().expect("false branch traced once");
                    let out = fun(&Array::from_core(args[0].clone())?);
                    Ok(vec![out.to_core()?])
                },
                std::slice::from_ref(&operand_aval),
            ));
            let outputs = or_panic(crate::_src::lax::lax::cond_on(
                &pred_core,
                std::slice::from_ref(&operand_core),
                &[false_jaxpr, true_jaxpr],
            ));
            or_panic(Array::from_core(outputs.into_iter().next().expect("cond output")))
        }
    }
}

/// Loop over [`Array`] carry state (`jax.lax.while_loop(cond_fun, body_fun, init_val)`).
pub fn while_loop_array<C, P, B>(cond_fun: C, body_fun: B, init_val: &Array) -> Array
where
    C: Fn(&Array) -> P,
    P: CondPred,
    B: Fn(&Array) -> Array,
{
    let mut carry = init_val.clone();
    loop {
        match or_panic(cond_fun(&carry).as_concrete_bool()) {
            Some(true) => carry = body_fun(&carry),
            Some(false) => return carry,
            None => or_panic::<()>(Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ConcretizationTypeError,
                "while_loop_array condition must evaluate to a concrete scalar bool",
            )))),
        }
    }
}

