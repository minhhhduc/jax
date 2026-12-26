//! Array-facing wrappers over the existing NumPy and tracing implementations.
use std::borrow::Borrow;

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::numpy::{
    array_creation, lax_numpy as core, reductions, tensor_contractions, ufuncs,
};
use crate::Array;
use crate::array::or_panic;

/// Inputs accepted by the public array constructor.
pub trait IntoPublicArray {
    fn into_public_array(self) -> Result<CoreIrValue, CoreIrError>;
}

impl<T: core::IntoArray> IntoPublicArray for T {
    fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.into_jax_array()
    }
}

macro_rules! matrices {
    ($($scalar:ty),*) => {$ (
        impl<const M: usize, const N: usize> IntoPublicArray for [[$scalar; N]; M] {
            fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                (&self[..]).into_public_array()
            }
        }
        impl<const M: usize, const N: usize> IntoPublicArray for &[[$scalar; N]; M] {
            fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                (&self[..]).into_public_array()
            }
        }
        impl<const N: usize> IntoPublicArray for &[[$scalar; N]] {
            fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                let flat: Vec<$scalar> = self.iter().flatten().copied().collect();
                core::reshape(&core::asarray(flat)?, &[self.len() as isize, N as isize])
            }
        }
        impl<const N: usize> IntoPublicArray for Vec<[$scalar; N]> {
            fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                self.as_slice().into_public_array()
            }
        }
        impl IntoPublicArray for Vec<Vec<$scalar>> {
            fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                self.as_slice().into_public_array()
            }
        }
        impl IntoPublicArray for &[Vec<$scalar>] {
            fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                let columns = self.first().map_or(0, Vec::len);
                if self.iter().any(|row| row.len() != columns) {
                    return Err(core::shape_error("setting an array element with a sequence. The requested array has an inhomogeneous shape"));
                }
                let flat: Vec<$scalar> = self.iter().flatten().copied().collect();
                core::reshape(&core::asarray(flat)?, &[self.len() as isize, columns as isize])
            }
        }
    )*};
}
matrices!(f32, f64, i32, i64, bool);

trait NdarrayScalar: Copy {
    fn into_core_vec(flat: Vec<Self>) -> Result<CoreIrValue, CoreIrError>;
}
macro_rules! impl_ndarray_scalar {
    ($($ty:ty),*) => {
        $(
            impl NdarrayScalar for $ty {
                fn into_core_vec(flat: Vec<Self>) -> Result<CoreIrValue, CoreIrError> {
                    core::asarray(flat)
                }
            }
        )*
    };
}
impl_ndarray_scalar!(f32, f64, i32, i64, bool);

impl<S, D, T> IntoPublicArray for &ndarray::ArrayBase<S, D>
where
    S: ndarray::Data<Elem = T>,
    D: ndarray::Dimension,
    T: NdarrayScalar,
{
    fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
        let shape: Vec<isize> = self.shape().iter().map(|&d| d as isize).collect();
        let flat: Vec<T> = self.iter().copied().collect();
        core::reshape(&T::into_core_vec(flat)?, &shape)
    }
}
impl<S, D, T> IntoPublicArray for ndarray::ArrayBase<S, D>
where
    S: ndarray::DataOwned<Elem = T>,
    D: ndarray::Dimension,
    T: NdarrayScalar,
{
    fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
        (&self).into_public_array()
    }
}

pub fn try_array(value: impl IntoPublicArray) -> Result<Array, CoreIrError> {
    let mut value = value.into_public_array()?;
    if !crate::_src::abstract_arrays::dtype_config().enable_x64 {
        let dtype = match Array::from_core(value.clone())?.dtype() {
            DType::Float64 => Some(DType::Float32),
            DType::Int64 => Some(DType::Int32),
            _ => None,
        };
        if let Some(dtype) = dtype {
            value = core::astype(&value, dtype)?;
        }
    }
    Array::from_core(value)
}

pub fn array(value: impl IntoPublicArray) -> Array {
    or_panic(try_array(value))
}

/// Legacy core operands retain their fallible return type at this fixed-arity seam.
#[doc(hidden)]
pub trait NumpyOperand {
    type Output;
    const PUBLIC: bool = false;
    fn core_value(&self) -> Result<CoreIrValue, CoreIrError>;
    fn finish(result: Result<CoreIrValue, CoreIrError>) -> Self::Output;
}
impl NumpyOperand for CoreIrValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self.clone())
    }
    fn finish(result: Self::Output) -> Self::Output {
        result
    }
}
impl NumpyOperand for &CoreIrValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        Ok((*self).clone())
    }
    fn finish(result: Self::Output) -> Self::Output {
        result
    }
}
impl NumpyOperand for crate::JaxValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self.as_core().clone())
    }
    fn finish(result: Self::Output) -> Self::Output {
        result
    }
}
impl NumpyOperand for &crate::JaxValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn core_value(&self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self.as_core().clone())
    }
    fn finish(result: Self::Output) -> Self::Output {
        result
    }
}
macro_rules! array_operand {
    ($ty:ty) => {
        impl NumpyOperand for $ty {
            type Output = Array;
            const PUBLIC: bool = true;
            fn core_value(&self) -> Result<CoreIrValue, CoreIrError> {
                self.to_core()
            }
            fn finish(result: Result<CoreIrValue, CoreIrError>) -> Array {
                or_panic(result.and_then(Array::from_core))
            }
        }
    };
}
array_operand!(Array);
array_operand!(&Array);

type BinaryOp = fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError>;
fn binary_result<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    op: BinaryOp,
    divide: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let a = a.core_value()?;
    let b = b.core_value()?;
    if A::PUBLIC {
        let a = Array::from_core(a)?;
        let b = Array::from_core(b)?;
        let output = if divide {
            a.try_div(&b)?
        } else {
            a.try_binary(&b, op)?
        };
        output.to_core()
    } else {
        op(&a, &b)
    }
}

macro_rules! try_binary {
    ($try_name:ident, $op:path) => {
        pub fn $try_name(
            a: impl Borrow<Array>,
            b: impl Borrow<Array>,
        ) -> Result<Array, CoreIrError> {
            a.borrow().try_binary(b.borrow(), $op)
        }
    };
}

macro_rules! borrowed_binary {
    ($name:ident, $try_name:ident) => {
        pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
            a: &A,
            b: &B,
        ) -> A::Output {
            A::finish(binary_result(a, b, ufuncs::$name, false))
        }
        try_binary!($try_name, ufuncs::$name);
    };
}
borrowed_binary!(add, try_add);
borrowed_binary!(subtract, try_subtract);
borrowed_binary!(multiply, try_multiply);
pub fn divide<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish(binary_result(a, b, ufuncs::divide, true))
}
pub fn try_divide(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    a.borrow().try_div(b.borrow())
}

macro_rules! binary {
    ($name:ident, $try_name:ident, $module:ident) => {
        pub fn $name<A: NumpyOperand, B: NumpyOperand>(a: A, b: B) -> A::Output {
            A::finish(binary_result(&a, &b, $module::$name, false))
        }
        try_binary!($try_name, $module::$name);
    };
}
binary!(maximum, try_maximum, ufuncs);
binary!(minimum, try_minimum, ufuncs);
binary!(matmul, try_matmul, tensor_contractions);
binary!(dot, try_dot, tensor_contractions);
binary!(power, try_power, ufuncs);
binary!(equal, try_equal, ufuncs);
binary!(not_equal, try_not_equal, ufuncs);
binary!(less, try_less, ufuncs);
binary!(less_equal, try_less_equal, ufuncs);
binary!(greater, try_greater, ufuncs);
binary!(greater_equal, try_greater_equal, ufuncs);
binary!(logical_and, try_logical_and, ufuncs);
binary!(logical_or, try_logical_or, ufuncs);
binary!(logical_xor, try_logical_xor, ufuncs);
binary!(fmax, try_fmax, ufuncs);
binary!(fmin, try_fmin, ufuncs);
binary!(floor_divide, try_floor_divide, ufuncs);
binary!(remainder, try_remainder, ufuncs);
binary!(fmod, try_fmod, ufuncs);
binary!(logaddexp, try_logaddexp, ufuncs);
binary!(logaddexp2, try_logaddexp2, ufuncs);
binary!(hypot, try_hypot, ufuncs);
binary!(arctan2, try_arctan2, ufuncs);

fn unary_result(
    a: &Array,
    operation: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
    inexact: bool,
) -> Result<Array, CoreIrError> {
    let a = if inexact && !crate::_src::dtypes::is_inexact(a.dtype()) {
        a.cast(crate::_src::dtypes::default_float_dtype(
            &crate::_src::abstract_arrays::dtype_config(),
        ))?
    } else {
        a.clone()
    };
    Array::from_core(operation(&a.to_core()?)?)
}

macro_rules! unary {
    ($name:ident, $try_name:ident, $inexact:expr) => {
        pub fn $name<A: NumpyOperand>(a: A) -> A::Output {
            A::finish((|| {
                let value = a.core_value()?;
                if A::PUBLIC {
                    unary_result(&Array::from_core(value)?, ufuncs::$name, $inexact)?.to_core()
                } else {
                    ufuncs::$name(&value)
                }
            })())
        }
        pub fn $try_name(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
            unary_result(a.borrow(), ufuncs::$name, $inexact)
        }
    };
}
pub fn negative<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
    A::finish(a.core_value().and_then(|a| ufuncs::negative(&a)))
}
pub fn try_negative(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    a.borrow().try_neg()
}
unary!(exp, try_exp, true);
unary!(log, try_log, true);
unary!(sin, try_sin, true);
unary!(cos, try_cos, true);
unary!(sqrt, try_sqrt, true);
unary!(abs, try_abs, false);
unary!(tan, try_tan, true);
unary!(arcsin, try_arcsin, true);
unary!(arccos, try_arccos, true);
unary!(arctan, try_arctan, true);
unary!(sinh, try_sinh, true);
unary!(cosh, try_cosh, true);
unary!(tanh, try_tanh, true);
unary!(exp2, try_exp2, true);
unary!(expm1, try_expm1, true);
unary!(log1p, try_log1p, true);
unary!(log2, try_log2, true);
unary!(cbrt, try_cbrt, true);
unary!(reciprocal, try_reciprocal, true);
unary!(arcsinh, try_arcsinh, true);
unary!(arccosh, try_arccosh, true);
unary!(arctanh, try_arctanh, true);
unary!(floor, try_floor, false);
unary!(ceil, try_ceil, false);
unary!(sign, try_sign, false);
unary!(square, try_square, false);
unary!(logical_not, try_logical_not, false);

pub fn try_sum(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    let a = a.borrow();
    let axes: Vec<_> = (0..a.ndim()).collect();
    let dtype = match a.dtype() {
        DType::Bool | DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 | DType::Int16 => {
            crate::_src::dtypes::default_int_dtype(&crate::_src::abstract_arrays::dtype_config())
        }
        DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 | DType::Uint16 => {
            if crate::_src::abstract_arrays::dtype_config().enable_x64 {
                DType::Uint64
            } else {
                DType::Uint32
            }
        }
        dtype => dtype,
    };
    let input = a.to_core()?;
    let input = if dtype == a.dtype() {
        input
    } else {
        core::astype(&input, dtype)?
    };
    Array::from_core(crate::_src::lax::lax::reduce_sum(&input, &axes)?)
}
pub fn sum(a: impl Borrow<Array>) -> Array {
    or_panic(try_sum(a))
}
pub fn try_mean(a: impl Borrow<Array>) -> Result<Array, CoreIrError> {
    let a = a.borrow();
    let input = if matches!(
        a.dtype().kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        Array::from_core(core::astype(
            &a.to_core()?,
            crate::_src::dtypes::default_float_dtype(&crate::_src::abstract_arrays::dtype_config()),
        )?)?
    } else {
        a.clone()
    };
    let total = try_sum(&input)?;
    let count = core::astype(&core::asarray(a.size() as f64)?, total.dtype())?;
    Array::from_core(ufuncs::divide(&total.to_core()?, &count)?)
}
pub fn mean(a: impl Borrow<Array>) -> Array {
    or_panic(try_mean(a))
}

pub fn try_reshape(a: impl Borrow<Array>, shape: &[isize]) -> Result<Array, CoreIrError> {
    let a = a.borrow();
    let mut shape = shape.to_vec();
    let mut inferred = None;
    let mut known = 1usize;
    for (index, &dim) in shape.iter().enumerate() {
        if dim == -1 {
            if inferred.replace(index).is_some() {
                return Err(core::shape_error("can only specify one unknown dimension"));
            }
        } else if dim < 0 {
            return Err(core::shape_error(format!(
                "negative dimensions are not allowed: {shape:?}"
            )));
        } else {
            known = known
                .checked_mul(dim as usize)
                .ok_or_else(|| core::shape_error("array size overflow"))?;
        }
    }
    if let Some(index) = inferred {
        if known == 0 || !a.size().is_multiple_of(known) {
            return Err(core::shape_error(format!(
                "cannot reshape array of size {} into shape {shape:?}",
                a.size()
            )));
        }
        shape[index] = isize::try_from(a.size() / known)
            .map_err(|_| core::shape_error("array size overflow"))?;
    } else if known != a.size() {
        return Err(core::shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            a.size()
        )));
    }
    Array::from_core(core::reshape(&a.to_core()?, &shape)?)
}
pub fn reshape<A: NumpyOperand>(a: A, shape: &[isize]) -> A::Output {
    A::finish((|| {
        let value = a.core_value()?;
        if A::PUBLIC {
            try_reshape(Array::from_core(value)?, shape)?.to_core()
        } else {
            core::reshape(&value, shape)
        }
    })())
}
pub fn try_transpose(a: impl Borrow<Array>, axes: Option<&[isize]>) -> Result<Array, CoreIrError> {
    Array::from_core(core::transpose(&a.borrow().to_core()?, axes)?)
}
pub fn transpose<A: NumpyOperand>(a: A, axes: Option<&[isize]>) -> A::Output {
    A::finish(a.core_value().and_then(|a| core::transpose(&a, axes)))
}
pub fn try_where_(
    condition: impl Borrow<Array>,
    x: impl Borrow<Array>,
    y: impl Borrow<Array>,
) -> Result<Array, CoreIrError> {
    let dtype = x.borrow().binary_dtype(y.borrow())?;
    let condition = condition.borrow().cast(DType::Bool)?;
    let x = x.borrow().cast(dtype)?;
    let y = y.borrow().cast(dtype)?;
    let shape = core::broadcast_shapes(&[condition.shape(), x.shape(), y.shape()])?;
    Array::from_core(core::where_(
        &core::broadcast_to(&condition.to_core()?, &shape)?,
        &core::broadcast_to(&x.to_core()?, &shape)?,
        &core::broadcast_to(&y.to_core()?, &shape)?,
    )?)
}
pub fn where_(
    condition: impl Borrow<Array>,
    x: impl Borrow<Array>,
    y: impl Borrow<Array>,
) -> Array {
    or_panic(try_where_(condition, x, y))
}

macro_rules! creation {
    ($name:ident, $try_name:ident, ($($arg:ident: $ty:ty),*)) => {
        pub fn $try_name($($arg: $ty),*) -> Result<Array, CoreIrError> {
            Array::from_core(array_creation::$name($($arg),*)?)
        }
        pub fn $name($($arg: $ty),*) -> Array { or_panic($try_name($($arg),*)) }
    };
}
creation!(zeros, try_zeros, (shape: &[usize], dtype: DType));
creation!(ones, try_ones, (shape: &[usize], dtype: DType));
creation!(arange, try_arange, (start: f32, stop: f32, step: f32));
creation!(linspace, try_linspace, (start: f64, stop: f64, num: usize, endpoint: bool, dtype: DType));

macro_rules! op_unary_borrowed {
    ($($name:ident => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
                A::finish(a.core_value().and_then(|v| $module::$name(&v)))
            }
        )+
    };
}

macro_rules! op_with_args {
    ($($name:ident($($arg:ident: $ty:ty),*) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(a: &A, $($arg: $ty),*) -> A::Output {
                A::finish(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_unary_borrowed!(
    ravel => core,
    atleast_1d => core,
    atleast_2d => core,
    atleast_3d => core,
    trace => core,
    flipud => core,
    fliplr => core,
    matrix_transpose => core,
);

op_with_args!(
    squeeze(axis: Option<&[isize]>) => core,
    expand_dims(axis: isize) => core,
    broadcast_to(shape: &[usize]) => core,
    astype(dtype: DType) => core,
    swapaxes(axis1: isize, axis2: isize) => core,
    tile(reps: &[usize]) => core,
    triu(k: isize) => core,
    tril(k: isize) => core,
    diag(k: isize) => core,
    diagflat(k: isize) => core,
    argmax(axis: Option<isize>, index_dtype: DType) => core,
    argmin(axis: Option<isize>, index_dtype: DType) => core,
    zeros_like(dtype: Option<DType>) => array_creation,
    ones_like(dtype: Option<DType>) => array_creation,
    full_like(fill_value: crate::_src::host_array::HostScalar) => array_creation,
    prod(axis: Option<&[isize]>, keepdims: bool) => reductions,
    max(axis: Option<&[isize]>, keepdims: bool) => reductions,
    min(axis: Option<&[isize]>, keepdims: bool) => reductions,
    any(axis: Option<&[isize]>, keepdims: bool) => reductions,
    all(axis: Option<&[isize]>, keepdims: bool) => reductions,
    var(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    std(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
);

pub fn clip<A: NumpyOperand + ?Sized>(
    x: &A,
    min: Option<&A>,
    max: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let xv = x.core_value()?;
        let min_v = min.map(NumpyOperand::core_value).transpose()?;
        let max_v = max.map(NumpyOperand::core_value).transpose()?;
        core::clip(&xv, min_v.as_ref(), max_v.as_ref())
    })())
}

pub fn try_sum_axis(
    a: impl Borrow<Array>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array, CoreIrError> {
    Array::from_core(reductions::sum(&a.borrow().to_core()?, axis, keepdims)?)
}
pub fn sum_axis(a: impl Borrow<Array>, axis: Option<&[isize]>, keepdims: bool) -> Array {
    or_panic(try_sum_axis(a, axis, keepdims))
}
pub fn try_mean_axis(
    a: impl Borrow<Array>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array, CoreIrError> {
    Array::from_core(reductions::mean(&a.borrow().to_core()?, axis, keepdims)?)
}
pub fn mean_axis(a: impl Borrow<Array>, axis: Option<&[isize]>, keepdims: bool) -> Array {
    or_panic(try_mean_axis(a, axis, keepdims))
}

pub fn try_concat(arrays: &[&Array], axis: isize) -> Result<Array, CoreIrError> {
    let vals = arrays
        .iter()
        .map(|a| a.to_core())
        .collect::<Result<Vec<_>, _>>()?;
    Array::from_core(core::concatenate(&vals, axis)?)
}
pub fn concat(arrays: &[&Array], axis: isize) -> Array {
    or_panic(try_concat(arrays, axis))
}
pub fn try_stack_arrays(arrays: &[&Array], axis: isize) -> Result<Array, CoreIrError> {
    let vals = arrays
        .iter()
        .map(|a| a.to_core())
        .collect::<Result<Vec<_>, _>>()?;
    Array::from_core(core::stack(&vals, axis)?)
}
pub fn stack_arrays(arrays: &[&Array], axis: isize) -> Array {
    or_panic(try_stack_arrays(arrays, axis))
}
pub fn try_eye_array(size: usize, dtype: DType) -> Result<Array, CoreIrError> {
    Array::from_core(core::eye(size, dtype)?)
}
pub fn eye_array(size: usize, dtype: DType) -> Array {
    or_panic(try_eye_array(size, dtype))
}
pub fn try_full_array(
    shape: &[usize],
    value: crate::_src::host_array::HostScalar,
) -> Result<Array, CoreIrError> {
    Array::from_core(array_creation::full(shape, value)?)
}
pub fn full_array(shape: &[usize], value: crate::_src::host_array::HostScalar) -> Array {
    or_panic(try_full_array(shape, value))
}
