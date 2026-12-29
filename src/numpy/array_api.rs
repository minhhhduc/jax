//! Array-facing wrappers over the existing NumPy and tracing implementations.
use std::borrow::Borrow;

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::numpy::{
    array_creation, einsum, indexing, lax_numpy as core, reductions, setops, sorting,
    tensor_contractions, ufuncs, window_functions,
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

/// Inputs accepted by [`asarray`]: preserves `Result<CoreIrValue, CoreIrError>` for legacy
/// [`core::IntoArray`] inputs while returning [`Array`] directly for [`Array`] / `&Array`.
#[doc(hidden)]
pub trait AsArrayInput {
    type Output;
    fn into_asarray(self) -> Self::Output;
}
macro_rules! impl_asarray_core {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl AsArrayInput for $ty {
                type Output = Result<CoreIrValue, CoreIrError>;
                fn into_asarray(self) -> Self::Output {
                    core::asarray(self)
                }
            }
        )+
    };
}
impl_asarray_core!(
    CoreIrValue,
    &CoreIrValue,
    crate::_src::ndarray_host::NdArrayValue,
    &crate::_src::ndarray_host::NdArrayValue,
    crate::_src::array::Array,
    &crate::_src::array::Array,
);
macro_rules! impl_asarray_scalars {
    ($($scalar:ty),+ $(,)?) => {
        $(
            impl_asarray_core!($scalar, Vec<$scalar>, &[$scalar]);
            impl<const N: usize> AsArrayInput for [$scalar; N] {
                type Output = Result<CoreIrValue, CoreIrError>;
                fn into_asarray(self) -> Self::Output {
                    core::asarray(self)
                }
            }
            impl<const N: usize> AsArrayInput for &[$scalar; N] {
                type Output = Result<CoreIrValue, CoreIrError>;
                fn into_asarray(self) -> Self::Output {
                    core::asarray(self)
                }
            }
        )+
    };
}
impl_asarray_scalars!(f32, f64, i32, i64, bool);
impl AsArrayInput for crate::JaxValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn into_asarray(self) -> Self::Output {
        Ok(self.as_core().clone())
    }
}
impl AsArrayInput for &crate::JaxValue {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn into_asarray(self) -> Self::Output {
        Ok(self.as_core().clone())
    }
}
impl AsArrayInput for Array {
    type Output = Array;
    fn into_asarray(self) -> Array {
        self
    }
}
impl AsArrayInput for &Array {
    type Output = Array;
    fn into_asarray(self) -> Array {
        self.clone()
    }
}
pub fn asarray<T: AsArrayInput>(value: T) -> T::Output {
    value.into_asarray()
}
pub fn try_asarray_array(value: impl IntoPublicArray) -> Result<Array, CoreIrError> {
    try_array(value)
}
/// Array-specific alias of [`asarray`] accepting any [`IntoPublicArray`].
pub fn asarray_array(value: impl IntoPublicArray) -> Array {
    array(value)
}

/// Legacy core operands retain their fallible return type at this fixed-arity seam.
#[doc(hidden)]
pub trait NumpyOperand {
    type Output;
    const PUBLIC: bool = false;
    fn core_value(&self) -> Result<CoreIrValue, CoreIrError>;
    fn finish(result: Result<CoreIrValue, CoreIrError>) -> Self::Output;
}

/// Companion output trait for tuple, vec, and scalar-returning NumPy ops.
#[doc(hidden)]
pub trait NumpyExtraOperand: NumpyOperand {
    type Tuple2Output;
    type VecOutput;
    type ScalarOutput<T>;
    fn finish_tuple2(
        result: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
    ) -> Self::Tuple2Output;
    fn finish_vec(result: Result<Vec<CoreIrValue>, CoreIrError>) -> Self::VecOutput;
    fn finish_scalar<T>(result: Result<T, CoreIrError>) -> Self::ScalarOutput<T>;
}

macro_rules! core_operand {
    ($($ty:ty => |$v:ident| $expr:expr),+ $(,)?) => {
        $(
            impl NumpyOperand for $ty {
                type Output = Result<CoreIrValue, CoreIrError>;
                fn core_value(&self) -> Result<CoreIrValue, CoreIrError> {
                    let $v = self;
                    Ok($expr)
                }
                fn finish(result: Self::Output) -> Self::Output {
                    result
                }
            }
            impl NumpyExtraOperand for $ty {
                type Tuple2Output = Result<(CoreIrValue, CoreIrValue), CoreIrError>;
                type VecOutput = Result<Vec<CoreIrValue>, CoreIrError>;
                type ScalarOutput<T> = Result<T, CoreIrError>;
                fn finish_tuple2(result: Self::Tuple2Output) -> Self::Tuple2Output {
                    result
                }
                fn finish_vec(result: Self::VecOutput) -> Self::VecOutput {
                    result
                }
                fn finish_scalar<T>(result: Self::ScalarOutput<T>) -> Self::ScalarOutput<T> {
                    result
                }
            }
        )+
    };
}
core_operand!(
    CoreIrValue => |v| v.clone(),
    &CoreIrValue => |v| (*v).clone(),
    crate::JaxValue => |v| v.as_core().clone(),
    &crate::JaxValue => |v| v.as_core().clone(),
);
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
        impl NumpyExtraOperand for $ty {
            type Tuple2Output = (Array, Array);
            type VecOutput = Vec<Array>;
            type ScalarOutput<T> = T;
            fn finish_tuple2(
                result: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
            ) -> (Array, Array) {
                or_panic(
                    result.and_then(|(a, b)| Ok((Array::from_core(a)?, Array::from_core(b)?))),
                )
            }
            fn finish_vec(result: Result<Vec<CoreIrValue>, CoreIrError>) -> Vec<Array> {
                or_panic(result.and_then(cores_to_arrays))
            }
            fn finish_scalar<T>(result: Result<T, CoreIrError>) -> T {
                or_panic(result)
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
        borrowed_binary!($name, $try_name, ufuncs);
    };
    ($name:ident, $try_name:ident, $module:ident) => {
        pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
            a: &A,
            b: &B,
        ) -> A::Output {
            A::finish(binary_result(a, b, $module::$name, false))
        }
        try_binary!($try_name, $module::$name);
    };
}
borrowed_binary!(add, try_add);
borrowed_binary!(subtract, try_subtract);
borrowed_binary!(multiply, try_multiply);
borrowed_binary!(mod_, try_mod_);
borrowed_binary!(bitwise_and, try_bitwise_and);
borrowed_binary!(bitwise_or, try_bitwise_or);
borrowed_binary!(bitwise_xor, try_bitwise_xor);
borrowed_binary!(left_shift, try_left_shift);
borrowed_binary!(right_shift, try_right_shift);
borrowed_binary!(vdot, try_vdot, tensor_contractions);
borrowed_binary!(inner, try_inner, tensor_contractions);
borrowed_binary!(outer, try_outer, tensor_contractions);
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
    // Python promotes per operand dtype (`to_inexact_dtype`: int8/16/32 -> f32,
    // int64/uint64 -> f64), not to the default float dtype; using the latter made
    // `exp(int8)` return f64 once x64 was enabled.
    let a = if inexact && !crate::_src::dtypes::is_inexact(a.dtype()) {
        let cfg = crate::_src::abstract_arrays::dtype_config();
        a.cast(crate::_src::dtypes::canonicalize_dtype(
            &cfg,
            crate::_src::dtypes::to_inexact_dtype(a.dtype()),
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
macro_rules! borrowed_unary {
    ($name:ident, $try_name:ident, $inexact:expr) => {
        pub fn $name<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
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
borrowed_unary!(log10, try_log10, true);
borrowed_unary!(invert, try_invert, false);
borrowed_unary!(rint, try_rint, true);
borrowed_unary!(isnan, try_isnan, false);
borrowed_unary!(isinf, try_isinf, false);
borrowed_unary!(isfinite, try_isfinite, false);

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
    trunc => core,
    fix => core,
    corrcoef => core,
    signbit => core,
    sinc => core,
    iscomplex => core,
    isreal => core,
    ediff1d => core,
    flatnonzero => core,
    spacing => core,
    argwhere => indexing,
    median => reductions,
    nanmedian => reductions,
    positive => ufuncs,
    deg2rad => ufuncs,
    radians => ufuncs,
    rad2deg => ufuncs,
    degrees => ufuncs,
    absolute => ufuncs,
    fabs => ufuncs,
    isposinf => ufuncs,
    isneginf => ufuncs,
    bitwise_not => ufuncs,
    bitwise_invert => ufuncs,
    real => ufuncs,
    imag => ufuncs,
    conj => ufuncs,
    conjugate => ufuncs,
);

macro_rules! op_binary_borrowed {
    ($($name:ident => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
                a: &A,
                b: &B,
            ) -> A::Output {
                A::finish((|| $module::$name(&a.core_value()?, &b.core_value()?))())
            }
        )+
    };
}

op_binary_borrowed!(
    union1d => setops,
    intersect1d => setops,
    setdiff1d => setops,
    setxor1d => setops,
    true_divide => ufuncs,
    ldexp => ufuncs,
    float_power => ufuncs,
    kron => tensor_contractions,
    vecdot => tensor_contractions,
    heaviside => core,
    copysign => core,
    cross => core,
    extract => core,
    nextafter => core,
);

macro_rules! op_binary_with_args {
    ($($name:ident($($arg:ident: $ty:ty),+) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
                a: &A,
                b: &B,
                $($arg: $ty),+
            ) -> A::Output {
                A::finish((|| $module::$name(&a.core_value()?, &b.core_value()?, $($arg),+))())
            }
        )+
    };
}

op_binary_with_args!(
    append(axis: Option<isize>) => core,
    isclose(rtol: f32, atol: f32) => core,
    allclose(rtol: f32, atol: f32) => core,
    digitize(right: bool) => core,
    convolve(mode: &str) => core,
    correlate(mode: &str) => core,
    compress(axis: Option<isize>) => core,
);

macro_rules! op_tuple2 {
    ($($name:ident($($arg:ident: $ty:ty),*) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyExtraOperand + ?Sized>(a: &A, $($arg: $ty),*) -> A::Tuple2Output {
                A::finish_tuple2(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_tuple2!(
    modf() => core,
    frexp() => core,
    triu_indices_from(k: isize) => core,
    tril_indices_from(k: isize) => core,
);

pub fn divmod<A: NumpyExtraOperand + ?Sized, B: NumpyOperand + ?Sized>(
    x: &A,
    y: &B,
) -> A::Tuple2Output {
    A::finish_tuple2((|| ufuncs::divmod(&x.core_value()?, &y.core_value()?))())
}

macro_rules! op_vec {
    ($($name:ident($($arg:ident: $ty:ty),*) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyExtraOperand + ?Sized>(a: &A, $($arg: $ty),*) -> A::VecOutput {
                A::finish_vec(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_vec!(
    unstack(axis: isize) => core,
    unravel_index(shape: &[usize]) => core,
    diag_indices_from() => core,
);

macro_rules! op_scalar {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyExtraOperand + ?Sized>(
                a: &A,
                $($arg: $ty),*
            ) -> A::ScalarOutput<$ret> {
                A::finish_scalar(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_scalar!(
    ndim() -> usize => core,
    shape() -> Vec<usize> => core,
    size(axis: Option<isize>) -> usize => core,
    nanargmax() -> isize => core,
    nanargmin() -> isize => core,
    isscalar() -> bool => core,
);

fn operands_to_cores<A: NumpyOperand>(arrays: &[A]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    arrays.iter().map(NumpyOperand::core_value).collect()
}

pub fn concatenate<A: NumpyOperand>(arrays: &[A], axis: isize) -> A::Output {
    A::finish(operands_to_cores(arrays).and_then(|v| core::concatenate(&v, axis)))
}

pub fn row_stack<A: NumpyOperand>(arrays: &[A]) -> A::Output {
    A::finish(operands_to_cores(arrays).and_then(|v| core::row_stack(&v)))
}

pub fn ravel_multi_index<A: NumpyOperand>(multi_index: &[A], dims: &[usize]) -> A::Output {
    A::finish(operands_to_cores(multi_index).and_then(|v| core::ravel_multi_index(&v, dims)))
}

pub fn ix_<A: NumpyExtraOperand>(args: &[A]) -> A::VecOutput {
    A::finish_vec(operands_to_cores(args).and_then(|v| core::ix_(&v)))
}

pub fn put<A: NumpyOperand + ?Sized, V: NumpyOperand + ?Sized>(
    a: &A,
    ind: &[isize],
    v: &V,
    mode: &str,
) -> A::Output {
    A::finish((|| indexing::put(&a.core_value()?, ind, &v.core_value()?, mode))())
}

pub fn place<A: NumpyOperand + ?Sized, M: NumpyOperand + ?Sized, V: NumpyOperand + ?Sized>(
    arr: &A,
    mask: &M,
    vals: &V,
) -> A::Output {
    A::finish((|| indexing::place(&arr.core_value()?, &mask.core_value()?, &vals.core_value()?))())
}

pub fn put_along_axis<
    A: NumpyOperand + ?Sized,
    I: NumpyOperand + ?Sized,
    V: NumpyOperand + ?Sized,
>(
    arr: &A,
    indices: &I,
    values: &V,
    axis: isize,
) -> A::Output {
    A::finish((|| {
        indexing::put_along_axis(
            &arr.core_value()?,
            &indices.core_value()?,
            &values.core_value()?,
            axis,
        )
    })())
}

pub fn insert<A: NumpyOperand + ?Sized, V: NumpyOperand + ?Sized>(
    arr: &A,
    index: usize,
    values: &V,
) -> A::Output {
    A::finish((|| core::insert(&arr.core_value()?, index, &values.core_value()?))())
}

pub fn trapezoid<A: NumpyOperand + ?Sized>(y: &A, x: Option<&A>, dx: f32) -> A::Output {
    A::finish((|| {
        let xv = x.map(NumpyOperand::core_value).transpose()?;
        core::trapezoid(&y.core_value()?, xv.as_ref(), dx)
    })())
}

/// Index dtype Python uses when the caller does not name one: `dtypes.int_`
/// (int32 with x64 off, int64 with x64 on).
fn default_index_dtype() -> DType {
    crate::_src::dtypes::default_int_dtype(&crate::_src::abstract_arrays::dtype_config())
}

pub fn argmax<A: NumpyOperand + ?Sized>(
    a: &A,
    axis: Option<isize>,
    index_dtype: Option<DType>,
) -> A::Output {
    A::finish(a.core_value().and_then(|v| {
        core::argmax(&v, axis, index_dtype.unwrap_or_else(default_index_dtype))
    }))
}

pub fn argmin<A: NumpyOperand + ?Sized>(
    a: &A,
    axis: Option<isize>,
    index_dtype: Option<DType>,
) -> A::Output {
    A::finish(a.core_value().and_then(|v| {
        core::argmin(&v, axis, index_dtype.unwrap_or_else(default_index_dtype))
    }))
}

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
    round(decimals: i32) => core,
    around(decimals: i32) => core,
    angle(deg: bool) => core,
    rot90(k: isize, axes: (isize, isize)) => core,
    unwrap(discont: Option<f64>, period: f64) => core,
    trim_zeros(trim: &str) => core,
    histogram_bin_edges(bins: usize, range: Option<(f64, f64)>) => core,
    vander(n: Option<usize>, increasing: bool) => core,
    packbits(bitorder: &str) => core,
    unpackbits(bitorder: &str) => core,
    delete(indices: &[isize]) => core,
    gradient(spacing: f64) => core,
    resize(new_shape: &[usize]) => core,
    moveaxis(source: isize, destination: isize) => core,
    rollaxis(axis: isize, start: isize) => core,
    repeat(repeats: usize, axis: Option<isize>) => core,
    cov(ddof: f64) => core,
    roll(shifts: &[isize], axes: Option<&[isize]>) => indexing,
    flip(axes: Option<&[isize]>) => indexing,
    take(indices: &[i64], axis: Option<isize>) => indexing,
    zeros_like(dtype: Option<DType>) => array_creation,
    ones_like(dtype: Option<DType>) => array_creation,
    empty_like(dtype: Option<DType>) => array_creation,
    full_like(fill_value: crate::_src::ndarray_host::NdArrayScalar) => array_creation,
    nan_to_num(nan: f32, posinf: f32, neginf: f32) => ufuncs,
    prod(axis: Option<&[isize]>, keepdims: bool) => reductions,
    max(axis: Option<&[isize]>, keepdims: bool) => reductions,
    min(axis: Option<&[isize]>, keepdims: bool) => reductions,
    any(axis: Option<&[isize]>, keepdims: bool) => reductions,
    all(axis: Option<&[isize]>, keepdims: bool) => reductions,
    var(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    std(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    ptp(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nansum(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanprod(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanmin(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanmax(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanmean(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanvar(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    nanstd(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    quantile(q: f64, skip_nan: bool) => reductions,
    percentile(q: f64, skip_nan: bool) => reductions,
    cumsum(axis: Option<isize>, dtype: Option<DType>) => reductions,
    cumprod(axis: Option<isize>, dtype: Option<DType>) => reductions,
    nancumsum(axis: Option<isize>) => reductions,
    nancumprod(axis: Option<isize>) => reductions,
    count_nonzero(axis: Option<&[isize]>, keepdims: bool) => reductions,
    sort(axis: Option<isize>, stable: bool, descending: bool) => sorting,
    argsort(axis: Option<isize>, stable: bool, descending: bool) => sorting,
    partition(kth: isize, axis: isize) => sorting,
    argpartition(kth: isize, axis: isize) => sorting,
);

pub fn diff<A: NumpyOperand + ?Sized>(
    a: &A,
    n: usize,
    axis: isize,
    prepend: Option<&A>,
    append: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let av = a.core_value()?;
        let pre = prepend.map(NumpyOperand::core_value).transpose()?;
        let app = append.map(NumpyOperand::core_value).transpose()?;
        indexing::diff(&av, n, axis, pre.as_ref(), app.as_ref())
    })())
}

pub fn interp<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized, C: NumpyOperand + ?Sized>(
    x: &A,
    xp: &B,
    fp: &C,
    left: Option<f64>,
    right: Option<f64>,
) -> A::Output {
    A::finish((|| {
        core::interp(
            &x.core_value()?,
            &xp.core_value()?,
            &fp.core_value()?,
            left,
            right,
        )
    })())
}

pub fn pad<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    x: &A,
    pad_width: &[(isize, isize)],
    constant_value: &B,
) -> A::Output {
    A::finish((|| core::pad(&x.core_value()?, pad_width, &constant_value.core_value()?))())
}

pub fn take_along_axis<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    arr: &A,
    indices: &B,
    axis: Option<isize>,
    wrap_negative: bool,
    mode: &str,
    fill_value: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let fill = fill_value.map(NumpyOperand::core_value).transpose()?;
        indexing::take_along_axis(
            &arr.core_value()?,
            &indices.core_value()?,
            axis,
            wrap_negative,
            mode,
            fill.as_ref(),
        )
    })())
}

pub fn bincount<A: NumpyOperand + ?Sized>(
    x: &A,
    weights: Option<&A>,
    minlength: usize,
) -> A::Output {
    A::finish((|| {
        let w = weights.map(NumpyOperand::core_value).transpose()?;
        core::bincount(&x.core_value()?, w.as_ref(), minlength)
    })())
}

pub fn average<A: NumpyOperand + ?Sized>(
    a: &A,
    axis: Option<&[isize]>,
    weights: Option<&A>,
    keepdims: bool,
) -> A::Output {
    A::finish((|| {
        let w = weights.map(NumpyOperand::core_value).transpose()?;
        core::average(&a.core_value()?, axis, w.as_ref(), keepdims)
    })())
}

pub fn searchsorted<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    v: &B,
    side: &str,
    sorter: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let s = sorter.map(NumpyOperand::core_value).transpose()?;
        sorting::searchsorted(&a.core_value()?, &v.core_value()?, side, s.as_ref())
    })())
}

pub fn tensordot<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    axes_a: &[usize],
    axes_b: &[usize],
) -> A::Output {
    A::finish((|| {
        let av = a.core_value()?;
        let bv = b.core_value()?;
        if A::PUBLIC {
            let a = Array::from_core(av)?;
            let b = Array::from_core(bv)?;
            let dtype = a.binary_dtype(&b)?;
            tensor_contractions::tensordot(
                &a.cast(dtype)?.to_core()?,
                &b.cast(dtype)?.to_core()?,
                axes_a,
                axes_b,
            )
        } else {
            tensor_contractions::tensordot(&av, &bv, axes_a, axes_b)
        }
    })())
}

pub fn isin<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    element: &A,
    test_elements: &B,
    invert: bool,
) -> A::Output {
    A::finish((|| setops::isin(&element.core_value()?, &test_elements.core_value()?, invert))())
}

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
/// Convenience wrapper over `reductions::sum` taking an explicit axis slice;
/// prefer [`sum`] when matching the canonical single-axis/all-axis signature.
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
/// Borrowed-slice wrapper over `core::stack` returning a concrete [`Array`].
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
    value: crate::_src::ndarray_host::NdArrayScalar,
) -> Result<Array, CoreIrError> {
    Array::from_core(array_creation::full(shape, value)?)
}
pub fn full_array(shape: &[usize], value: crate::_src::ndarray_host::NdArrayScalar) -> Array {
    or_panic(try_full_array(shape, value))
}

fn arrays_to_cores(arrays: &[&Array]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    arrays.iter().map(|a| a.to_core()).collect()
}

fn cores_to_arrays(values: Vec<CoreIrValue>) -> Result<Vec<Array>, CoreIrError> {
    values.into_iter().map(Array::from_core).collect()
}

macro_rules! creation_alias {
    ($name:ident, $try_name:ident, $target:path, ($($arg:ident: $ty:ty),*)) => {
        pub fn $try_name($($arg: $ty),*) -> Result<Array, CoreIrError> {
            Array::from_core($target($($arg),*)?)
        }
        pub fn $name($($arg: $ty),*) -> Array {
            or_panic($try_name($($arg),*))
        }
    };
}

creation_alias!(empty_array, try_empty_array, array_creation::empty, (shape: &[usize], dtype: DType));
creation_alias!(logspace_array, try_logspace_array, array_creation::logspace, (start: f64, stop: f64, num: usize, base: f64, endpoint: bool, dtype: DType));
creation_alias!(geomspace_array, try_geomspace_array, array_creation::geomspace, (start: f64, stop: f64, num: usize, endpoint: bool, dtype: DType));
creation_alias!(identity_array, try_identity_array, array_creation::identity, (n: usize, dtype: DType));
creation_alias!(tri_array, try_tri_array, core::tri, (n: usize, m: Option<usize>, k: isize, dtype: DType));
creation_alias!(blackman_array, try_blackman_array, window_functions::blackman, (m: isize));
creation_alias!(bartlett_array, try_bartlett_array, window_functions::bartlett, (m: isize));
creation_alias!(hamming_array, try_hamming_array, window_functions::hamming, (m: isize));
creation_alias!(hanning_array, try_hanning_array, window_functions::hanning, (m: isize));
creation_alias!(kaiser_array, try_kaiser_array, window_functions::kaiser, (m: isize, beta: f64));
creation_alias!(indices_array, try_indices_array, core::indices, (dimensions: &[usize]));

pub fn try_diag_indices_arrays(n: usize, ndim: usize) -> Result<Vec<Array>, CoreIrError> {
    cores_to_arrays(core::diag_indices(n, ndim)?)
}
pub fn diag_indices_arrays(n: usize, ndim: usize) -> Vec<Array> {
    or_panic(try_diag_indices_arrays(n, ndim))
}

macro_rules! tuple2_creation_alias {
    ($($name:ident, $try_name:ident => $target:path),+ $(,)?) => {
        $(
            pub fn $try_name(
                n: usize,
                k: isize,
                m: Option<usize>,
            ) -> Result<(Array, Array), CoreIrError> {
                let (r, c) = $target(n, k, m)?;
                Ok((Array::from_core(r)?, Array::from_core(c)?))
            }
            pub fn $name(n: usize, k: isize, m: Option<usize>) -> (Array, Array) {
                or_panic($try_name(n, k, m))
            }
        )+
    };
}
tuple2_creation_alias!(
    triu_indices_array, try_triu_indices_array => core::triu_indices,
    tril_indices_array, try_tril_indices_array => core::tril_indices,
);

macro_rules! slice_to_array {
    ($($name:ident, $try_name:ident => $target:path),+ $(,)?) => {
        $(
            pub fn $try_name(arrays: &[&Array]) -> Result<Array, CoreIrError> {
                Array::from_core($target(&arrays_to_cores(arrays)?)?)
            }
            pub fn $name(arrays: &[&Array]) -> Array {
                or_panic($try_name(arrays))
            }
        )+
    };
}

slice_to_array!(
    vstack_arrays, try_vstack_arrays => core::vstack,
    hstack_arrays, try_hstack_arrays => core::hstack,
    dstack_arrays, try_dstack_arrays => core::dstack,
    column_stack_arrays, try_column_stack_arrays => core::column_stack,
);

macro_rules! split_helper {
    ($($name:ident, $try_name:ident($($arg:ident: $ty:ty),*) => $target:path),+ $(,)?) => {
        $(
            pub fn $try_name(ary: impl Borrow<Array>, $($arg: $ty),*) -> Result<Vec<Array>, CoreIrError> {
                cores_to_arrays($target(&ary.borrow().to_core()?, $($arg),*)?)
            }
            pub fn $name(ary: impl Borrow<Array>, $($arg: $ty),*) -> Vec<Array> {
                or_panic($try_name(ary, $($arg),*))
            }
        )+
    };
}

split_helper!(
    split_arrays, try_split_arrays(sections: usize, axis: isize) => core::split,
    array_split_arrays, try_array_split_arrays(sections: usize, axis: isize) => core::array_split,
    hsplit_arrays, try_hsplit_arrays(sections: usize) => core::hsplit,
    vsplit_arrays, try_vsplit_arrays(sections: usize) => core::vsplit,
    dsplit_arrays, try_dsplit_arrays(sections: usize) => core::dsplit,
    nonzero_arrays, try_nonzero_arrays(size: Option<usize>, fill_value: Option<i64>) => indexing::nonzero,
);

pub fn try_broadcast_arrays_vec(args: &[&Array]) -> Result<Vec<Array>, CoreIrError> {
    cores_to_arrays(core::broadcast_arrays(&arrays_to_cores(args)?)?)
}
pub fn broadcast_arrays_vec(args: &[&Array]) -> Vec<Array> {
    or_panic(try_broadcast_arrays_vec(args))
}

pub fn try_meshgrid_arrays(xi: &[&Array], indexing: &str) -> Result<Vec<Array>, CoreIrError> {
    cores_to_arrays(core::meshgrid(&arrays_to_cores(xi)?, indexing)?)
}
pub fn meshgrid_arrays(xi: &[&Array], indexing: &str) -> Vec<Array> {
    or_panic(try_meshgrid_arrays(xi, indexing))
}

pub fn try_choose_arrays(a: impl Borrow<Array>, choices: &[&Array]) -> Result<Array, CoreIrError> {
    Array::from_core(core::choose(
        &a.borrow().to_core()?,
        &arrays_to_cores(choices)?,
    )?)
}
pub fn choose_arrays(a: impl Borrow<Array>, choices: &[&Array]) -> Array {
    or_panic(try_choose_arrays(a, choices))
}

pub fn try_select_arrays(
    condlist: &[&Array],
    choicelist: &[&Array],
    default: impl Borrow<Array>,
) -> Result<Array, CoreIrError> {
    Array::from_core(core::select(
        &arrays_to_cores(condlist)?,
        &arrays_to_cores(choicelist)?,
        &default.borrow().to_core()?,
    )?)
}
pub fn select_arrays(
    condlist: &[&Array],
    choicelist: &[&Array],
    default: impl Borrow<Array>,
) -> Array {
    or_panic(try_select_arrays(condlist, choicelist, default))
}

pub fn try_lexsort_arrays(
    keys: &[&Array],
    axis: isize,
    batch_size: usize,
) -> Result<Array, CoreIrError> {
    Array::from_core(sorting::lexsort(&arrays_to_cores(keys)?, axis, batch_size)?)
}
pub fn lexsort_arrays(keys: &[&Array], axis: isize, batch_size: usize) -> Array {
    or_panic(try_lexsort_arrays(keys, axis, batch_size))
}

pub fn try_histogram_array(
    a: impl Borrow<Array>,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(Array, Array), CoreIrError> {
    let (hist, edges) = core::histogram(&a.borrow().to_core()?, bins, range)?;
    Ok((Array::from_core(hist)?, Array::from_core(edges)?))
}
/// Concrete-[`Array`] wrapper over `core::histogram`; prefer [`histogram`]
/// for generic [`NumpyOperand`] callers.
pub fn histogram_array(
    a: impl Borrow<Array>,
    bins: usize,
    range: Option<(f64, f64)>,
) -> (Array, Array) {
    or_panic(try_histogram_array(a, bins, range))
}

/// Array-facing result of [`unique_array`].
pub struct UniqueArrayResult {
    pub values: Array,
    pub indices: Option<Array>,
    pub inverse: Option<Array>,
    pub counts: Option<Array>,
}

#[allow(clippy::too_many_arguments)]
pub fn try_unique_array(
    ar: impl Borrow<Array>,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    axis: Option<isize>,
    equal_nan: bool,
    size: Option<usize>,
    fill_value: Option<&Array>,
) -> Result<UniqueArrayResult, CoreIrError> {
    let fill = fill_value.map(Array::to_core).transpose()?;
    let res = setops::unique(
        &ar.borrow().to_core()?,
        return_index,
        return_inverse,
        return_counts,
        axis,
        equal_nan,
        size,
        fill.as_ref(),
    )?;
    Ok(UniqueArrayResult {
        values: Array::from_core(res.values)?,
        indices: res.indices.map(Array::from_core).transpose()?,
        inverse: res.inverse.map(Array::from_core).transpose()?,
        counts: res.counts.map(Array::from_core).transpose()?,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn unique_array(
    ar: impl Borrow<Array>,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    axis: Option<isize>,
    equal_nan: bool,
    size: Option<usize>,
    fill_value: Option<&Array>,
) -> UniqueArrayResult {
    or_panic(try_unique_array(
        ar,
        return_index,
        return_inverse,
        return_counts,
        axis,
        equal_nan,
        size,
        fill_value,
    ))
}

pub fn try_einsum_arrays(subscripts: &str, operands: &[&Array]) -> Result<Array, CoreIrError> {
    use crate::_src::core::{SourceError, SourceErrorClass};
    use crate::_src::dtypes::{
        ArrayDType, DTypeInput, canonicalize_dtype, lattice_builtin_result_type,
    };
    use crate::_src::ndarray_host::{NdArrayValue, Num, num_to_f64, nums_to_storage, storage_to_nums};

    let mut prepared: Vec<(Vec<usize>, Vec<f64>)> = Vec::with_capacity(operands.len());
    let mut dtypes_in = Vec::with_capacity(operands.len());
    for &op in operands {
        let host = op.to_host()?;
        dtypes_in.push(DTypeInput::Array(ArrayDType::strong(host.dtype())));
        let data: Vec<f64> = storage_to_nums(host.storage())
            .into_iter()
            .map(num_to_f64)
            .collect();
        prepared.push((host.shape().to_vec(), data));
    }
    let refs: Vec<(&[usize], &[f64])> = prepared
        .iter()
        .map(|(s, d)| (s.as_slice(), d.as_slice()))
        .collect();
    let (shape, data) = einsum::einsum(subscripts, &refs)?;
    let cfg = crate::_src::abstract_arrays::dtype_config();
    let out_dtype = if dtypes_in.is_empty() {
        DType::Float32
    } else {
        let (dt, _) = lattice_builtin_result_type(&cfg, &dtypes_in)
            .map_err(|e| CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, e.to_string())))?;
        canonicalize_dtype(&cfg, dt)
    };
    let nums: Vec<Num> = data.into_iter().map(Num::F).collect();
    let host = NdArrayValue::from_storage(shape, nums_to_storage(&nums, out_dtype))
        .map_err(|e| core::shape_error(e.to_string()))?;
    Ok(Array::from_host(host))
}

pub fn einsum_arrays(subscripts: &str, operands: &[&Array]) -> Array {
    or_panic(try_einsum_arrays(subscripts, operands))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_wrappers_cover_all_new_numpy_ops() {
        // Higher-ranked fn-pointer checks for both CoreIrValue and Array
        let _u_core: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = log10;
        let _u_arr: fn(&Array) -> Array = log10;
        let _b_core: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> =
            bitwise_and;
        let _b_arr: fn(&Array, &Array) -> Array = bitwise_and;

        // Ufuncs
        let a = array([7_i32, 8, 9]);
        let b = array([3_i32, 3, 4]);
        assert_eq!(mod_(&a, &b).as_i32_vec().unwrap(), vec![1, 2, 1]);
        assert_eq!(bitwise_and(&a, &b).as_i32_vec().unwrap(), vec![3, 0, 0]);
        assert_eq!(bitwise_or(&a, &b).as_i32_vec().unwrap(), vec![7, 11, 13]);
        assert_eq!(bitwise_xor(&a, &b).as_i32_vec().unwrap(), vec![4, 11, 13]);
        assert_eq!(invert(&array([0_i32, -1])).as_i32_vec().unwrap(), vec![-1, 0]);
        assert_eq!(left_shift(&array([1_i32, 2]), &array([2_i32, 3])).as_i32_vec().unwrap(), vec![4, 16]);
        assert_eq!(right_shift(&array([8_i32, 16]), &array([1_i32, 2])).as_i32_vec().unwrap(), vec![4, 4]);
        assert_eq!(log10(&array([1.0_f32, 100.0])).as_f32_vec().unwrap(), vec![0.0, 2.0]);
        assert_eq!(rint(&array([1.5_f32, 2.5])).as_f32_vec().unwrap(), vec![2.0, 2.0]);
        let special = array([1.0_f32, f32::NAN, f32::INFINITY]);
        assert_eq!(isnan(&special).shape(), &[3]);
        assert_eq!(isinf(&special).shape(), &[3]);
        assert_eq!(isfinite(&special).shape(), &[3]);
        assert_eq!(nan_to_num(&special, 0.0, 9.0, -9.0).as_f32_vec().unwrap(), vec![1.0, 0.0, 9.0]);

        // Creation
        assert_eq!(empty_like(&a, None).shape(), &[3]);
        assert_eq!(empty_array(&[2, 3], DType::Float32).shape(), &[2, 3]);
        assert_eq!(logspace_array(0.0, 2.0, 3, 10.0, true, DType::Float32).shape(), &[3]);
        assert_eq!(geomspace_array(1.0, 100.0, 3, true, DType::Float32).shape(), &[3]);
        assert_eq!(identity_array(3, DType::Float32).shape(), &[3, 3]);
        assert_eq!(tri_array(3, None, 0, DType::Float32).shape(), &[3, 3]);

        // Rounding / math / indexing
        let f = array([1.25_f32, -2.75, 3.5]);
        assert_eq!(round(&f, 0).as_f32_vec().unwrap(), vec![1.0, -3.0, 4.0]);
        assert_eq!(trunc(&f).as_f32_vec().unwrap(), vec![1.0, -2.0, 3.0]);
        assert_eq!(fix(&f).as_f32_vec().unwrap(), vec![1.0, -2.0, 3.0]);
        assert_eq!(diff(&array([1.0_f32, 4.0, 9.0]), 1, -1, None, None).as_f32_vec().unwrap(), vec![3.0, 5.0]);
        assert_eq!(gradient(&array([1.0_f32, 2.0, 4.0]), 1.0).shape(), &[3]);
        assert_eq!(interp(&array([1.5_f32]), &array([1.0_f32, 2.0]), &array([10.0_f32, 20.0]), None, None).as_f32_vec().unwrap(), vec![15.0]);
        assert_eq!(roll(&a, &[1], None).as_i32_vec().unwrap(), vec![9, 7, 8]);
        assert_eq!(flip(&a, None).as_i32_vec().unwrap(), vec![9, 8, 7]);
        assert_eq!(pad(&array([1.0_f32, 2.0]), &[(1, 1)], &array(0.0_f32)).as_f32_vec().unwrap(), vec![0.0, 1.0, 2.0, 0.0]);
        assert_eq!(take(&a, &[2, 0], Some(0)).as_i32_vec().unwrap(), vec![9, 7]);
        let m = array([[1.0_f32, 2.0], [3.0, 4.0]]);
        assert_eq!(take_along_axis(&m, &array([[1_i32], [0]]), Some(1), true, "fill", None).as_f32_vec().unwrap(), vec![2.0, 3.0]);
        assert_eq!(argwhere(&array([0_i32, 5, 0, 2])).shape(), &[2, 1]);
        assert_eq!(bincount(&array([0_i32, 1, 1, 2]), None, 0).shape(), &[3]);
        assert_eq!(resize(&array([1_i32, 2]), &[2, 2]).as_i32_vec().unwrap(), vec![1, 2, 1, 2]);
        let t3 = zeros(&[2, 3, 4], DType::Float32);
        assert_eq!(moveaxis(&t3, 0, 2).shape(), &[3, 4, 2]);
        assert_eq!(rollaxis(&t3, 2, 0).shape(), &[4, 2, 3]);
        assert_eq!(repeat(&array([1_i32, 2]), 2, Some(0)).as_i32_vec().unwrap(), vec![1, 1, 2, 2]);
        assert_eq!(cov(&array([1.0_f32, 2.0, 3.0]), 1.0).shape(), &[] as &[usize]);
        assert_eq!(corrcoef(&array([1.0_f32, 2.0, 3.0])).shape(), &[] as &[usize]);
        assert_eq!(average(&array([1.0_f32, 3.0]), None, None, false).as_f32_vec().unwrap(), vec![2.0]);
        assert_eq!(nonzero_arrays(&array([0_i32, 2, 0, 4]), None, None)[0].as_i32_vec().unwrap(), vec![1, 3]);
        let (hist, edges) = histogram_array(&array([0.5_f32, 1.5, 2.5]), 3, Some((0.0, 3.0)));
        assert_eq!(hist.shape(), &[3]);
        assert_eq!(edges.shape(), &[4]);

        // Stats & cumulative
        let s = array([1.0_f32, 2.0, 3.0, 4.0]);
        assert_eq!(median(&s).as_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(quantile(&s, 0.5, false).as_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(percentile(&s, 50.0, false).as_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(cumsum(&s, Some(0), None).as_f32_vec().unwrap(), vec![1.0, 3.0, 6.0, 10.0]);
        assert_eq!(cumprod(&s, Some(0), None).as_f32_vec().unwrap(), vec![1.0, 2.0, 6.0, 24.0]);
        assert_eq!(nancumsum(&array([1.0_f32, f32::NAN, 2.0]), Some(0)).as_f32_vec().unwrap(), vec![1.0, 1.0, 3.0]);
        assert_eq!(nancumprod(&array([2.0_f32, f32::NAN, 3.0]), Some(0)).as_f32_vec().unwrap(), vec![2.0, 2.0, 6.0]);
        assert_eq!(count_nonzero(&array([0_i32, 1, 2, 0]), None, false).as_i32_vec().unwrap(), vec![2]);

        // Sorting
        let u = array([3_i32, 1, 2]);
        assert_eq!(sort(&u, Some(0), true, false).as_i32_vec().unwrap(), vec![1, 2, 3]);
        assert_eq!(argsort(&u, Some(0), true, false).as_i32_vec().unwrap(), vec![1, 2, 0]);
        assert_eq!(partition(&u, 1, 0).shape(), &[3]);
        assert_eq!(argpartition(&u, 1, 0).shape(), &[3]);
        assert_eq!(searchsorted(&array([1_i32, 2, 4]), &array([3_i32]), "left", None).as_i32_vec().unwrap(), vec![2]);
        assert_eq!(lexsort_arrays(&[&array([1_i32, 0]), &array([2_i32, 2])], -1, 100).as_i32_vec().unwrap(), vec![1, 0]);

        // Contractions & einsum
        let v1 = array([1.0_f32, 2.0]);
        let v2 = array([3.0_f32, 4.0]);
        assert_eq!(vdot(&v1, &v2).as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(inner(&v1, &v2).as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(outer(&v1, &v2).as_f32_vec().unwrap(), vec![3.0, 4.0, 6.0, 8.0]);
        assert_eq!(tensordot(&v1, &v2, &[0], &[0]).as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(einsum_arrays("i,i->", &[&v1, &v2]).as_f32_vec().unwrap(), vec![11.0]);

        // Setops
        let s1 = array([1_i32, 2, 3]);
        let s2 = array([2_i32, 3, 4]);
        assert_eq!(union1d(&s1, &s2).as_i32_vec().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(intersect1d(&s1, &s2).as_i32_vec().unwrap(), vec![2, 3]);
        assert_eq!(setdiff1d(&s1, &s2).as_i32_vec().unwrap(), vec![1]);
        assert_eq!(setxor1d(&s1, &s2).as_i32_vec().unwrap(), vec![1, 4]);
        assert_eq!(isin(&s1, &s2, false).shape(), &[3]);
        let uniq = unique_array(&array([3_i32, 1, 2, 1]), true, true, true, None, false, None, None);
        assert_eq!(uniq.values.as_i32_vec().unwrap(), vec![1, 2, 3]);
        assert!(uniq.indices.is_some() && uniq.inverse.is_some() && uniq.counts.is_some());

        // Slice / multi-array helpers
        assert_eq!(vstack_arrays(&[&v1, &v2]).shape(), &[2, 2]);
        assert_eq!(hstack_arrays(&[&v1, &v2]).shape(), &[4]);
        assert_eq!(dstack_arrays(&[&v1, &v2]).shape(), &[1, 2, 2]);
        assert_eq!(column_stack_arrays(&[&v1, &v2]).shape(), &[2, 2]);
        assert_eq!(broadcast_arrays_vec(&[&v1, &array(1.0_f32)])[1].shape(), &[2]);
        assert_eq!(split_arrays(&s, 2, 0).len(), 2);
        assert_eq!(array_split_arrays(&u, 2, 0).len(), 2);
        assert_eq!(hsplit_arrays(&m, 2).len(), 2);
        assert_eq!(vsplit_arrays(&m, 2).len(), 2);
        assert_eq!(dsplit_arrays(&zeros(&[1, 1, 2], DType::Float32), 2).len(), 2);
        assert_eq!(meshgrid_arrays(&[&v1, &v2], "xy").len(), 2);
        assert_eq!(choose_arrays(&array([0_i32, 1]), &[&v1, &v2]).as_f32_vec().unwrap(), vec![1.0, 4.0]);
        let cond = array([true, false]);
        assert_eq!(select_arrays(&[&cond], &[&v1], &array(0.0_f32)).as_f32_vec().unwrap(), vec![1.0, 0.0]);
    }

    #[test]
    fn array_wrappers_cover_all_extra_numpy_ops() {
        // Higher-ranked fn-pointer coercion checks for CoreIrValue and Array
        let _u_c: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = positive;
        let _u_a: fn(&Array) -> Array = positive;
        let _b_c: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> = true_divide;
        let _b_a: fn(&Array, &Array) -> Array = true_divide;
        let _t_c: fn(&CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = modf;
        let _t_a: fn(&Array) -> (Array, Array) = modf;
        let _dm_c: fn(&CoreIrValue, &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = divmod;
        let _dm_a: fn(&Array, &Array) -> (Array, Array) = divmod;
        let _v_c: fn(&CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> = diag_indices_from;
        let _v_a: fn(&Array) -> Vec<Array> = diag_indices_from;
        let _s_c: fn(&CoreIrValue) -> Result<usize, CoreIrError> = ndim;
        let _s_a: fn(&Array) -> usize = ndim;

        // 1. asarray (legacy CoreIrValue + Array + asarray_array)
        let legacy: CoreIrValue = asarray([1.0_f32, 2.0]).unwrap();
        assert_eq!(shape(&legacy).unwrap(), vec![2]);
        let a = array([1.0_f32, 2.0, 3.0]);
        assert_eq!(asarray(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(asarray(a.clone()).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(asarray_array([4.0_f32, 5.0]).as_f32_vec().unwrap(), vec![4.0, 5.0]);

        // 2. 19 ufuncs
        assert_eq!(true_divide(&array([3_i32]), &array([2_i32])).as_f32_vec().unwrap(), vec![1.5]);
        assert_eq!(positive(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert!((deg2rad(&array([180.0_f32])).as_f32_vec().unwrap()[0] - std::f32::consts::PI).abs() < 1e-5);
        assert!((radians(&array([180.0_f32])).as_f32_vec().unwrap()[0] - std::f32::consts::PI).abs() < 1e-5);
        assert!((rad2deg(&array([std::f32::consts::PI])).as_f32_vec().unwrap()[0] - 180.0).abs() < 1e-4);
        assert!((degrees(&array([std::f32::consts::PI])).as_f32_vec().unwrap()[0] - 180.0).abs() < 1e-4);
        assert_eq!(absolute(&array([-3.0_f32, 4.0])).as_f32_vec().unwrap(), vec![3.0, 4.0]);
        assert_eq!(fabs(&array([-3.0_f32, 4.0])).as_f32_vec().unwrap(), vec![3.0, 4.0]);
        let infs = array([f32::INFINITY, f32::NEG_INFINITY, 0.0]);
        assert_eq!(isposinf(&infs).shape(), &[3]);
        assert_eq!(isneginf(&infs).shape(), &[3]);
        let (q, r) = divmod(&array([7_i32]), &array([3_i32]));
        assert_eq!((q.as_i32_vec().unwrap(), r.as_i32_vec().unwrap()), (vec![2], vec![1]));
        assert_eq!(ldexp(&array([1.5_f32]), &array([2_i32])).as_f32_vec().unwrap(), vec![6.0]);
        assert_eq!(bitwise_not(&array([0_i32, -1])).as_i32_vec().unwrap(), vec![-1, 0]);
        assert_eq!(bitwise_invert(&array([0_i32, -1])).as_i32_vec().unwrap(), vec![-1, 0]);
        assert_eq!(real(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(imag(&a).as_f32_vec().unwrap(), vec![0.0, 0.0, 0.0]);
        assert_eq!(conj(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(conjugate(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(float_power(&array([2_i32]), &array([3_i32])).as_f32_vec().unwrap(), vec![8.0]);

        // 3. 9 NaN/ptp reductions
        let nan_v = array([1.0_f32, f32::NAN, 5.0]);
        assert_eq!(ptp(&array([2.0_f32, 9.0, 4.0]), None, false).as_f32_vec().unwrap(), vec![7.0]);
        assert_eq!(nansum(&nan_v, None, false).as_f32_vec().unwrap(), vec![6.0]);
        assert_eq!(nanprod(&nan_v, None, false).as_f32_vec().unwrap(), vec![5.0]);
        assert_eq!(nanmin(&nan_v, None, false).as_f32_vec().unwrap(), vec![1.0]);
        assert_eq!(nanmax(&nan_v, None, false).as_f32_vec().unwrap(), vec![5.0]);
        assert_eq!(nanmean(&nan_v, None, false).as_f32_vec().unwrap(), vec![3.0]);
        assert_eq!(nanvar(&nan_v, None, 0.0, false).as_f32_vec().unwrap(), vec![4.0]);
        assert_eq!(nanstd(&nan_v, None, 0.0, false).as_f32_vec().unwrap(), vec![2.0]);
        assert_eq!(nanmedian(&nan_v).as_f32_vec().unwrap(), vec![3.0]);

        // 4. 3 indexing ops
        assert_eq!(put(&a, &[1], &array([9.0_f32]), "clip").as_f32_vec().unwrap(), vec![1.0, 9.0, 3.0]);
        assert_eq!(place(&a, &array([true, false, true]), &array([8.0_f32])).as_f32_vec().unwrap(), vec![8.0, 2.0, 8.0]);
        let m2 = array([[1.0_f32, 2.0], [3.0, 4.0]]);
        assert_eq!(
            put_along_axis(&m2, &array([[1_i32], [0]]), &array([[9.0_f32], [8.0]]), 1).as_f32_vec().unwrap(),
            vec![1.0, 9.0, 8.0, 4.0]
        );

        // 5. 2 contractions
        let v1 = array([1.0_f32, 2.0]);
        let v2 = array([3.0_f32, 4.0]);
        assert_eq!(kron(&v1, &v2).as_f32_vec().unwrap(), vec![3.0, 4.0, 6.0, 8.0]);
        assert_eq!(vecdot(&v1, &v2).as_f32_vec().unwrap(), vec![11.0]);

        // 6. 5 window creation helpers
        assert_eq!(blackman_array(5).shape(), &[5]);
        assert_eq!(bartlett_array(5).shape(), &[5]);
        assert_eq!(hamming_array(5).shape(), &[5]);
        assert_eq!(hanning_array(5).shape(), &[5]);
        assert_eq!(kaiser_array(5, 2.0).shape(), &[5]);

        // 7. All 52 lax_numpy ops
        assert_eq!(concatenate(&[&v1, &v2], 0).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(row_stack(&[&v1, &v2]).shape(), &[2, 2]);
        assert_eq!(rot90(&m2, 1, (0, 1)).as_f32_vec().unwrap(), vec![2.0, 4.0, 1.0, 3.0]);
        assert_eq!(append(&v1, &v2, None).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(ndim(&m2), 2);
        assert_eq!(shape(&m2), vec![2, 2]);
        assert_eq!(size(&m2, None), 4);
        assert_eq!(size(&m2, Some(0)), 2);
        assert_eq!(isclose(&v1, &v1, 1e-5, 1e-5).shape(), &[2]);
        assert_eq!(allclose(&v1, &v1, 1e-5, 1e-5).shape(), &[] as &[usize]);
        assert_eq!(signbit(&array([-1.0_f32, 1.0])).shape(), &[2]);
        assert_eq!(sinc(&array([0.0_f32])).as_f32_vec().unwrap(), vec![1.0]);
        assert_eq!(heaviside(&array([-1.0_f32, 0.0, 1.0]), &array([0.5_f32])).as_f32_vec().unwrap(), vec![0.0, 0.5, 1.0]);
        assert_eq!(copysign(&array([3.0_f32, -4.0]), &array([-1.0_f32, 1.0])).as_f32_vec().unwrap(), vec![-3.0, 4.0]);
        assert_eq!(around(&array([1.25_f32, 2.75]), 0).as_f32_vec().unwrap(), vec![1.0, 3.0]);
        assert_eq!(angle(&array([1.0_f32, -1.0]), false).shape(), &[2]);
        assert_eq!(unstack(&m2, 0).len(), 2);
        assert_eq!(trapezoid(&a, None, 1.0).as_f32_vec().unwrap(), vec![4.0]);
        assert_eq!(diag_indices_arrays(3, 2).len(), 2);
        assert_eq!(triu_indices_array(2, 0, None).0.shape(), &[3]);
        assert_eq!(tril_indices_array(2, 0, None).0.shape(), &[3]);
        assert_eq!(digitize(&array([0.5_f32, 1.5]), &array([0.0_f32, 1.0, 2.0]), false).shape(), &[2]);
        assert_eq!(unwrap(&array([0.0_f32, 0.1]), None, 2.0 * std::f64::consts::PI).shape(), &[2]);
        assert_eq!(convolve(&v1, &v2, "full").as_f32_vec().unwrap(), vec![3.0, 10.0, 8.0]);
        assert_eq!(correlate(&v1, &v2, "valid").as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(cross(&array([1.0_f32, 0.0, 0.0]), &array([0.0_f32, 1.0, 0.0])).as_f32_vec().unwrap(), vec![0.0, 0.0, 1.0]);
        let rmi = ravel_multi_index(&[&array([0_i32, 1]), &array([1_i32, 2])], &[2, 3]);
        assert_eq!(rmi.as_i32_vec().unwrap(), vec![1, 5]);
        assert_eq!(unravel_index(&rmi, &[2, 3]).len(), 2);
        assert_eq!(nanargmax(&nan_v), 2);
        assert_eq!(nanargmin(&nan_v), 0);
        assert!(isscalar(&array(1.0_f32)));
        assert!(!isscalar(&a));
        assert_eq!(iscomplex(&a).shape(), &[3]);
        assert_eq!(isreal(&a).shape(), &[3]);
        assert_eq!(ediff1d(&a).as_f32_vec().unwrap(), vec![1.0, 1.0]);
        assert_eq!(flatnonzero(&array([0.0_f32, 2.0, 0.0, -1.0])).as_i32_vec().unwrap(), vec![1, 3]);
        assert_eq!(indices_array(&[2, 3]).shape(), &[2, 2, 3]);
        assert_eq!(diag_indices_from(&m2).len(), 2);
        assert_eq!(triu_indices_from(&m2, 0).0.shape(), &[3]);
        assert_eq!(tril_indices_from(&m2, 0).0.shape(), &[3]);
        assert_eq!(trim_zeros(&array([0.0_f32, 1.0, 2.0, 0.0]), "fb").as_f32_vec().unwrap(), vec![1.0, 2.0]);
        assert_eq!(extract(&array([0.0_f32, 1.0, 1.0]), &a).as_f32_vec().unwrap(), vec![2.0, 3.0]);
        assert_eq!(compress(&array([0.0_f32, 1.0]), &m2, Some(0)).as_f32_vec().unwrap(), vec![3.0, 4.0]);
        assert_eq!(histogram_bin_edges(&a, 2, Some((1.0, 3.0))).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(vander(&v1, Some(3), true).shape(), &[2, 3]);
        let packed = packbits(&array([1_i32, 0, 1, 0, 0, 0, 0, 0]), "big");
        assert_eq!(unpackbits(&packed, "big").shape(), &[8]);
        assert_eq!(delete(&a, &[1]).as_f32_vec().unwrap(), vec![1.0, 3.0]);
        assert_eq!(insert(&v1, 1, &array([9.0_f32])).as_f32_vec().unwrap(), vec![1.0, 9.0, 2.0]);
        let (frac, integ) = modf(&array([2.75_f32]));
        assert_eq!((frac.as_f32_vec().unwrap(), integ.as_f32_vec().unwrap()), (vec![0.75], vec![2.0]));
        let (mant, exp) = frexp(&array([8.0_f32]));
        assert_eq!((mant.as_f32_vec().unwrap(), exp.as_i32_vec().unwrap()), (vec![0.5], vec![4]));
        assert!(nextafter(&array([1.0_f32]), &array([2.0_f32])).as_f32_vec().unwrap()[0] > 1.0);
        assert!(spacing(&array([1.0_f32])).as_f32_vec().unwrap()[0] > 0.0);
        let grids = ix_(&[&v1, &a]);
        assert_eq!((grids[0].shape(), grids[1].shape()), (&[2, 1][..], &[1, 3][..]));
    }
}
