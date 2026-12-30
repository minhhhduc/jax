use num_complex::{Complex32, Complex64};

use crate::_src::array::PjrtElement;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::numpy::lax_numpy as core;
use crate::Array;
use crate::array::or_panic;

use super::aliases::cores_to_arrays;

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
                let host = ndarray::ArrayD::from_shape_vec(
                    ndarray::IxDyn(&[self.len(), N]),
                    flat,
                )
                .map_err(|e| core::shape_error(e.to_string()))?;
                core::asarray(host)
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
                let host = ndarray::ArrayD::from_shape_vec(
                    ndarray::IxDyn(&[self.len(), columns]),
                    flat,
                )
                .map_err(|e| core::shape_error(e.to_string()))?;
                core::asarray(host)
            }
        }
    )*};
}
matrices!(f32, f64, i32, i64, bool);

// Dynamic `ndarray::ArrayD<T>`, `&ArrayD<T>`, and `ArrayViewD<'_, T>` are
// already covered by `impl<T: core::IntoArray> IntoPublicArray for T`.
// Implement fixed-rank `ndarray` arrays/views and `&ArrayViewD` directly so
// there is no E0119 overlap with the `core::IntoArray` blanket.
macro_rules! impl_ndarray_fixed_dims {
    ($($dim:ty),+ $(,)?) => {
        $(
            impl<S, T> IntoPublicArray for &ndarray::ArrayBase<S, $dim>
            where
                S: ndarray::Data<Elem = T>,
                T: PjrtElement,
            {
                fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                    core::asarray(self.view().into_dyn())
                }
            }
            impl<S, T> IntoPublicArray for ndarray::ArrayBase<S, $dim>
            where
                S: ndarray::Data<Elem = T>,
                T: PjrtElement,
            {
                fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
                    core::asarray(self.view().into_dyn())
                }
            }
        )+
    };
}
impl_ndarray_fixed_dims!(
    ndarray::Ix0,
    ndarray::Ix1,
    ndarray::Ix2,
    ndarray::Ix3,
    ndarray::Ix4,
    ndarray::Ix5,
    ndarray::Ix6,
);

impl<T: PjrtElement> IntoPublicArray for &ndarray::ArrayViewD<'_, T> {
    fn into_public_array(self) -> Result<CoreIrValue, CoreIrError> {
        core::asarray(self.view())
    }
}

pub fn try_array(value: impl IntoPublicArray) -> Result<Array, CoreIrError> {
    let value = value.into_public_array()?;
    let array = Array::from_core(value.clone())?;
    let canonical = crate::_src::dtypes::canonicalize_dtype(
        &crate::_src::abstract_arrays::dtype_config(),
        array.dtype(),
    );
    if canonical != array.dtype() {
        return Array::from_core(core::astype(&value, canonical)?);
    }
    Ok(array)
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
    crate::_src::array::Array,
    &crate::_src::array::Array,
    i8,
    i16,
    u8,
    u16,
    u32,
    u64,
    Complex32,
    Complex64,
);
impl<T: PjrtElement> AsArrayInput for ndarray::ArrayViewD<'_, T> {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn into_asarray(self) -> Self::Output {
        core::asarray(self)
    }
}
impl<T: PjrtElement> AsArrayInput for ndarray::ArrayD<T> {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn into_asarray(self) -> Self::Output {
        core::asarray(self)
    }
}
impl<T: PjrtElement> AsArrayInput for &ndarray::ArrayD<T> {
    type Output = Result<CoreIrValue, CoreIrError>;
    fn into_asarray(self) -> Self::Output {
        core::asarray(self)
    }
}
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
pub(super) fn binary_result<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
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

