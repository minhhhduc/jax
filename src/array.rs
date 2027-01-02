//! Public array handle; PJRT device buffers and active JAX traces own execution.

use std::borrow::Borrow;
use std::fmt;
use std::ops::{Add, Deref, Div, Mul, Neg, Sub};
use std::sync::Arc;

use crate::_src::array::{Array as NativeArray, PjrtElement};
use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput, DTypeKind, WeakScalar};
use crate::_src::interpreters::{ad, batching, partial_eval::DynamicJaxprTracer};
use crate::_src::numpy::{lax_numpy, ufuncs};
use jaxlib::pjrt_buffer::PjrtBuffer;
use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use ndarray::{ArrayD, ArrayViewD, arr0};
use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

#[derive(Clone)]
enum Storage {
    Concrete(Arc<NativeArray>),
    Traced(CoreIrValue),
}

/// A cloneable JAX array backed by a shared PJRT device buffer or an active trace.
/// Cloning shares native ownership; owned arithmetic consumes its operands.
#[derive(Clone)]
pub struct Array {
    storage: Storage,
    shape: Vec<usize>,
    dtype: DType,
}

fn error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

pub(crate) fn or_panic<T>(result: Result<T, CoreIrError>) -> T {
    result.unwrap_or_else(|err| panic!("{err}"))
}

impl Array {
    pub fn from_host<T: PjrtElement>(host: ArrayViewD<'_, T>) -> Result<Self, CoreIrError> {
        NativeArray::from_host(host).map(Self::from_native)
    }

    pub fn from_buffer(buffer: PjrtBuffer) -> Result<Self, CoreIrError> {
        NativeArray::from_buffer(buffer).map(Self::from_native)
    }

    pub(crate) fn from_buffer_with_spec(
        buffer: PjrtBuffer,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Self {
        let native = NativeArray::from_buffer_with_spec(buffer, shape.clone(), dtype);
        Self {
            shape,
            dtype,
            storage: Storage::Concrete(Arc::new(native)),
        }
    }

    pub(crate) fn from_native(array: NativeArray) -> Self {
        Self {
            shape: array.shape().to_vec(),
            dtype: array.dtype(),
            storage: Storage::Concrete(Arc::new(array)),
        }
    }

    pub(crate) fn as_native(&self) -> Option<&NativeArray> {
        match &self.storage {
            Storage::Concrete(array) => Some(array),
            Storage::Traced(_) => None,
        }
    }

    pub fn from_core(value: CoreIrValue) -> Result<Self, CoreIrError> {
        if let Some(arr) = value.downcast_ref::<NativeArray>() {
            return Ok(Self::from_native(arr.clone()));
        }
        if let Some(arr) = value.downcast_ref::<Self>() {
            return Ok(arr.clone());
        }
        if lax_numpy::is_tracing()
            && (crate::_src::literals::is_typed_scalar(&value) || value.is::<bool>())
        {
            let dtype = lax_numpy::value_dtype(&value)?;
            return Ok(Self {
                storage: Storage::Traced(value),
                shape: Vec::new(),
                dtype,
            });
        }
        let aval = if let Some(tracer) = value.downcast_ref::<DynamicJaxprTracer>() {
            tracer.aval()
        } else if let Some(tracer) = value.downcast_ref::<ad::JVPTracer>() {
            tracer.aval().clone()
        } else if let Some(tracer) = value.downcast_ref::<ad::LinearizeTracer>() {
            tracer.aval().clone()
        } else if let Some(tracer) = value.downcast_ref::<batching::BatchTracer>() {
            tracer.aval().clone()
        } else {
            return Err(error(
                SourceErrorClass::TypeError,
                "expected a JAX Array or traced JAX value",
            ));
        };
        let comparison = aval.comparison().ok_or_else(|| {
            error(
                SourceErrorClass::TypeError,
                "expected a shaped abstract value",
            )
        })?;
        let shape = crate::_src::core::aval_shape(&aval)?;
        Ok(Self {
            storage: Storage::Traced(value),
            shape,
            dtype: comparison.dtype,
        })
    }

    pub(crate) fn to_core(&self) -> Result<CoreIrValue, CoreIrError> {
        match &self.storage {
            Storage::Traced(value) => Ok(value.clone()),
            Storage::Concrete(array) => Ok(Arc::new((**array).clone()) as CoreIrValue),
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn len(&self) -> Result<usize, CoreIrError> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| error(SourceErrorClass::TypeError, "len() of unsized object"))
    }
    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }
    pub fn is_on_device(&self) -> bool {
        self.as_native().is_some_and(NativeArray::is_on_device)
    }
    pub fn committed(&self) -> bool {
        self.as_native().is_some_and(NativeArray::committed)
    }
    pub fn is_fully_replicated(&self) -> bool {
        true
    }
    pub fn is_fully_addressable(&self) -> Result<bool, CoreIrError> {
        self.native()?.is_fully_addressable()
    }
    pub fn nbytes(&self) -> Result<usize, CoreIrError> {
        self.native()?.nbytes()
    }
    pub fn block_until_ready(&self) -> Result<(), CoreIrError> {
        self.native()?.block_until_ready()
    }
    pub fn to_host<T: PjrtElement>(&self) -> Result<ArrayD<T>, CoreIrError> {
        self.native()?.to_host::<T>()
    }
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, CoreIrError> {
        self.native()?.as_f32_vec()
    }
    pub fn as_f64_vec(&self) -> Result<Vec<f64>, CoreIrError> {
        let native = self.native()?;
        if native.dtype() != DType::Float64 {
            return Err(error(
                SourceErrorClass::ValueError,
                format!("as_f64_vec requires Float64 array, got {}", native.dtype()),
            ));
        }
        Ok(native.to_host::<f64>()?.iter().copied().collect())
    }
    pub fn as_i32_vec(&self) -> Result<Vec<i32>, CoreIrError> {
        let native = self.native()?;
        if native.dtype() != DType::Int32 {
            return Err(error(
                SourceErrorClass::ValueError,
                format!("as_i32_vec requires Int32 array, got {}", native.dtype()),
            ));
        }
        Ok(native.to_host::<i32>()?.iter().copied().collect())
    }
    pub fn as_i64_vec(&self) -> Result<Vec<i64>, CoreIrError> {
        let native = self.native()?;
        if native.dtype() != DType::Int64 {
            return Err(error(
                SourceErrorClass::ValueError,
                format!("as_i64_vec requires Int64 array, got {}", native.dtype()),
            ));
        }
        Ok(native.to_host::<i64>()?.iter().copied().collect())
    }
    pub fn as_bool_vec(&self) -> Result<Vec<bool>, CoreIrError> {
        let native = self.native()?;
        if native.dtype() != DType::Bool {
            return Err(error(
                SourceErrorClass::ValueError,
                format!("as_bool_vec requires Bool array, got {}", native.dtype()),
            ));
        }
        Ok(native.to_host::<bool>()?.iter().copied().collect())
    }
    pub fn as_buffer(&self) -> Option<&PjrtBuffer> {
        self.as_native().and_then(NativeArray::as_buffer)
    }
    pub fn device(&self) -> Result<Option<PjrtDevice>, CoreIrError> {
        self.native()?.device()
    }
    pub fn is_deleted(&self) -> Result<bool, CoreIrError> {
        self.native()?.is_deleted()
    }
    pub fn delete(&self) -> Result<(), CoreIrError> {
        self.native()?.delete()
    }
    pub fn shaped_array(&self) -> ShapedArray {
        ShapedArray::new(
            self.shape.iter().map(|&d| BigInt::from(d)).collect(),
            self.dtype,
            false,
        )
    }
    pub fn aval(&self) -> AbstractValueRef {
        AbstractValueRef::new(self.shaped_array())
    }

    pub(crate) fn native(&self) -> Result<&NativeArray, CoreIrError> {
        self.as_native().ok_or_else(|| {
            error(
                SourceErrorClass::ConcretizationTypeError,
                "Abstract tracer value encountered where concrete value is expected",
            )
        })
    }

    pub fn try_add(&self, other: impl Borrow<Self>) -> Result<Self, CoreIrError> {
        self.try_binary(other.borrow(), ufuncs::add)
    }
    pub fn try_sub(&self, other: impl Borrow<Self>) -> Result<Self, CoreIrError> {
        self.try_binary(other.borrow(), ufuncs::subtract)
    }
    pub fn try_mul(&self, other: impl Borrow<Self>) -> Result<Self, CoreIrError> {
        self.try_binary(other.borrow(), ufuncs::multiply)
    }
    pub fn try_div(&self, other: impl Borrow<Self>) -> Result<Self, CoreIrError> {
        let other = other.borrow();
        let dtype = self.binary_dtype(other)?;
        if matches!(
            dtype.kind(),
            DTypeKind::Bool | DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) {
            let dtype = dtypes::canonicalize_dtype(
                &crate::_src::abstract_arrays::dtype_config(),
                dtypes::to_inexact_dtype(dtype),
            );
            self.cast(dtype)?
                .try_binary(&other.cast(dtype)?, ufuncs::divide)
        } else {
            self.try_binary(other, ufuncs::divide)
        }
    }
    pub fn try_neg(&self) -> Result<Self, CoreIrError> {
        Self::from_core(ufuncs::negative(&self.to_core()?)?)
    }

    pub(crate) fn binary_dtype(&self, other: &Self) -> Result<DType, CoreIrError> {
        public_result_type(&[
            DTypeInput::Array(ArrayDType::strong(self.dtype)),
            DTypeInput::Array(ArrayDType::strong(other.dtype)),
        ])
    }

    pub(crate) fn cast(&self, dtype: DType) -> Result<Self, CoreIrError> {
        if dtype == self.dtype {
            Ok(self.clone())
        } else {
            Self::from_core(lax_numpy::astype(&self.to_core()?, dtype)?)
        }
    }

    pub(crate) fn try_binary(
        &self,
        other: &Self,
        op: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
    ) -> Result<Self, CoreIrError> {
        let dtype = self.binary_dtype(other)?;
        Self::from_core(op(
            &self.cast(dtype)?.to_core()?,
            &other.cast(dtype)?.to_core()?,
        )?)
    }

    fn place_scalar<T: PjrtElement>(&self, value: T) -> Result<Self, CoreIrError> {
        let view = arr0(value).into_dyn();
        if let Some(native) = self.as_native() {
            let device = native.buffer().device().map_err(|err| {
                error(
                    SourceErrorClass::RuntimeError,
                    format!("PJRT buffer error: {err}"),
                )
            })?;
            let client = device.client();
            return crate::_src::dispatch::host_to_device(&client, &device, view.view())
                .map(Self::from_native);
        }
        Self::from_host(view.view())
    }

    fn scalar_float_operand(&self, value: f64) -> Self {
        let dtype = or_panic(public_result_type(&[
            DTypeInput::Array(ArrayDType::strong(self.dtype)),
            DTypeInput::Weak(WeakScalar::Float),
        ]));
        let placed = match dtype {
            DType::Float32 => self.place_scalar(value as f32),
            DType::Float64 => self.place_scalar(value),
            DType::Complex64 => self.place_scalar(Complex32::new(value as f32, 0.0)),
            DType::Complex128 => self.place_scalar(Complex64::new(value, 0.0)),
            other => Err(error(
                SourceErrorClass::TypeError,
                format!("unsupported promoted float scalar dtype {other}"),
            )),
        };
        or_panic(placed)
    }

    fn scalar_int_operand(&self, value: i64) -> Self {
        let dtype = or_panic(public_result_type(&[
            DTypeInput::Array(ArrayDType::strong(self.dtype)),
            DTypeInput::Weak(WeakScalar::Int),
        ]));
        let signed = dtype.kind() == DTypeKind::SignedInteger;
        if signed || dtype.kind() == DTypeKind::UnsignedInteger {
            let bits = dtype.bits().expect("integer dtype has a bit width");
            let big = BigInt::from(value);
            let min = if signed {
                -(BigInt::from(1) << (bits - 1))
            } else {
                BigInt::from(0)
            };
            let max = (BigInt::from(1) << (bits - u16::from(signed))) - 1;
            if big < min || big > max {
                panic!(
                    "{}",
                    error(
                        SourceErrorClass::OverflowError,
                        crate::_src::dtypes::DtypeError::IntegerOverflow { value: big, dtype }
                            .to_string()
                    )
                );
            }
        }
        let placed = match dtype {
            DType::Bool => self.place_scalar(value != 0),
            DType::Int8 => self.place_scalar(value as i8),
            DType::Int16 => self.place_scalar(value as i16),
            DType::Int32 => self.place_scalar(value as i32),
            DType::Int64 => self.place_scalar(value),
            DType::Uint8 => self.place_scalar(value as u8),
            DType::Uint16 => self.place_scalar(value as u16),
            DType::Uint32 => self.place_scalar(value as u32),
            DType::Uint64 => self.place_scalar(value as u64),
            DType::Float32 => self.place_scalar(value as f32),
            DType::Float64 => self.place_scalar(value as f64),
            DType::Complex64 => self.place_scalar(Complex32::new(value as f32, 0.0)),
            DType::Complex128 => self.place_scalar(Complex64::new(value as f64, 0.0)),
            other => Err(error(
                SourceErrorClass::TypeError,
                format!("unsupported promoted integer scalar dtype {other}"),
            )),
        };
        or_panic(placed)
    }
}

impl crate::_src::api::device_put_sealed::Sealed for &Array {}
impl crate::_src::api::DevicePutInput for &Array {
    fn put_on_device(
        self,
        client: &PjrtClient,
        device: &PjrtDevice,
    ) -> Result<NativeArray, CoreIrError> {
        crate::_src::dispatch::device_to_device(client, device, self.native()?)
    }
}

fn public_result_type(inputs: &[DTypeInput]) -> Result<DType, CoreIrError> {
    dtypes::result_type(&crate::_src::abstract_arrays::dtype_config(), inputs)
        .map_err(|e| error(SourceErrorClass::TypeError, e.to_string()))?
        .builtin()
        .ok_or_else(|| {
            error(
                SourceErrorClass::TypeError,
                "expected a built-in array dtype",
            )
        })
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Array");
        debug
            .field("shape", &self.shape)
            .field("dtype", &self.dtype);
        match &self.storage {
            Storage::Concrete(_) => {
                debug.field("on_device", &true);
            }
            Storage::Traced(_) => {
                debug.field("traced", &true);
            }
        }
        debug.finish()
    }
}

impl fmt::Display for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl Deref for Array {
    type Target = NativeArray;

    fn deref(&self) -> &Self::Target {
        or_panic(self.native())
    }
}

impl crate::_src::numpy::lax_numpy::IntoArray for Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_core()
    }
}

impl crate::_src::numpy::lax_numpy::IntoArray for &Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_core()
    }
}

macro_rules! array_operator {
    ($trait:ident, $op:ident, $try_op:ident) => {
        impl $trait<&Array> for &Array {
            type Output = Array;
            fn $op(self, rhs: &Array) -> Array {
                or_panic(self.$try_op(rhs))
            }
        }
        impl $trait<Array> for &Array {
            type Output = Array;
            fn $op(self, rhs: Array) -> Array {
                self.$op(&rhs)
            }
        }
        impl $trait<&Array> for Array {
            type Output = Array;
            fn $op(self, rhs: &Array) -> Array {
                (&self).$op(rhs)
            }
        }
        impl $trait<Array> for Array {
            type Output = Array;
            fn $op(self, rhs: Array) -> Array {
                (&self).$op(&rhs)
            }
        }
    };
}
array_operator!(Add, add, try_add);
array_operator!(Sub, sub, try_sub);
array_operator!(Mul, mul, try_mul);
array_operator!(Div, div, try_div);

impl Neg for &Array {
    type Output = Array;
    fn neg(self) -> Array {
        or_panic(self.try_neg())
    }
}
impl Neg for Array {
    type Output = Array;
    fn neg(self) -> Array {
        -&self
    }
}

macro_rules! scalar_operator {
    ($scalar:ty, $helper:ident, $trait:ident, $op:ident) => {
        impl $trait<$scalar> for &Array {
            type Output = Array;
            fn $op(self, rhs: $scalar) -> Array {
                self.$op(self.$helper(rhs.into()))
            }
        }
        impl $trait<$scalar> for Array {
            type Output = Array;
            fn $op(self, rhs: $scalar) -> Array {
                (&self).$op(rhs)
            }
        }
        impl $trait<&Array> for $scalar {
            type Output = Array;
            fn $op(self, rhs: &Array) -> Array {
                rhs.$helper(self.into()).$op(rhs)
            }
        }
        impl $trait<Array> for $scalar {
            type Output = Array;
            fn $op(self, rhs: Array) -> Array {
                self.$op(&rhs)
            }
        }
    };
}
macro_rules! scalar_operators {
    ($scalar:ty, $helper:ident) => {
        scalar_operator!($scalar, $helper, Add, add);
        scalar_operator!($scalar, $helper, Sub, sub);
        scalar_operator!($scalar, $helper, Mul, mul);
        scalar_operator!($scalar, $helper, Div, div);
    };
}
scalar_operators!(f32, scalar_float_operand);
scalar_operators!(f64, scalar_float_operand);
scalar_operators!(i32, scalar_int_operand);
scalar_operators!(i64, scalar_int_operand);

#[cfg(test)]
mod tests {
    use super::*;

    fn array(values: &[f32]) -> Array {
        Array::from_host(ndarray::ArrayView1::from(values).into_dyn()).unwrap()
    }

    #[test]
    fn borrowed_owned_and_scalar_arithmetic() {
        let a = array(&[2., 4.]);
        let b = array(&[1., 2.]);
        for output in [
            &a + &b,
            a.clone() + &b,
            &a + b.clone(),
            a.clone() + b.clone(),
        ] {
            assert_eq!(output.as_f32_vec().unwrap(), [3., 6.]);
        }
        assert_eq!((&a - &b).as_f32_vec().unwrap(), [1., 2.]);
        assert_eq!((&a * &b).as_f32_vec().unwrap(), [2., 8.]);
        assert_eq!((&a / &b).as_f32_vec().unwrap(), [2., 2.]);
        assert_eq!((-&a).as_f32_vec().unwrap(), [-2., -4.]);
        assert_eq!((-a.clone()).as_f32_vec().unwrap(), [-2., -4.]);
        assert_eq!((&a + 2.0_f64).as_f32_vec().unwrap(), [4., 6.]);
        assert_eq!((2.0_f32 - &a).as_f32_vec().unwrap(), [0., -2.]);
        assert_eq!((a.clone() * 2_i32).as_f32_vec().unwrap(), [4., 8.]);
        assert_eq!((8_i64 / a.clone()).as_f32_vec().unwrap(), [4., 2.]);
        assert_eq!(a.shape(), [2]);
        assert_eq!(a.dtype(), DType::Float32);
        assert!(std::ptr::eq(
            a.as_native().unwrap(),
            a.clone().as_native().unwrap()
        ));
        let native: &NativeArray = &a;
        assert_eq!(native.shape(), a.shape());
    }

    #[test]
    fn fallible_arithmetic_and_panic_preserve_same_error() {
        let a = array(&[1., 2.]);
        let b = array(&[1., 2., 3.]);
        let expected = a.try_add(&b).unwrap_err().to_string();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| &a + &b)).unwrap_err();
        assert_eq!(panic.downcast_ref::<String>(), Some(&expected));
        assert!(a.try_sub(&b).is_err());
        assert!(a.try_mul(&b).is_err());
        assert!(a.try_div(&b).is_err());
        assert_eq!(a.try_neg().unwrap().as_f32_vec().unwrap(), [-1., -2.]);
    }

    #[test]
    fn traced_bridge_preserves_metadata_and_records_operations() {
        let inputs = [array(&[1., 2.]).shaped_array()];
        let (jaxpr, _) = crate::_src::api::trace_to_jaxpr(
            |values: &[CoreIrValue]| {
                let x = Array::from_core(values[0].clone())?;
                assert_eq!(x.shape(), [2]);
                assert_eq!(x.dtype(), DType::Float32);
                assert!(x.as_native().is_none());
                assert!(x.to_host::<f32>().is_err());
                Ok(vec![(&x * &x + 2.0_f64).to_core()?])
            },
            &inputs,
        )
        .unwrap();
        assert!(!jaxpr.eqns().read().unwrap().is_empty());
    }

    #[test]
    fn weak_integer_scalar_does_not_wrap_on_narrowing() {
        let values = Array::from_host(ndarray::arr1(&[1_i32]).into_dyn().view()).unwrap();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| &values + i64::MAX))
            .unwrap_err();
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(message.contains("too large to convert to int32"));
        assert_eq!(
            (values + 2_i64).to_host::<i32>().unwrap(),
            ndarray::arr1(&[3_i32]).into_dyn()
        );
    }

    #[test]
    fn mixed_dtypes_and_integer_division_match_when_traced() {
        let floats = array(&[1.5, 2.5]);
        let ints = Array::from_host(ndarray::arr1(&[1_i32, 2]).into_dyn().view()).unwrap();
        assert_eq!((&floats + &ints).as_f32_vec().unwrap(), [2.5, 4.5]);
        assert_eq!((&ints / 2_i32).as_f32_vec().unwrap(), [0.5, 1.]);
        let weak_float = &ints + 0.5_f64;
        assert_eq!(
            weak_float.dtype(),
            dtypes::default_float_dtype(&crate::_src::abstract_arrays::dtype_config())
        );
        let inputs = [floats.shaped_array(), ints.shaped_array()];
        let (_, _) = crate::_src::api::trace_to_jaxpr(
            |values: &[CoreIrValue]| {
                let float = Array::from_core(values[0].clone())?;
                let int = Array::from_core(values[1].clone())?;
                let result = float.try_add(&int)?;
                assert_eq!(result.dtype(), DType::Float32);
                let quotient = &int / 2_i32;
                assert_eq!(quotient.dtype(), DType::Float32);
                let weak_float = &int + 0.5_f64;
                assert_eq!(
                    weak_float.dtype(),
                    dtypes::default_float_dtype(&crate::_src::abstract_arrays::dtype_config())
                );
                Ok(vec![
                    result.to_core()?,
                    quotient.to_core()?,
                    weak_float.to_core()?,
                ])
            },
            &inputs,
        )
        .unwrap();
    }
}
