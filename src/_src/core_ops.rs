//! Python-close arithmetic operator overloading (`+`, `-`, `*`, `/`, unary `-`)
//! for JAX values (R-08).
//!
//! [`CoreIrValue`] is a type alias for `Arc<dyn Any + Send + Sync>`, so Rust's
//! orphan rule prevents implementing `std::ops::*` directly on `CoreIrValue`.
//! This module provides:
//!
//! - [`JaxValue`]: a zero-cost newtype wrapper around [`CoreIrValue`] with
//!   `Deref<Target = CoreIrValue>`, `From`/`Into` conversions, and full
//!   fallible operator overloading.
//! - [`JaxExpr`]: a local fallible expression result (`Result<T, CoreIrError>`)
//!   returned by every operator so arbitrary nested expressions such as
//!   `((&a + &b) * &a).into_core()?`, `(2.0_f32 * (&a + 1.0_f32)).into_core()?`,
//!   `((&a + &b) * (&a - &b)).into_core()?`, and `(-(a + b)).into_core()?`
//!   chain with zero panics and zero orphan-rule restrictions.
//! - Direct `std::ops::{Add, Sub, Mul, Div, Neg}` implementations on the local
//!   types [`NdArrayValue`] and [`DynamicJaxprTracer`].
//!
//! Every operator delegates strictly to `crate::numpy::{add, subtract,
//! multiply, divide, negative}` with zero duplicated numerical or tracing
//! logic.

use std::fmt;
use std::ops::{Add, Deref, Div, Mul, Neg, Sub};
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::interpreters::partial_eval::DynamicJaxprTracer;
use crate::numpy::{add, divide, multiply, negative, subtract};

/// Zero-cost newtype wrapper around [`CoreIrValue`] enabling Python-close
/// arithmetic operators (`+`, `-`, `*`, `/`, unary `-`) for both traced
/// [`DynamicJaxprTracer`] values and eager [`NdArrayValue`] values.
#[derive(Clone)]
pub struct JaxValue(pub CoreIrValue);

/// Fallible result wrapper returned by arithmetic operators on [`JaxValue`],
/// [`NdArrayValue`], and [`DynamicJaxprTracer`].
///
/// Being a local type allows arbitrary operator chaining across subexpressions,
/// scalars, and unary negation (`((&a + &b) * (&a - &b))`, `2.0_f32 * (&a + 1.0_f32)`,
/// `-(a + b)`), propagating the first [`CoreIrError`] cleanly without panicking.
/// Finish a chain with `.into_result()?` (or `.into_core()?` for [`JaxValue`]).
#[derive(Debug)]
pub struct JaxExpr<T = JaxValue>(pub Result<T, CoreIrError>);

impl<T> JaxExpr<T> {
    /// Unwrap into the underlying `Result<T, CoreIrError>`.
    pub fn into_result(self) -> Result<T, CoreIrError> {
        self.0
    }

    /// Return `true` if the expression succeeded.
    pub fn is_ok(&self) -> bool {
        self.0.is_ok()
    }

    /// Return `true` if the expression failed with a [`CoreIrError`].
    pub fn is_err(&self) -> bool {
        self.0.is_err()
    }

    /// Extract the value or panic with the [`CoreIrError`].
    pub fn unwrap(self) -> T {
        self.0.unwrap()
    }
}

impl JaxExpr<JaxValue> {
    /// Unwrap directly into `Result<CoreIrValue, CoreIrError>` for returning
    /// from `make_jaxpr` / `jit` / `grad` / `vmap` closures.
    pub fn into_core(self) -> Result<CoreIrValue, CoreIrError> {
        self.0.map(JaxValue::into_inner)
    }
}

impl<T> From<Result<T, CoreIrError>> for JaxExpr<T> {
    fn from(result: Result<T, CoreIrError>) -> Self {
        Self(result)
    }
}

impl<T> From<JaxExpr<T>> for Result<T, CoreIrError> {
    fn from(expr: JaxExpr<T>) -> Self {
        expr.0
    }
}

/// Convenience constructor wrapping a `&CoreIrValue` into a [`JaxValue`].
pub fn jax_val(value: &CoreIrValue) -> JaxValue {
    JaxValue(Arc::clone(value))
}

impl JaxValue {
    /// Wrap an owned [`CoreIrValue`].
    pub fn new(value: CoreIrValue) -> Self {
        Self(value)
    }

    /// Wrap a borrowed [`CoreIrValue`] by cloning its `Arc` handle.
    pub fn from_ref(value: &CoreIrValue) -> Self {
        Self(Arc::clone(value))
    }

    /// Wrap every element of a `&[CoreIrValue]` argument slice (e.g. inside
    /// `make_jaxpr` / `jit` / `grad` / `vmap` closures).
    pub fn from_slice(values: &[CoreIrValue]) -> Vec<Self> {
        values.iter().map(Self::from_ref).collect()
    }

    /// Borrow the underlying [`CoreIrValue`].
    pub fn as_core(&self) -> &CoreIrValue {
        &self.0
    }

    /// Unwrap into the underlying [`CoreIrValue`].
    pub fn into_inner(self) -> CoreIrValue {
        self.0
    }

    /// Construct a 0-d `Float32` scalar [`JaxValue`].
    pub fn scalar_f32(value: f32) -> Result<Self, CoreIrError> {
        scalar_core_value(NdArrayScalar::F32(value)).map(Self)
    }

    /// Construct a 0-d `Float64` scalar [`JaxValue`].
    pub fn scalar_f64(value: f64) -> Result<Self, CoreIrError> {
        scalar_core_value(NdArrayScalar::F64(value)).map(Self)
    }

    /// Construct a 0-d `Int64` scalar [`JaxValue`].
    pub fn scalar_i64(value: i64) -> Result<Self, CoreIrError> {
        scalar_core_value(NdArrayScalar::I64(value)).map(Self)
    }
}

impl Deref for JaxValue {
    type Target = CoreIrValue;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<CoreIrValue> for JaxValue {
    fn as_ref(&self) -> &CoreIrValue {
        &self.0
    }
}

impl From<CoreIrValue> for JaxValue {
    fn from(value: CoreIrValue) -> Self {
        Self(value)
    }
}

impl From<&CoreIrValue> for JaxValue {
    fn from(value: &CoreIrValue) -> Self {
        Self(Arc::clone(value))
    }
}

impl From<JaxValue> for CoreIrValue {
    fn from(value: JaxValue) -> Self {
        value.0
    }
}

impl From<&JaxValue> for CoreIrValue {
    fn from(value: &JaxValue) -> Self {
        Arc::clone(&value.0)
    }
}

impl From<NdArrayValue> for JaxValue {
    fn from(array: NdArrayValue) -> Self {
        Self(Arc::new(array) as CoreIrValue)
    }
}

impl From<DynamicJaxprTracer> for JaxValue {
    fn from(tracer: DynamicJaxprTracer) -> Self {
        Self(Arc::new(tracer) as CoreIrValue)
    }
}

impl fmt::Debug for JaxValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(array) = self.0.downcast_ref::<NdArrayValue>() {
            f.debug_tuple("JaxValue::NdArrayValue").field(array).finish()
        } else if let Some(tracer) = self.0.downcast_ref::<DynamicJaxprTracer>() {
            let repr = tracer
                .short_repr()
                .unwrap_or_else(|_| "DynamicJaxprTracer".to_owned());
            f.debug_tuple("JaxValue::Tracer").field(&repr).finish()
        } else {
            f.write_str("JaxValue(<CoreIrValue>)")
        }
    }
}

fn scalar_core_value(scalar: NdArrayScalar) -> Result<CoreIrValue, CoreIrError> {
    let array = NdArrayValue::scalar(scalar).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            error.to_string(),
        ))
    })?;
    Ok(Arc::new(array) as CoreIrValue)
}

fn type_error(message: &'static str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn extract_ndarray_host(value: CoreIrValue) -> Result<NdArrayValue, CoreIrError> {
    value
        .downcast::<NdArrayValue>()
        .map(Arc::unwrap_or_clone)
        .map_err(|_| type_error("expected NdArrayValue result from numpy operator"))
}

fn extract_tracer(value: CoreIrValue) -> Result<DynamicJaxprTracer, CoreIrError> {
    value
        .downcast::<DynamicJaxprTracer>()
        .map(Arc::unwrap_or_clone)
        .map_err(|_| type_error("expected DynamicJaxprTracer result from numpy operator"))
}

/// Internal adapter tying a local value type to `crate::numpy::*` without
/// duplicating any arithmetic or tracing logic.
trait CoreOpsTarget: Sized {
    fn to_core(&self) -> CoreIrValue;
    fn from_core(value: CoreIrValue) -> Result<Self, CoreIrError>;
}

impl CoreOpsTarget for JaxValue {
    fn to_core(&self) -> CoreIrValue {
        Arc::clone(&self.0)
    }

    fn from_core(value: CoreIrValue) -> Result<Self, CoreIrError> {
        Ok(Self(value))
    }
}

impl CoreOpsTarget for NdArrayValue {
    fn to_core(&self) -> CoreIrValue {
        Arc::new(self.clone()) as CoreIrValue
    }

    fn from_core(value: CoreIrValue) -> Result<Self, CoreIrError> {
        extract_ndarray_host(value)
    }
}

impl CoreOpsTarget for DynamicJaxprTracer {
    fn to_core(&self) -> CoreIrValue {
        Arc::new(self.clone()) as CoreIrValue
    }

    fn from_core(value: CoreIrValue) -> Result<Self, CoreIrError> {
        extract_tracer(value)
    }
}

fn apply_binary<T: CoreOpsTarget>(
    op: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
) -> JaxExpr<T> {
    JaxExpr(op(lhs, rhs).and_then(T::from_core))
}

fn apply_unary<T: CoreOpsTarget>(
    op: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError>,
    operand: &CoreIrValue,
) -> JaxExpr<T> {
    JaxExpr(op(operand).and_then(T::from_core))
}

macro_rules! impl_binary_op_for_target {
    ($ty:ty, $trait:ident, $method:ident, $func:path) => {
        impl $trait<$ty> for $ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $ty) -> Self::Output {
                apply_binary($func, &self.to_core(), &rhs.to_core())
            }
        }

        impl $trait<&$ty> for $ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: &$ty) -> Self::Output {
                apply_binary($func, &self.to_core(), &rhs.to_core())
            }
        }

        impl $trait<$ty> for &$ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $ty) -> Self::Output {
                apply_binary($func, &self.to_core(), &rhs.to_core())
            }
        }

        impl $trait<&$ty> for &$ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: &$ty) -> Self::Output {
                apply_binary($func, &self.to_core(), &rhs.to_core())
            }
        }

        impl $trait<$ty> for JaxExpr<$ty> {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $ty) -> Self::Output {
                JaxExpr(self.0.and_then(|lhs| apply_binary($func, &lhs.to_core(), &rhs.to_core()).0))
            }
        }

        impl $trait<&$ty> for JaxExpr<$ty> {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: &$ty) -> Self::Output {
                JaxExpr(self.0.and_then(|lhs| apply_binary($func, &lhs.to_core(), &rhs.to_core()).0))
            }
        }

        impl $trait<JaxExpr<$ty>> for $ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: JaxExpr<$ty>) -> Self::Output {
                JaxExpr(rhs.0.and_then(|rhs| apply_binary($func, &self.to_core(), &rhs.to_core()).0))
            }
        }

        impl $trait<JaxExpr<$ty>> for &$ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: JaxExpr<$ty>) -> Self::Output {
                JaxExpr(rhs.0.and_then(|rhs| apply_binary($func, &self.to_core(), &rhs.to_core()).0))
            }
        }

        impl $trait<JaxExpr<$ty>> for JaxExpr<$ty> {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: JaxExpr<$ty>) -> Self::Output {
                JaxExpr(self.0.and_then(|lhs| {
                    rhs.0
                        .and_then(|rhs| apply_binary($func, &lhs.to_core(), &rhs.to_core()).0)
                }))
            }
        }
    };
}

macro_rules! impl_scalar_op_for_target {
    ($ty:ty, $scalar:ty, $variant:path, $trait:ident, $method:ident, $func:path) => {
        impl $trait<$scalar> for $ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $scalar) -> Self::Output {
                JaxExpr(scalar_core_value($variant(rhs)).and_then(|rhs| {
                    apply_binary($func, &self.to_core(), &rhs).0
                }))
            }
        }

        impl $trait<$scalar> for &$ty {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $scalar) -> Self::Output {
                JaxExpr(scalar_core_value($variant(rhs)).and_then(|rhs| {
                    apply_binary($func, &self.to_core(), &rhs).0
                }))
            }
        }

        impl $trait<$scalar> for JaxExpr<$ty> {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $scalar) -> Self::Output {
                JaxExpr(self.0.and_then(|lhs| {
                    scalar_core_value($variant(rhs))
                        .and_then(|rhs| apply_binary($func, &lhs.to_core(), &rhs).0)
                }))
            }
        }

        impl $trait<$ty> for $scalar {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: $ty) -> Self::Output {
                JaxExpr(scalar_core_value($variant(self)).and_then(|lhs| {
                    apply_binary($func, &lhs, &rhs.to_core()).0
                }))
            }
        }

        impl $trait<&$ty> for $scalar {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: &$ty) -> Self::Output {
                JaxExpr(scalar_core_value($variant(self)).and_then(|lhs| {
                    apply_binary($func, &lhs, &rhs.to_core()).0
                }))
            }
        }

        impl $trait<JaxExpr<$ty>> for $scalar {
            type Output = JaxExpr<$ty>;

            fn $method(self, rhs: JaxExpr<$ty>) -> Self::Output {
                JaxExpr(rhs.0.and_then(|rhs| {
                    scalar_core_value($variant(self))
                        .and_then(|lhs| apply_binary($func, &lhs, &rhs.to_core()).0)
                }))
            }
        }
    };
}

macro_rules! impl_neg_for_target {
    ($ty:ty) => {
        impl Neg for $ty {
            type Output = JaxExpr<$ty>;

            fn neg(self) -> Self::Output {
                apply_unary(negative, &self.to_core())
            }
        }

        impl Neg for &$ty {
            type Output = JaxExpr<$ty>;

            fn neg(self) -> Self::Output {
                apply_unary(negative, &self.to_core())
            }
        }

        impl Neg for JaxExpr<$ty> {
            type Output = JaxExpr<$ty>;

            fn neg(self) -> Self::Output {
                JaxExpr(self.0.and_then(|val| apply_unary(negative, &val.to_core()).0))
            }
        }
    };
}

macro_rules! impl_all_arith_ops {
    ($ty:ty) => {
        impl_binary_op_for_target!($ty, Add, add, add);
        impl_binary_op_for_target!($ty, Sub, sub, subtract);
        impl_binary_op_for_target!($ty, Mul, mul, multiply);
        impl_binary_op_for_target!($ty, Div, div, divide);
        impl_neg_for_target!($ty);

        impl_scalar_op_for_target!($ty, f32, NdArrayScalar::F32, Add, add, add);
        impl_scalar_op_for_target!($ty, f32, NdArrayScalar::F32, Sub, sub, subtract);
        impl_scalar_op_for_target!($ty, f32, NdArrayScalar::F32, Mul, mul, multiply);
        impl_scalar_op_for_target!($ty, f32, NdArrayScalar::F32, Div, div, divide);

        impl_scalar_op_for_target!($ty, f64, NdArrayScalar::F64, Add, add, add);
        impl_scalar_op_for_target!($ty, f64, NdArrayScalar::F64, Sub, sub, subtract);
        impl_scalar_op_for_target!($ty, f64, NdArrayScalar::F64, Mul, mul, multiply);
        impl_scalar_op_for_target!($ty, f64, NdArrayScalar::F64, Div, div, divide);

        impl_scalar_op_for_target!($ty, i64, NdArrayScalar::I64, Add, add, add);
        impl_scalar_op_for_target!($ty, i64, NdArrayScalar::I64, Sub, sub, subtract);
        impl_scalar_op_for_target!($ty, i64, NdArrayScalar::I64, Mul, mul, multiply);
        impl_scalar_op_for_target!($ty, i64, NdArrayScalar::I64, Div, div, divide);
    };
}

macro_rules! impl_core_ir_value_interop {
    ($trait:ident, $method:ident, $func:path) => {
        impl $trait<CoreIrValue> for JaxValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: CoreIrValue) -> Self::Output {
                apply_binary($func, &self.0, &rhs)
            }
        }

        impl $trait<&CoreIrValue> for JaxValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: &CoreIrValue) -> Self::Output {
                apply_binary($func, &self.0, rhs)
            }
        }

        impl $trait<CoreIrValue> for &JaxValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: CoreIrValue) -> Self::Output {
                apply_binary($func, &self.0, &rhs)
            }
        }

        impl $trait<&CoreIrValue> for &JaxValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: &CoreIrValue) -> Self::Output {
                apply_binary($func, &self.0, rhs)
            }
        }

        impl $trait<JaxValue> for CoreIrValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: JaxValue) -> Self::Output {
                apply_binary($func, &self, &rhs.0)
            }
        }

        impl $trait<&JaxValue> for CoreIrValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: &JaxValue) -> Self::Output {
                apply_binary($func, &self, &rhs.0)
            }
        }

        impl $trait<JaxValue> for &CoreIrValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: JaxValue) -> Self::Output {
                apply_binary($func, self, &rhs.0)
            }
        }

        impl $trait<&JaxValue> for &CoreIrValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: &JaxValue) -> Self::Output {
                apply_binary($func, self, &rhs.0)
            }
        }

        impl $trait<CoreIrValue> for JaxExpr<JaxValue> {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: CoreIrValue) -> Self::Output {
                JaxExpr(self.0.and_then(|lhs| apply_binary($func, &lhs.0, &rhs).0))
            }
        }

        impl $trait<&CoreIrValue> for JaxExpr<JaxValue> {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: &CoreIrValue) -> Self::Output {
                JaxExpr(self.0.and_then(|lhs| apply_binary($func, &lhs.0, rhs).0))
            }
        }

        impl $trait<JaxExpr<JaxValue>> for CoreIrValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: JaxExpr<JaxValue>) -> Self::Output {
                JaxExpr(rhs.0.and_then(|rhs| apply_binary($func, &self, &rhs.0).0))
            }
        }

        impl $trait<JaxExpr<JaxValue>> for &CoreIrValue {
            type Output = JaxExpr<JaxValue>;

            fn $method(self, rhs: JaxExpr<JaxValue>) -> Self::Output {
                JaxExpr(rhs.0.and_then(|rhs| apply_binary($func, self, &rhs.0).0))
            }
        }
    };
}

impl_all_arith_ops!(JaxValue);
impl_all_arith_ops!(NdArrayValue);
impl_all_arith_ops!(DynamicJaxprTracer);

impl_core_ir_value_interop!(Add, add, add);
impl_core_ir_value_interop!(Sub, sub, subtract);
impl_core_ir_value_interop!(Mul, mul, multiply);
impl_core_ir_value_interop!(Div, div, divide);
