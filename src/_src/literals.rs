//! Source `jax._src.literals`: typed scalars that carry a JAX dtype.
//!
//! `TypedInt`/`TypedFloat`/`TypedComplex` are the source's `int`/`float`/
//! `complex` subclasses with an attached dtype and weak scalar aval. Only the
//! value/aval/repr surface is ported: `TypedNdArray` needs the host-array layer,
//! and the source's dtype-registration calls have no dynamic registry in this
//! port (weak scalars are recognized through `dtypes::DTypeInput`).

use std::any::{Any, TypeId};
use std::fmt;

use num_bigint::BigInt;

use super::core::{CoreIrValue, ShapedArray};
use super::dtypes::DType;
use super::ndarray_host::NdArrayValue;

/// Source `TypedInt`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct TypedInt {
    value: BigInt,
    dtype: DType,
}

impl TypedInt {
    pub fn new(value: BigInt, dtype: DType) -> Self {
        Self { value, dtype }
    }

    pub fn value(&self) -> &BigInt {
        &self.value
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Source `TypedInt.aval`: `ShapedArray((), dtype, weak_type=True)`.
    pub fn aval(&self) -> ShapedArray {
        ShapedArray::new(Vec::new(), self.dtype, true)
    }

    /// Source `__repr__`: `TypedInt({int}, dtype={dtype.name})`.
    pub fn repr(&self) -> String {
        format!("TypedInt({}, dtype={})", self.value, self.dtype)
    }
}

impl fmt::Display for TypedInt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.value)
    }
}

/// Source `TypedFloat`.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedFloat {
    value: f64,
    dtype: DType,
}

impl TypedFloat {
    pub fn new(value: f64, dtype: DType) -> Self {
        Self { value, dtype }
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn aval(&self) -> ShapedArray {
        ShapedArray::new(Vec::new(), self.dtype, true)
    }

    /// Source `__repr__`: `TypedFloat({float}, dtype={dtype.name})`.
    pub fn repr(&self) -> String {
        format!(
            "TypedFloat({}, dtype={})",
            python_float_repr(self.value),
            self.dtype
        )
    }
}

impl fmt::Display for TypedFloat {
    /// Source `__str__`: `str(float(self))`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&python_float_repr(self.value))
    }
}

/// Source `TypedComplex`.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedComplex {
    real: f64,
    imag: f64,
    dtype: DType,
}

/// Source `TypedNdArray`: a host array carrying an explicit JAX aval.
///
/// The backing value stays in the existing host-array substrate; this type
/// only preserves the tracing metadata that NumPy's ndarray subclass carries.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedNdArray {
    value: NdArrayValue,
    aval: Option<ShapedArray>,
}

impl TypedNdArray {
    pub fn new(value: NdArrayValue, aval: Option<ShapedArray>) -> Self {
        Self { value, aval }
    }

    pub fn aval(&self) -> ShapedArray {
        self.aval.clone().unwrap_or_else(|| {
            ShapedArray::new(
                self.value
                    .shape()
                    .iter()
                    .map(|&dimension| BigInt::from(dimension))
                    .collect(),
                self.value.dtype(),
                false,
            )
        })
    }

    pub fn weak_type(&self) -> bool {
        self.aval().weak_type()
    }

    pub fn val(&self) -> &NdArrayValue {
        &self.value
    }
}

impl TypedComplex {
    pub fn new(real: f64, imag: f64, dtype: DType) -> Self {
        Self { real, imag, dtype }
    }

    pub fn value(&self) -> (f64, f64) {
        (self.real, self.imag)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn aval(&self) -> ShapedArray {
        ShapedArray::new(Vec::new(), self.dtype, true)
    }

    /// Source `__repr__`: `TypedComplex({complex}, dtype={dtype.name})`.
    pub fn repr(&self) -> String {
        format!(
            "TypedComplex({}, dtype={})",
            python_complex_repr(self.real, self.imag),
            self.dtype
        )
    }
}

impl fmt::Display for TypedComplex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&python_complex_repr(self.real, self.imag))
    }
}

/// A typed scalar literal.
#[derive(Clone, Debug, PartialEq)]
pub enum TypedScalar {
    Int(TypedInt),
    Float(TypedFloat),
    Complex(TypedComplex),
}

impl TypedScalar {
    pub fn aval(&self) -> ShapedArray {
        match self {
            Self::Int(value) => value.aval(),
            Self::Float(value) => value.aval(),
            Self::Complex(value) => value.aval(),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::Int(value) => value.dtype(),
            Self::Float(value) => value.dtype(),
            Self::Complex(value) => value.dtype(),
        }
    }

    pub fn repr(&self) -> String {
        match self {
            Self::Int(value) => value.repr(),
            Self::Float(value) => value.repr(),
            Self::Complex(value) => value.repr(),
        }
    }
}

/// Source `typed_scalar_types`.
pub fn typed_scalar_types() -> [TypeId; 3] {
    [
        TypeId::of::<TypedInt>(),
        TypeId::of::<TypedFloat>(),
        TypeId::of::<TypedComplex>(),
    ]
}

/// Whether a value is one of the typed scalar literals.
pub fn is_typed_scalar(value: &CoreIrValue) -> bool {
    let any = &**value as &dyn Any;
    any.downcast_ref::<TypedInt>().is_some()
        || any.downcast_ref::<TypedFloat>().is_some()
        || any.downcast_ref::<TypedComplex>().is_some()
}

/// Python `repr(float)`: shortest round-trip text with Python's exponent form.
fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    // Rust's `Debug` already picks Python's fixed/exponent thresholds and the
    // shortest round-trip digits; only the exponent spelling differs.
    let text = format!("{value:?}");
    let Some((mantissa, exponent)) = text.split_once('e') else {
        return text;
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// Python complex component text: integral values omit the `.0` suffix.
fn complex_component(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 && value.abs() < 1e16 {
        return format!("{value:.0}");
    }
    python_float_repr(value)
}

/// Python `repr(complex(real, imag))`.
fn python_complex_repr(real: f64, imag: f64) -> String {
    if real == 0.0 && !real.is_sign_negative() {
        return format!("{}j", complex_component(imag));
    }
    let sign = if imag.is_sign_negative() { "-" } else { "+" };
    format!(
        "({}{sign}{}j)",
        complex_component(real),
        complex_component(imag.abs())
    )
}
