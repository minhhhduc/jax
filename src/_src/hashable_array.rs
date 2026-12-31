//! Port of `jax/_src/hashable_array.py`.
//!
//! The source wraps a copied, read-only external NumPy array. The port copies
//! the borrowed [`ArrayViewD`] into private C-order [`ArrayD`] storage so the
//! wrapped values cannot be mutated through the wrapper (structural counterpart
//! of `setflags(write=False)`), and preserves the `(shape, dtype, tobytes())`
//! hash and cross-dtype `np.array_equal` contract.
//!
//! Narrowing: NumPy's `repr`/`str` summarize very large arrays; the port always
//! renders the full element list, and the dtype suffix follows NumPy's default
//! dtype rules for the supported dtype set.

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem::size_of;

use ndarray::{ArrayD, ArrayViewD};
use num_complex::{Complex32, Complex64};

use super::dtypes::DType;

/// Element type a [`HashableArray`] can wrap.
pub trait Element: Copy + PartialEq + fmt::Debug + 'static {
    /// JAX dtype of one element.
    const DTYPE: DType;

    /// Source element text for `repr` and `str`.
    fn format(self) -> String;

    /// Little-endian bytes of one element (source `tobytes()`).
    fn write_le_bytes(self, out: &mut Vec<u8>);
}

impl Element for bool {
    const DTYPE: DType = DType::Bool;

    fn format(self) -> String {
        if self { " True" } else { "False" }.to_owned()
    }

    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }
}

macro_rules! impl_int_elements {
    ($($ty:ty => $dtype:expr),* $(,)?) => {
        $(
            impl Element for $ty {
                const DTYPE: DType = $dtype;

                fn format(self) -> String {
                    self.to_string()
                }

                fn write_le_bytes(self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }
            }
        )*
    };
}

impl_int_elements! {
    i8 => DType::Int8,
    i16 => DType::Int16,
    i32 => DType::Int32,
    i64 => DType::Int64,
    u8 => DType::Uint8,
    u16 => DType::Uint16,
    u32 => DType::Uint32,
    u64 => DType::Uint64,
}

macro_rules! impl_float_elements {
    ($($ty:ty => ($dtype:expr, $single:expr)),* $(,)?) => {
        $(
            impl Element for $ty {
                const DTYPE: DType = $dtype;

                fn format(self) -> String {
                    float_text(f64::from(self), $single)
                }

                fn write_le_bytes(self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }
            }
        )*
    };
}

impl_float_elements! {
    f32 => (DType::Float32, true),
    f64 => (DType::Float64, false),
}

macro_rules! impl_complex_elements {
    ($($ty:ty => ($dtype:expr, $single:expr)),* $(,)?) => {
        $(
            impl Element for $ty {
                const DTYPE: DType = $dtype;

                fn format(self) -> String {
                    complex_text(
                        Complex64::new(f64::from(self.re), f64::from(self.im)),
                        $single,
                    )
                }

                fn write_le_bytes(self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.re.to_le_bytes());
                    out.extend_from_slice(&self.im.to_le_bytes());
                }
            }
        )*
    };
}

impl_complex_elements! {
    Complex32 => (DType::Complex64, true),
    Complex64 => (DType::Complex128, false),
}

/// Source `HashableArray`.
#[derive(Clone, Debug)]
pub struct HashableArray<T> {
    val: ArrayD<T>,
}

impl<T: Element> HashableArray<T> {
    /// Source `HashableArray(val)`: copies the host array into private C-order
    /// storage so values cannot be mutated through the wrapper (structural
    /// counterpart of `setflags(write=False)`).
    pub fn new(val: ArrayViewD<'_, T>) -> Self {
        Self {
            val: val.as_standard_layout().into_owned(),
        }
    }

    pub fn val(&self) -> &ArrayD<T> {
        &self.val
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        format!("HashableArray({})", array_repr(self.val.view()))
    }

    /// Source `__str__`.
    pub fn str_value(&self) -> String {
        format!("HashableArray({})", array_str(self.val.view()))
    }
}

/// Source `__eq__`: shape and dtype equality, then `np.array_equal`.
///
/// Cross-dtype comparisons return `false`. Element equality follows IEEE, so
/// NaN payloads are unequal (matching `np.array_equal`, which is not
/// NaN-tolerant).
impl<T: Element, U: Element> PartialEq<HashableArray<U>> for HashableArray<T> {
    fn eq(&self, other: &HashableArray<U>) -> bool {
        if T::DTYPE != U::DTYPE || self.val.shape() != other.val.shape() {
            return false;
        }
        (&other.val as &dyn Any)
            .downcast_ref::<ArrayD<T>>()
            .is_some_and(|other_val| self.val == *other_val)
    }
}

/// Reflexive equality holds only for element types with reflexive `Eq`
/// (booleans and integers), excluding floating-point and complex elements
/// whose `NaN` values are non-reflexive.
impl<T: Element + Eq> Eq for HashableArray<T> {}

impl<T: Element> Hash for HashableArray<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.val.shape().hash(state);
        T::DTYPE.hash(state);
        let mut bytes = Vec::with_capacity(self.val.len() * size_of::<T>());
        for &element in self.val.iter() {
            element.write_le_bytes(&mut bytes);
        }
        bytes.hash(state);
    }
}

impl<T: Element> fmt::Display for HashableArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.str_value())
    }
}

fn default_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Bool | DType::Int64 | DType::Float64 | DType::Complex128
    )
}

/// Source `repr(np.array(...))` for the supported dtype set.
pub fn array_repr<T: Element>(array: ArrayViewD<'_, T>) -> String {
    let body = nested_lists(array, true);
    if default_dtype(T::DTYPE) {
        format!("array({body})")
    } else {
        format!("array({body}, dtype={})", T::DTYPE)
    }
}

/// Source `str(np.array(...))` for the supported dtype set.
pub fn array_str<T: Element>(array: ArrayViewD<'_, T>) -> String {
    nested_lists(array, false)
}

fn nested_lists<T: Element>(array: ArrayViewD<'_, T>, repr: bool) -> String {
    let elements: Vec<String> = array.iter().map(|&element| element.format()).collect();
    if array.ndim() == 0 {
        return elements.into_iter().next().unwrap_or_default();
    }
    build_nested(&elements, array.shape(), 0, 0, repr)
}

fn build_nested(
    elements: &[String],
    shape: &[usize],
    base: usize,
    dim: usize,
    repr: bool,
) -> String {
    let size = shape[dim];
    if dim == shape.len() - 1 {
        let separator = if repr { ", " } else { " " };
        return format!("[{}]", elements[base..base + size].join(separator));
    }
    let stride: usize = shape[dim + 1..].iter().product();
    let parts: Vec<String> = (0..size)
        .map(|offset| build_nested(elements, shape, base + offset * stride, dim + 1, repr))
        .collect();
    let separator = if repr { ",\n " } else { "\n " };
    format!("[{}]", parts.join(separator))
}

fn float_text(value: f64, single: bool) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if value == 0.0 && value.is_sign_negative() {
        return "-0.".to_owned();
    }
    let mut text = if single {
        format!("{}", value as f32)
    } else {
        format!("{value}")
    };
    if text.ends_with(".0") {
        text.truncate(text.len() - 2);
        text.push('.');
    } else if !text.contains('.') && !text.contains('e') && !text.contains('E') {
        text.push('.');
    }
    text
}

fn complex_text(value: Complex64, single: bool) -> String {
    let re = float_text(value.re, single);
    let im = float_text(value.im, single);
    let sign = if im.starts_with('-') { "" } else { "+" };
    format!("{re}{sign}{im}j")
}
