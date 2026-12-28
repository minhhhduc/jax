//! Port of `jax/_src/hashable_array.py`.
//!
//! The source wraps a copied, read-only external NumPy array. The port stores a
//! dense [`NdArrayValue`] copy (the approved reference/test host substrate) and
//! exposes the same hash `(shape, dtype, tobytes())` and equality contract.
//!
//! Narrowing: NumPy's `repr`/`str` summarize very large arrays; the port always
//! renders the full element list, and the dtype suffix follows NumPy's default
//! dtype rules for the supported dtype set.

use std::fmt;
use std::hash::{Hash, Hasher};

use num_complex::Complex64;

use super::dtypes::DType;
use super::ndarray_host::{NdArrayValue, NdArrayStorage};

/// Source `HashableArray`.
#[derive(Clone, Debug)]
pub struct HashableArray {
    val: NdArrayValue,
}

impl HashableArray {
    /// Source `HashableArray(val)`: copies the host array and treats it as
    /// read-only (the port never exposes mutable storage).
    pub fn new(val: &NdArrayValue) -> Self {
        Self { val: val.copy() }
    }

    pub fn val(&self) -> &NdArrayValue {
        &self.val
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        format!("HashableArray({})", array_repr(&self.val))
    }

    /// Source `__str__`.
    pub fn str_value(&self) -> String {
        format!("HashableArray({})", array_str(&self.val))
    }
}

impl PartialEq for HashableArray {
    fn eq(&self, other: &Self) -> bool {
        self.val.dtype() == other.val.dtype()
            && self.val.shape() == other.val.shape()
            && self.val.array_equal(&other.val)
    }
}

impl Eq for HashableArray {}

impl Hash for HashableArray {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.val.shape().hash(state);
        self.val.dtype().hash(state);
        self.val.to_bytes().hash(state);
    }
}

impl fmt::Display for HashableArray {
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
pub fn array_repr(array: &NdArrayValue) -> String {
    let body = nested_lists(array, true);
    if default_dtype(array.dtype()) {
        format!("array({body})")
    } else {
        format!("array({body}, dtype={})", array.dtype())
    }
}

/// Source `str(np.array(...))` for the supported dtype set.
pub fn array_str(array: &NdArrayValue) -> String {
    nested_lists(array, false)
}

fn nested_lists(array: &NdArrayValue, repr: bool) -> String {
    if array.ndim() == 0 {
        return format_element(array, 0, repr);
    }
    build_nested(array, 0, 0, repr)
}

fn build_nested(array: &NdArrayValue, base: usize, dim: usize, repr: bool) -> String {
    let ndim = array.ndim();
    let size = array.shape()[dim];
    if dim == ndim - 1 {
        let parts: Vec<String> = (0..size)
            .map(|offset| format_element(array, base + offset, repr))
            .collect();
        let separator = if repr { ", " } else { " " };
        return format!("[{}]", parts.join(separator));
    }
    let stride: usize = array.shape()[dim + 1..].iter().product();
    let parts: Vec<String> = (0..size)
        .map(|offset| build_nested(array, base + offset * stride, dim + 1, repr))
        .collect();
    let separator = if repr { ",\n " } else { "\n " };
    format!("[{}]", parts.join(separator))
}

fn format_element(array: &NdArrayValue, index: usize, repr: bool) -> String {
    match array.storage() {
        NdArrayStorage::Bool(values) => {
            if values[index] {
                " True".to_owned()
            } else {
                "False".to_owned()
            }
        }
        NdArrayStorage::I8(values) => values[index].to_string(),
        NdArrayStorage::I16(values) => values[index].to_string(),
        NdArrayStorage::I32(values) => values[index].to_string(),
        NdArrayStorage::I64(values) => values[index].to_string(),
        NdArrayStorage::U8(values) => values[index].to_string(),
        NdArrayStorage::U16(values) => values[index].to_string(),
        NdArrayStorage::U32(values) => values[index].to_string(),
        NdArrayStorage::U64(values) => values[index].to_string(),
        NdArrayStorage::F32(values) => float_text(f64::from(values[index]), true, repr),
        NdArrayStorage::F64(values) => float_text(values[index], false, repr),
        NdArrayStorage::C64(values) => complex_text(
            Complex64::new(f64::from(values[index].re), f64::from(values[index].im)),
            true,
        ),
        NdArrayStorage::C128(values) => complex_text(values[index], false),
    }
}

fn float_text(value: f64, single: bool, repr: bool) -> String {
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
    let _ = repr;
    text
}

fn complex_text(value: Complex64, single: bool) -> String {
    let re = float_text(value.re, single, true);
    let im = float_text(value.im, single, true);
    let sign = if im.starts_with('-') { "" } else { "+" };
    let im = im.trim_start_matches('-');
    format!("{re}{sign}{im}j")
}
