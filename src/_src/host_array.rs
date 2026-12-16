//! Dtype-erased host-array substrate for JAX's reference and test layers.
//!
//! See `docs/architectures/host-arrays.md` for the approved scope. This is not
//! a NumPy port, a traced JAX array, or an execution path for `jax.jit`.
//!
//! Semantics preserved for the covered dtype set: NumPy `result_type`
//! promotion, integer wrapping/floor-division/remainder rules, NaN-propagating
//! `maximum`/`minimum`, broadcasting, reductions with NumPy accumulator dtypes,
//! `where`/`take`/`concatenate`/`stack`/`matmul`, little-endian `tobytes()`.
//!
//! Unsupported dtypes and operations report explicit errors instead of
//! widening, truncating or silently reinterpreting values.

use std::fmt;

use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use super::dtypes::DType;

/// Dtype-erased storage. Only the dtypes listed in
/// `docs/architectures/host-arrays.md` are constructible.
#[derive(Clone, Debug, PartialEq)]
pub enum HostStorage {
    Bool(Vec<bool>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    C64(Vec<Complex32>),
    C128(Vec<Complex64>),
}

impl HostStorage {
    pub fn dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::I8(_) => DType::Int8,
            Self::I16(_) => DType::Int16,
            Self::I32(_) => DType::Int32,
            Self::I64(_) => DType::Int64,
            Self::U8(_) => DType::Uint8,
            Self::U16(_) => DType::Uint16,
            Self::U32(_) => DType::Uint32,
            Self::U64(_) => DType::Uint64,
            Self::F32(_) => DType::Float32,
            Self::F64(_) => DType::Float64,
            Self::C64(_) => DType::Complex64,
            Self::C128(_) => DType::Complex128,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bool(values) => values.len(),
            Self::I8(values) => values.len(),
            Self::I16(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
            Self::U8(values) => values.len(),
            Self::U16(values) => values.len(),
            Self::U32(values) => values.len(),
            Self::U64(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::C64(values) => values.len(),
            Self::C128(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Errors raised by the host-array layer.
#[derive(Clone, Debug, PartialEq)]
pub enum HostArrayError {
    UnsupportedDtype(DType),
    UnsupportedOperation {
        operation: &'static str,
        dtype: DType,
    },
    ShapeSizeMismatch {
        size: usize,
        shape: Vec<usize>,
    },
    Broadcast {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    AxisOutOfBounds {
        axis: usize,
        ndim: usize,
    },
    InvalidPermutation(Vec<usize>),
    Message(String),
}

impl fmt::Display for HostArrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDtype(dtype) => {
                write!(f, "host arrays do not support dtype {dtype}")
            }
            Self::UnsupportedOperation { operation, dtype } => {
                write!(f, "host arrays do not support {operation} for dtype {dtype}")
            }
            Self::ShapeSizeMismatch { size, shape } => write!(
                f,
                "cannot reshape array of size {size} into shape {}",
                python_shape(shape)
            ),
            Self::Broadcast { left, right } => write!(
                f,
                "operands could not be broadcast together with shapes {} {} ",
                python_shape(left),
                python_shape(right)
            ),
            Self::AxisOutOfBounds { axis, ndim } => write!(
                f,
                "axis {axis} is out of bounds for array of dimension {ndim}"
            ),
            Self::InvalidPermutation(axes) => write!(f, "invalid transpose of axes: {axes:?}"),
            Self::Message(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for HostArrayError {}

pub(crate) fn python_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        values => format!(
            "({})",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The dtypes implemented by this layer.
pub const SUPPORTED_DTYPES: &[DType] = &[
    DType::Bool,
    DType::Int8,
    DType::Int16,
    DType::Int32,
    DType::Int64,
    DType::Uint8,
    DType::Uint16,
    DType::Uint32,
    DType::Uint64,
    DType::Float32,
    DType::Float64,
    DType::Complex64,
    DType::Complex128,
];

pub fn is_supported_dtype(dtype: DType) -> bool {
    SUPPORTED_DTYPES.contains(&dtype)
}

fn check_supported(dtype: DType) -> Result<(), HostArrayError> {
    if is_supported_dtype(dtype) {
        Ok(())
    } else {
        Err(HostArrayError::UnsupportedDtype(dtype))
    }
}

/// A dense, row-major, dtype-erased host array.
#[derive(Clone, Debug, PartialEq)]
pub struct HostArray {
    shape: Vec<usize>,
    storage: HostStorage,
}

/// A host scalar with an explicit dtype family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostScalar {
    Bool(bool),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    C64(Complex32),
    C128(Complex64),
}

impl HostArray {
    fn from_parts(shape: Vec<usize>, storage: HostStorage) -> Result<Self, HostArrayError> {
        let size: usize = shape.iter().product();
        if size != storage.len() {
            return Err(HostArrayError::ShapeSizeMismatch {
                size: storage.len(),
                shape,
            });
        }
        Ok(Self { shape, storage })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    pub fn storage(&self) -> &HostStorage {
        &self.storage
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        self.storage.len()
    }

    pub fn is_scalar(&self) -> bool {
        self.shape.is_empty()
    }

    /// Construct from typed storage and an explicit shape.
    pub fn from_storage(
        shape: Vec<usize>,
        storage: HostStorage,
    ) -> Result<Self, HostArrayError> {
        check_supported(storage.dtype())?;
        Self::from_parts(shape, storage)
    }

    /// Source `np.zeros`.
    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Result<Self, HostArrayError> {
        check_supported(dtype)?;
        let size: usize = shape.iter().product();
        let storage = match dtype {
            DType::Bool => HostStorage::Bool(vec![false; size]),
            DType::Int8 => HostStorage::I8(vec![0; size]),
            DType::Int16 => HostStorage::I16(vec![0; size]),
            DType::Int32 => HostStorage::I32(vec![0; size]),
            DType::Int64 => HostStorage::I64(vec![0; size]),
            DType::Uint8 => HostStorage::U8(vec![0; size]),
            DType::Uint16 => HostStorage::U16(vec![0; size]),
            DType::Uint32 => HostStorage::U32(vec![0; size]),
            DType::Uint64 => HostStorage::U64(vec![0; size]),
            DType::Float32 => HostStorage::F32(vec![0.0; size]),
            DType::Float64 => HostStorage::F64(vec![0.0; size]),
            DType::Complex64 => HostStorage::C64(vec![Complex32::new(0.0, 0.0); size]),
            DType::Complex128 => HostStorage::C128(vec![Complex64::new(0.0, 0.0); size]),
            other => return Err(HostArrayError::UnsupportedDtype(other)),
        };
        Self::from_parts(shape, storage)
    }

    /// Build from a flat vector using the storage's canonical Rust type.
    pub fn from_vec_bool(values: Vec<bool>) -> Self {
        Self::from_flat(HostStorage::Bool(values))
    }

    pub fn from_vec_i8(values: Vec<i8>) -> Self {
        Self::from_flat(HostStorage::I8(values))
    }

    pub fn from_vec_i16(values: Vec<i16>) -> Self {
        Self::from_flat(HostStorage::I16(values))
    }

    pub fn from_vec_i32(values: Vec<i32>) -> Self {
        Self::from_flat(HostStorage::I32(values))
    }

    pub fn from_vec_i64(values: Vec<i64>) -> Self {
        Self::from_flat(HostStorage::I64(values))
    }

    pub fn from_vec_u8(values: Vec<u8>) -> Self {
        Self::from_flat(HostStorage::U8(values))
    }

    pub fn from_vec_u16(values: Vec<u16>) -> Self {
        Self::from_flat(HostStorage::U16(values))
    }

    pub fn from_vec_u32(values: Vec<u32>) -> Self {
        Self::from_flat(HostStorage::U32(values))
    }

    pub fn from_vec_u64(values: Vec<u64>) -> Self {
        Self::from_flat(HostStorage::U64(values))
    }

    pub fn from_vec_f32(values: Vec<f32>) -> Self {
        Self::from_flat(HostStorage::F32(values))
    }

    pub fn from_vec_f64(values: Vec<f64>) -> Self {
        Self::from_flat(HostStorage::F64(values))
    }

    pub fn from_vec_c64(values: Vec<Complex32>) -> Self {
        Self::from_flat(HostStorage::C64(values))
    }

    pub fn from_vec_c128(values: Vec<Complex64>) -> Self {
        Self::from_flat(HostStorage::C128(values))
    }

    fn from_flat(storage: HostStorage) -> Self {
        let shape = vec![storage.len()];
        Self { shape, storage }
    }

    /// A contiguous copy (the layer stores dense values only).
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// Source `np.broadcast_to`; the result is materialized.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, HostArrayError> {
        let broadcasted = broadcast_shapes(&self.shape, shape)?;
        if broadcasted != shape {
            return Err(HostArrayError::Broadcast {
                left: self.shape.clone(),
                right: shape.to_vec(),
            });
        }
        let out = broadcast_storage(&self.storage, &self.shape, shape);
        Self::from_parts(shape.to_vec(), out)
    }

    /// Source `astype`: C-style truncation and wrapping.
    pub fn cast(&self, dtype: DType) -> Result<Self, HostArrayError> {
        check_supported(dtype)?;
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let out = cast_storage(&self.storage, dtype);
        Self::from_parts(self.shape.clone(), out)
    }

    /// Source `np.asarray(x).tobytes()` for little-endian C order.
    pub fn to_bytes(&self) -> Vec<u8> {
        match &self.storage {
            HostStorage::Bool(values) => values.iter().map(|v| u8::from(*v)).collect(),
            HostStorage::I8(values) => values.iter().map(|v| *v as u8).collect(),
            HostStorage::I16(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::I32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::I64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::U8(values) => values.clone(),
            HostStorage::U16(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::U32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::U64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::F32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::F64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            HostStorage::C64(values) => values
                .iter()
                .flat_map(|v| [v.re.to_le_bytes(), v.im.to_le_bytes()].concat())
                .collect(),
            HostStorage::C128(values) => values
                .iter()
                .flat_map(|v| [v.re.to_le_bytes(), v.im.to_le_bytes()].concat())
                .collect(),
        }
    }

    /// Source `np.array_equal` for the supported dtypes.
    pub fn array_equal(&self, other: &Self) -> bool {
        self.shape == other.shape && self.storage == other.storage
    }

    /// Extract the single element of a size-1 array.
    pub fn scalar_value(&self) -> Result<HostScalar, HostArrayError> {
        if self.size() != 1 {
            return Err(HostArrayError::Message(format!(
                "can only convert an array of size 1 to a Python scalar (size {})",
                self.size()
            )));
        }
        Ok(match &self.storage {
            HostStorage::Bool(values) => HostScalar::Bool(values[0]),
            HostStorage::I8(values) => HostScalar::I64(i64::from(values[0])),
            HostStorage::I16(values) => HostScalar::I64(i64::from(values[0])),
            HostStorage::I32(values) => HostScalar::I64(i64::from(values[0])),
            HostStorage::I64(values) => HostScalar::I64(values[0]),
            HostStorage::U8(values) => HostScalar::U64(u64::from(values[0])),
            HostStorage::U16(values) => HostScalar::U64(u64::from(values[0])),
            HostStorage::U32(values) => HostScalar::U64(u64::from(values[0])),
            HostStorage::U64(values) => HostScalar::U64(values[0]),
            HostStorage::F32(values) => HostScalar::F32(values[0]),
            HostStorage::F64(values) => HostScalar::F64(values[0]),
            HostStorage::C64(values) => HostScalar::C64(values[0]),
            HostStorage::C128(values) => HostScalar::C128(values[0]),
        })
    }

    /// Whole-number value of a size-1 array (reference-layer convenience).
    pub fn to_bigint(&self) -> Result<BigInt, HostArrayError> {
        Ok(match self.scalar_value()? {
            HostScalar::Bool(value) => BigInt::from(u8::from(value)),
            HostScalar::I64(value) => BigInt::from(value),
            HostScalar::U64(value) => BigInt::from(value),
            HostScalar::F32(value) => BigInt::from(value as i64),
            HostScalar::F64(value) => BigInt::from(value as i64),
            HostScalar::C64(value) => BigInt::from(value.re as i64),
            HostScalar::C128(value) => BigInt::from(value.re as i64),
        })
    }
}

/// Row-major strides for `shape`.
pub(crate) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1] * shape[index + 1];
    }
    strides
}

/// NumPy broadcasting of two shapes.
pub fn broadcast_shapes(left: &[usize], right: &[usize]) -> Result<Vec<usize>, HostArrayError> {
    let rank = left.len().max(right.len());
    let mut out = vec![0; rank];
    for offset in 0..rank {
        let left_index = offset + left.len();
        let right_index = offset + right.len();
        let a = if left_index < rank {
            1
        } else {
            left[left_index - rank]
        };
        let b = if right_index < rank {
            1
        } else {
            right[right_index - rank]
        };
        out[offset] = if a == b {
            a
        } else if a == 1 {
            b
        } else if b == 1 {
            a
        } else {
            return Err(HostArrayError::Broadcast {
                left: left.to_vec(),
                right: right.to_vec(),
            });
        };
    }
    Ok(out)
}
/// Internal numeric value used by casts (wide enough for every supported dtype).
#[derive(Clone, Copy, Debug)]
enum Num {
    I(i128),
    U(u128),
    F(f64),
    C(f64, f64),
}

fn gather_storage(storage: &HostStorage, indices: &[usize]) -> HostStorage {
    match storage {
        HostStorage::Bool(values) => HostStorage::Bool(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::I8(values) => HostStorage::I8(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::I16(values) => HostStorage::I16(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::I32(values) => HostStorage::I32(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::I64(values) => HostStorage::I64(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::U8(values) => HostStorage::U8(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::U16(values) => HostStorage::U16(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::U32(values) => HostStorage::U32(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::U64(values) => HostStorage::U64(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::F32(values) => HostStorage::F32(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::F64(values) => HostStorage::F64(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::C64(values) => HostStorage::C64(indices.iter().map(|i| values[*i]).collect()),
        HostStorage::C128(values) => {
            HostStorage::C128(indices.iter().map(|i| values[*i]).collect())
        }
    }
}

fn broadcast_storage(storage: &HostStorage, from: &[usize], to: &[usize]) -> HostStorage {
    if from == to {
        return storage.clone();
    }
    let rank = to.len();
    let offset = rank - from.len();
    let from_strides = row_major_strides(from);
    let size: usize = to.iter().product();
    let mut indices = Vec::with_capacity(size);
    for flat in 0..size {
        let mut remainder = flat;
        let mut source_offset = 0;
        for axis in (0..rank).rev() {
            let dim = to[axis];
            let coordinate = if dim == 0 { 0 } else { remainder % dim };
            remainder /= dim.max(1);
            if axis >= offset {
                let source_axis = axis - offset;
                if from[source_axis] != 1 {
                    source_offset += coordinate * from_strides[source_axis];
                }
            }
        }
        indices.push(source_offset);
    }
    gather_storage(storage, &indices)
}

fn storage_to_nums(storage: &HostStorage) -> Vec<Num> {
    match storage {
        HostStorage::Bool(values) => values
            .iter()
            .map(|v| Num::I(i128::from(u8::from(*v))))
            .collect(),
        HostStorage::I8(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        HostStorage::I16(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        HostStorage::I32(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        HostStorage::I64(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        HostStorage::U8(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        HostStorage::U16(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        HostStorage::U32(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        HostStorage::U64(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        HostStorage::F32(values) => values.iter().map(|v| Num::F(f64::from(*v))).collect(),
        HostStorage::F64(values) => values.iter().map(|v| Num::F(*v)).collect(),
        HostStorage::C64(values) => values
            .iter()
            .map(|v| Num::C(f64::from(v.re), f64::from(v.im)))
            .collect(),
        HostStorage::C128(values) => values.iter().map(|v| Num::C(v.re, v.im)).collect(),
    }
}

fn num_to_f64(value: Num) -> f64 {
    match value {
        Num::I(value) => value as f64,
        Num::U(value) => value as f64,
        Num::F(value) => value,
        Num::C(re, _) => re,
    }
}

fn num_to_i128(value: Num) -> i128 {
    match value {
        Num::I(value) => value,
        Num::U(value) => value as i128,
        Num::F(value) => value.trunc() as i128,
        Num::C(re, _) => re.trunc() as i128,
    }
}

fn num_to_u128(value: Num) -> u128 {
    match value {
        Num::I(value) => value as u128,
        Num::U(value) => value,
        Num::F(value) => value.trunc() as u128,
        Num::C(re, _) => re.trunc() as u128,
    }
}

fn wrap_signed(value: u128, bits: u32) -> i128 {
    let modulus = 1u128 << bits;
    let wrapped = value % modulus;
    if wrapped >= (1u128 << (bits - 1)) {
        wrapped as i128 - modulus as i128
    } else {
        wrapped as i128
    }
}

fn wrap_unsigned(value: u128, bits: u32) -> u128 {
    value % (1u128 << bits)
}

fn nums_to_storage(values: &[Num], dtype: DType) -> HostStorage {
    let int_value = |value: Num| num_to_i128(value) as u128;
    match dtype {
        DType::Bool => HostStorage::Bool(
            values
                .iter()
                .map(|value| match value {
                    Num::I(inner) => *inner != 0,
                    Num::U(inner) => *inner != 0,
                    Num::F(inner) => *inner != 0.0,
                    Num::C(re, im) => *re != 0.0 || *im != 0.0,
                })
                .collect(),
        ),
        DType::Int8 => HostStorage::I8(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 8) as i8)
                .collect(),
        ),
        DType::Int16 => HostStorage::I16(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 16) as i16)
                .collect(),
        ),
        DType::Int32 => HostStorage::I32(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 32) as i32)
                .collect(),
        ),
        DType::Int64 => HostStorage::I64(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 64) as i64)
                .collect(),
        ),
        DType::Uint8 => HostStorage::U8(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 8) as u8)
                .collect(),
        ),
        DType::Uint16 => HostStorage::U16(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 16) as u16)
                .collect(),
        ),
        DType::Uint32 => HostStorage::U32(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 32) as u32)
                .collect(),
        ),
        DType::Uint64 => HostStorage::U64(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 64) as u64)
                .collect(),
        ),
        DType::Float32 => HostStorage::F32(
            values
                .iter()
                .map(|value| num_to_f64(*value) as f32)
                .collect(),
        ),
        DType::Float64 => HostStorage::F64(values.iter().map(|value| num_to_f64(*value)).collect()),
        DType::Complex64 => HostStorage::C64(
            values
                .iter()
                .map(|value| match value {
                    Num::C(re, im) => Complex32::new(*re as f32, *im as f32),
                    other => Complex32::new(num_to_f64(*other) as f32, 0.0),
                })
                .collect(),
        ),
        DType::Complex128 => HostStorage::C128(
            values
                .iter()
                .map(|value| match value {
                    Num::C(re, im) => Complex64::new(*re, *im),
                    other => Complex64::new(num_to_f64(*other), 0.0),
                })
                .collect(),
        ),
        other => unreachable!("unsupported dtype {other} passed cast validation"),
    }
}

fn cast_storage(storage: &HostStorage, dtype: DType) -> HostStorage {
    if storage.dtype() == DType::Bool && dtype == DType::Bool {
        return storage.clone();
    }
    nums_to_storage(&storage_to_nums(storage), dtype)
}

fn is_integer_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    )
}

fn is_signed_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64)
}

fn is_float_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Float32 | DType::Float64)
}

fn is_complex_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::Complex64 | DType::Complex128)
}

fn int_bits(dtype: DType) -> u32 {
    match dtype {
        DType::Int8 | DType::Uint8 => 8,
        DType::Int16 | DType::Uint16 => 16,
        DType::Int32 | DType::Uint32 => 32,
        DType::Int64 | DType::Uint64 => 64,
        _ => 0,
    }
}

fn next_signed(width: u32) -> Option<DType> {
    Some(match width {
        8 => DType::Int16,
        16 => DType::Int32,
        32 => DType::Int64,
        _ => return None,
    })
}

/// Source `np.promote_types` for the supported dtype set.
pub fn numpy_promote(left: DType, right: DType) -> Result<DType, HostArrayError> {
    check_supported(left)?;
    check_supported(right)?;
    if left == right {
        return Ok(left);
    }
    if left == DType::Bool {
        return Ok(right);
    }
    if right == DType::Bool {
        return Ok(left);
    }
    if is_integer_dtype(left) && is_integer_dtype(right) {
        let left_signed = is_signed_dtype(left);
        let right_signed = is_signed_dtype(right);
        if left_signed == right_signed {
            let bits = int_bits(left).max(int_bits(right));
            return Ok(if left_signed {
                match bits {
                    8 => DType::Int8,
                    16 => DType::Int16,
                    32 => DType::Int32,
                    _ => DType::Int64,
                }
            } else {
                match bits {
                    8 => DType::Uint8,
                    16 => DType::Uint16,
                    32 => DType::Uint32,
                    _ => DType::Uint64,
                }
            });
        }
        let (signed_dtype, unsigned_dtype) = if left_signed {
            (left, right)
        } else {
            (right, left)
        };
        let signed_bits = int_bits(signed_dtype);
        let unsigned_bits = int_bits(unsigned_dtype);
        if unsigned_bits < signed_bits {
            return Ok(signed_dtype);
        }
        // NumPy promotes the int64/uint64 pair to float64.
        return Ok(next_signed(unsigned_bits).unwrap_or(DType::Float64));
    }
    if is_integer_dtype(left) && is_float_dtype(right) {
        return promote_int_with_float(left, right);
    }
    if is_float_dtype(left) && is_integer_dtype(right) {
        return promote_int_with_float(right, left);
    }
    if is_float_dtype(left) && is_float_dtype(right) {
        return Ok(if left == DType::Float64 || right == DType::Float64 {
            DType::Float64
        } else {
            DType::Float32
        });
    }
    if is_float_dtype(left) && is_complex_dtype(right) {
        return promote_real_with_complex(left, right);
    }
    if is_complex_dtype(left) && is_float_dtype(right) {
        return promote_real_with_complex(right, left);
    }
    if is_integer_dtype(left) && is_complex_dtype(right) {
        let real = promote_int_with_float(left, complex_component_float(right))?;
        return promote_real_with_complex(real, right);
    }
    if is_complex_dtype(left) && is_integer_dtype(right) {
        let real = promote_int_with_float(right, complex_component_float(left))?;
        return promote_real_with_complex(real, left);
    }
    if is_complex_dtype(left) && is_complex_dtype(right) {
        return Ok(if left == DType::Complex128 || right == DType::Complex128 {
            DType::Complex128
        } else {
            DType::Complex64
        });
    }
    Err(HostArrayError::Message(format!(
        "cannot promote {left} and {right}"
    )))
}

fn complex_component_float(dtype: DType) -> DType {
    if dtype == DType::Complex128 {
        DType::Float64
    } else {
        DType::Float32
    }
}

fn promote_int_with_float(integer: DType, float: DType) -> Result<DType, HostArrayError> {
    if float == DType::Float64 {
        return Ok(DType::Float64);
    }
    // NumPy keeps float32 only when the integer precision fits its mantissa.
    Ok(match int_bits(integer) {
        8 | 16 => DType::Float32,
        _ => DType::Float64,
    })
}

fn promote_real_with_complex(real: DType, complex: DType) -> Result<DType, HostArrayError> {
    Ok(if complex == DType::Complex128 || real == DType::Float64 {
        DType::Complex128
    } else {
        DType::Complex64
    })
}

/// Source `np.result_type` over the supported dtype set.
pub fn numpy_result_type(dtypes: &[DType]) -> Result<DType, HostArrayError> {
    let mut iter = dtypes.iter();
    let Some(first) = iter.next() else {
        return Err(HostArrayError::Message(
            "at least one dtype is required".to_owned(),
        ));
    };
    let mut result = *first;
    for dtype in iter {
        result = numpy_promote(result, *dtype)?;
    }
    Ok(result)
}

impl HostArray {
    /// Source `np.reshape`, including one `-1` inference.
    pub fn reshape(&self, shape: &[isize]) -> Result<Self, HostArrayError> {
        let size = self.size();
        let mut target = Vec::with_capacity(shape.len());
        let mut inferred: Option<usize> = None;
        let mut known: usize = 1;
        for (index, dim) in shape.iter().enumerate() {
            if *dim == -1 {
                if inferred.is_some() {
                    return Err(HostArrayError::Message(
                        "can only specify one unknown dimension".to_owned(),
                    ));
                }
                inferred = Some(index);
                target.push(0);
            } else if *dim < 0 {
                return Err(HostArrayError::Message(format!(
                    "negative dimensions are not allowed: {shape:?}"
                )));
            } else {
                known = known.saturating_mul(*dim as usize);
                target.push(*dim as usize);
            }
        }
        if let Some(index) = inferred {
            if known == 0 || size % known != 0 {
                return Err(HostArrayError::ShapeSizeMismatch {
                    size,
                    shape: target.clone(),
                });
            }
            target[index] = size / known;
        } else if known != size {
            return Err(HostArrayError::ShapeSizeMismatch { size, shape: target });
        }
        Self::from_parts(target, self.storage.clone())
    }

    /// Source `np.transpose` with the default reversed permutation.
    pub fn transpose(&self, permutation: Option<&[usize]>) -> Result<Self, HostArrayError> {
        let ndim = self.ndim();
        let permutation: Vec<usize> = match permutation {
            None => (0..ndim).rev().collect(),
            Some(values) => values.to_vec(),
        };
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        if sorted != (0..ndim).collect::<Vec<_>>() {
            return Err(HostArrayError::InvalidPermutation(permutation));
        }
        let new_shape: Vec<usize> = permutation.iter().map(|axis| self.shape[*axis]).collect();
        let old_strides = row_major_strides(&self.shape);
        let new_strides: Vec<usize> = permutation.iter().map(|axis| old_strides[*axis]).collect();
        let size = self.size();
        let mut indices = Vec::with_capacity(size);
        for flat in 0..size {
            let mut remainder = flat;
            let mut source_offset = 0;
            for axis in (0..new_shape.len()).rev() {
                let dim = new_shape[axis];
                let coordinate = if dim == 0 { 0 } else { remainder % dim };
                remainder /= dim.max(1);
                source_offset += coordinate * new_strides[axis];
            }
            indices.push(source_offset);
        }
        let storage = gather_storage(&self.storage, &indices);
        Self::from_parts(new_shape, storage)
    }
}
// __PART3__

