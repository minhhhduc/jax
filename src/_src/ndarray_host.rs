//! ndarray-backed compatibility adapter for JAX's reference and test layers.
//!
//! See `docs/architectures/ndarray-host.md` for the approved scope. Structural
//! array operations (reshape, transpose, broadcast, slicing, flip, take,
//! concatenate/stack, cumulative/argreduce, float maps, matmul for
//! float32/float64) delegate to the `ndarray` crate; this module retains the
//! dtype-erased rows used by the reference/test boundary. It is not a NumPy
//! port, a traced JAX array, or an execution path for `jax.jit`.
//!
//! Semantics preserved for the covered dtype set: NumPy `result_type`
//! promotion, integer wrapping/floor-division/remainder rules, NaN-propagating
//! `maximum`/`minimum`, broadcasting, reductions with NumPy accumulator dtypes,
//! `where`/`take`/`concatenate`/`stack`/`matmul`, little-endian `tobytes()`.
//!
//! Unsupported dtypes and operations report explicit errors instead of
//! widening, truncating or silently reinterpreting values.

use std::any::Any;
use std::borrow::Cow;
use std::fmt;

use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

use ndarray::{Array2, ArrayD, ArrayViewD, Axis, IxDyn, Slice, Zip};

use super::core::CoreIrValue;
use super::dtypes::DType;

/// Dtype-erased storage. Only the dtypes listed in
/// `docs/architectures/ndarray-host.md` are constructible.
#[derive(Clone, Debug, PartialEq)]
pub enum NdArrayStorage {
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

impl NdArrayStorage {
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
pub enum NdArrayValueError {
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

impl fmt::Display for NdArrayValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDtype(dtype) => {
                write!(f, "host arrays do not support dtype {dtype}")
            }
            Self::UnsupportedOperation { operation, dtype } => {
                write!(
                    f,
                    "host arrays do not support {operation} for dtype {dtype}"
                )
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

impl std::error::Error for NdArrayValueError {}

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

fn check_supported(dtype: DType) -> Result<(), NdArrayValueError> {
    if is_supported_dtype(dtype) {
        Ok(())
    } else {
        Err(NdArrayValueError::UnsupportedDtype(dtype))
    }
}

/// A dense, row-major, dtype-erased host array.
#[derive(Clone, Debug, PartialEq)]
pub struct NdArrayValue {
    shape: Vec<usize>,
    storage: NdArrayStorage,
}

/// A host scalar with an explicit dtype family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NdArrayScalar {
    Bool(bool),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    C64(Complex32),
    C128(Complex64),
}

impl NdArrayValue {
    fn from_parts(shape: Vec<usize>, storage: NdArrayStorage) -> Result<Self, NdArrayValueError> {
        let size: usize = shape.iter().product();
        if size != storage.len() {
            return Err(NdArrayValueError::ShapeSizeMismatch {
                size: storage.len(),
                shape,
            });
        }
        Ok(Self { shape, storage })
    }

    fn as_ndarray(&self) -> ArrayD<Num> {
        ArrayD::from_shape_vec(IxDyn(&self.shape), storage_to_nums(&self.storage))
            .expect("host storage length matches shape")
    }

    fn from_ndarray(array: ArrayD<Num>, dtype: DType) -> Self {
        let shape = array.shape().to_vec();
        let values: Vec<Num> = array.iter().copied().collect();
        let storage = nums_to_storage(&values, dtype);
        Self::from_parts(shape, storage).expect("ndarray shape and storage agree")
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    pub fn storage(&self) -> &NdArrayStorage {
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
    pub fn from_storage(shape: Vec<usize>, storage: NdArrayStorage) -> Result<Self, NdArrayValueError> {
        check_supported(storage.dtype())?;
        Self::from_parts(shape, storage)
    }

    /// Source `np.zeros`.
    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Result<Self, NdArrayValueError> {
        check_supported(dtype)?;
        let size: usize = shape.iter().product();
        let storage = match dtype {
            DType::Bool => NdArrayStorage::Bool(vec![false; size]),
            DType::Int8 => NdArrayStorage::I8(vec![0; size]),
            DType::Int16 => NdArrayStorage::I16(vec![0; size]),
            DType::Int32 => NdArrayStorage::I32(vec![0; size]),
            DType::Int64 => NdArrayStorage::I64(vec![0; size]),
            DType::Uint8 => NdArrayStorage::U8(vec![0; size]),
            DType::Uint16 => NdArrayStorage::U16(vec![0; size]),
            DType::Uint32 => NdArrayStorage::U32(vec![0; size]),
            DType::Uint64 => NdArrayStorage::U64(vec![0; size]),
            DType::Float32 => NdArrayStorage::F32(vec![0.0; size]),
            DType::Float64 => NdArrayStorage::F64(vec![0.0; size]),
            DType::Complex64 => NdArrayStorage::C64(vec![Complex32::new(0.0, 0.0); size]),
            DType::Complex128 => NdArrayStorage::C128(vec![Complex64::new(0.0, 0.0); size]),
            other => return Err(NdArrayValueError::UnsupportedDtype(other)),
        };
        Self::from_parts(shape, storage)
    }

    /// Source `np.ones`.
    pub fn ones(shape: Vec<usize>, dtype: DType) -> Result<Self, NdArrayValueError> {
        Self::full(shape, scalar_one(dtype)?)?.cast(dtype)
    }

    /// Source `np.full(shape, value)`; the result is materialized.
    pub fn full(shape: Vec<usize>, value: NdArrayScalar) -> Result<Self, NdArrayValueError> {
        Self::scalar(value)?.broadcast_to(&shape)
    }

    /// A rank-zero host array.
    pub fn scalar(value: NdArrayScalar) -> Result<Self, NdArrayValueError> {
        let storage = match value {
            NdArrayScalar::Bool(value) => NdArrayStorage::Bool(vec![value]),
            NdArrayScalar::I64(value) => NdArrayStorage::I64(vec![value]),
            NdArrayScalar::U64(value) => NdArrayStorage::U64(vec![value]),
            NdArrayScalar::F32(value) => NdArrayStorage::F32(vec![value]),
            NdArrayScalar::F64(value) => NdArrayStorage::F64(vec![value]),
            NdArrayScalar::C64(value) => NdArrayStorage::C64(vec![value]),
            NdArrayScalar::C128(value) => NdArrayStorage::C128(vec![value]),
        };
        Self::from_parts(Vec::new(), storage)
    }

    /// Build from a flat vector using the storage's canonical Rust type.
    pub fn from_vec_bool(values: Vec<bool>) -> Self {
        Self::from_flat(NdArrayStorage::Bool(values))
    }

    pub fn from_vec_i8(values: Vec<i8>) -> Self {
        Self::from_flat(NdArrayStorage::I8(values))
    }

    pub fn from_vec_i16(values: Vec<i16>) -> Self {
        Self::from_flat(NdArrayStorage::I16(values))
    }

    pub fn from_vec_i32(values: Vec<i32>) -> Self {
        Self::from_flat(NdArrayStorage::I32(values))
    }

    pub fn from_vec_i64(values: Vec<i64>) -> Self {
        Self::from_flat(NdArrayStorage::I64(values))
    }

    pub fn from_vec_u8(values: Vec<u8>) -> Self {
        Self::from_flat(NdArrayStorage::U8(values))
    }

    pub fn from_vec_u16(values: Vec<u16>) -> Self {
        Self::from_flat(NdArrayStorage::U16(values))
    }

    pub fn from_vec_u32(values: Vec<u32>) -> Self {
        Self::from_flat(NdArrayStorage::U32(values))
    }

    pub fn from_vec_u64(values: Vec<u64>) -> Self {
        Self::from_flat(NdArrayStorage::U64(values))
    }

    pub fn from_vec_f32(values: Vec<f32>) -> Self {
        Self::from_flat(NdArrayStorage::F32(values))
    }

    pub fn from_vec_f64(values: Vec<f64>) -> Self {
        Self::from_flat(NdArrayStorage::F64(values))
    }

    pub fn from_vec_c64(values: Vec<Complex32>) -> Self {
        Self::from_flat(NdArrayStorage::C64(values))
    }

    pub fn from_vec_c128(values: Vec<Complex64>) -> Self {
        Self::from_flat(NdArrayStorage::C128(values))
    }

    fn from_flat(storage: NdArrayStorage) -> Self {
        let shape = vec![storage.len()];
        Self { shape, storage }
    }

    /// A contiguous copy (the layer stores dense values only).
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// Source `np.broadcast_to`; the result is materialized.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, NdArrayValueError> {
        let broadcasted = broadcast_shapes(&self.shape, shape)?;
        if broadcasted != shape {
            return Err(NdArrayValueError::Broadcast {
                left: self.shape.clone(),
                right: shape.to_vec(),
            });
        }
        let dtype = self.dtype();
        let array = self
            .as_ndarray()
            .broadcast(IxDyn(shape))
            .ok_or_else(|| NdArrayValueError::Broadcast {
                left: self.shape.clone(),
                right: shape.to_vec(),
            })?
            .to_owned();
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Source `astype`: C-style truncation and wrapping.
    pub fn cast(&self, dtype: DType) -> Result<Self, NdArrayValueError> {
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
            NdArrayStorage::Bool(values) => values.iter().map(|v| u8::from(*v)).collect(),
            NdArrayStorage::I8(values) => values.iter().map(|v| *v as u8).collect(),
            NdArrayStorage::I16(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::I32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::I64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::U8(values) => values.clone(),
            NdArrayStorage::U16(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::U32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::U64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::F32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::F64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            NdArrayStorage::C64(values) => values
                .iter()
                .flat_map(|v| [v.re.to_le_bytes(), v.im.to_le_bytes()].concat())
                .collect(),
            NdArrayStorage::C128(values) => values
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
    pub fn scalar_value(&self) -> Result<NdArrayScalar, NdArrayValueError> {
        if self.size() != 1 {
            return Err(NdArrayValueError::Message(format!(
                "can only convert an array of size 1 to a Python scalar (size {})",
                self.size()
            )));
        }
        Ok(match &self.storage {
            NdArrayStorage::Bool(values) => NdArrayScalar::Bool(values[0]),
            NdArrayStorage::I8(values) => NdArrayScalar::I64(i64::from(values[0])),
            NdArrayStorage::I16(values) => NdArrayScalar::I64(i64::from(values[0])),
            NdArrayStorage::I32(values) => NdArrayScalar::I64(i64::from(values[0])),
            NdArrayStorage::I64(values) => NdArrayScalar::I64(values[0]),
            NdArrayStorage::U8(values) => NdArrayScalar::U64(u64::from(values[0])),
            NdArrayStorage::U16(values) => NdArrayScalar::U64(u64::from(values[0])),
            NdArrayStorage::U32(values) => NdArrayScalar::U64(u64::from(values[0])),
            NdArrayStorage::U64(values) => NdArrayScalar::U64(values[0]),
            NdArrayStorage::F32(values) => NdArrayScalar::F32(values[0]),
            NdArrayStorage::F64(values) => NdArrayScalar::F64(values[0]),
            NdArrayStorage::C64(values) => NdArrayScalar::C64(values[0]),
            NdArrayStorage::C128(values) => NdArrayScalar::C128(values[0]),
        })
    }

    /// Whole-number value of a size-1 array (reference-layer convenience).
    pub fn to_bigint(&self) -> Result<BigInt, NdArrayValueError> {
        Ok(match self.scalar_value()? {
            NdArrayScalar::Bool(value) => BigInt::from(u8::from(value)),
            NdArrayScalar::I64(value) => BigInt::from(value),
            NdArrayScalar::U64(value) => BigInt::from(value),
            NdArrayScalar::F32(value) => BigInt::from(value as i64),
            NdArrayScalar::F64(value) => BigInt::from(value as i64),
            NdArrayScalar::C64(value) => BigInt::from(value.re as i64),
            NdArrayScalar::C128(value) => BigInt::from(value.re as i64),
        })
    }
}

fn scalar_one(dtype: DType) -> Result<NdArrayScalar, NdArrayValueError> {
    check_supported(dtype)?;
    Ok(match dtype {
        DType::Bool => NdArrayScalar::Bool(true),
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => NdArrayScalar::I64(1),
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => NdArrayScalar::U64(1),
        DType::Float32 => NdArrayScalar::F32(1.0),
        DType::Float64 => NdArrayScalar::F64(1.0),
        DType::Complex64 => NdArrayScalar::C64(Complex32::new(1.0, 0.0)),
        DType::Complex128 => NdArrayScalar::C128(Complex64::new(1.0, 0.0)),
        other => return Err(NdArrayValueError::UnsupportedDtype(other)),
    })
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
pub fn broadcast_shapes(left: &[usize], right: &[usize]) -> Result<Vec<usize>, NdArrayValueError> {
    let rank = left.len().max(right.len());
    let mut out = vec![0; rank];
    for (offset, slot) in out.iter_mut().enumerate() {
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
        *slot = if a == b {
            a
        } else if a == 1 {
            b
        } else if b == 1 {
            a
        } else {
            return Err(NdArrayValueError::Broadcast {
                left: left.to_vec(),
                right: right.to_vec(),
            });
        };
    }
    Ok(out)
}
/// Internal numeric value used by casts (wide enough for every supported dtype).
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum Num {
    I(i128),
    U(u128),
    F(f64),
    C(f64, f64),
}

pub(crate) fn gather_storage(storage: &NdArrayStorage, indices: &[usize]) -> NdArrayStorage {
    match storage {
        NdArrayStorage::Bool(values) => {
            NdArrayStorage::Bool(indices.iter().map(|i| values[*i]).collect())
        }
        NdArrayStorage::I8(values) => NdArrayStorage::I8(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::I16(values) => NdArrayStorage::I16(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::I32(values) => NdArrayStorage::I32(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::I64(values) => NdArrayStorage::I64(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::U8(values) => NdArrayStorage::U8(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::U16(values) => NdArrayStorage::U16(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::U32(values) => NdArrayStorage::U32(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::U64(values) => NdArrayStorage::U64(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::F32(values) => NdArrayStorage::F32(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::F64(values) => NdArrayStorage::F64(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::C64(values) => NdArrayStorage::C64(indices.iter().map(|i| values[*i]).collect()),
        NdArrayStorage::C128(values) => {
            NdArrayStorage::C128(indices.iter().map(|i| values[*i]).collect())
        }
    }
}

fn broadcast_storage(storage: &NdArrayStorage, from: &[usize], to: &[usize]) -> NdArrayStorage {
    if from == to {
        return storage.clone();
    }
    let size: usize = to.iter().product();
    if size == 0 {
        return match storage {
            NdArrayStorage::Bool(_) => NdArrayStorage::Bool(Vec::new()),
            NdArrayStorage::I8(_) => NdArrayStorage::I8(Vec::new()),
            NdArrayStorage::I16(_) => NdArrayStorage::I16(Vec::new()),
            NdArrayStorage::I32(_) => NdArrayStorage::I32(Vec::new()),
            NdArrayStorage::I64(_) => NdArrayStorage::I64(Vec::new()),
            NdArrayStorage::U8(_) => NdArrayStorage::U8(Vec::new()),
            NdArrayStorage::U16(_) => NdArrayStorage::U16(Vec::new()),
            NdArrayStorage::U32(_) => NdArrayStorage::U32(Vec::new()),
            NdArrayStorage::U64(_) => NdArrayStorage::U64(Vec::new()),
            NdArrayStorage::F32(_) => NdArrayStorage::F32(Vec::new()),
            NdArrayStorage::F64(_) => NdArrayStorage::F64(Vec::new()),
            NdArrayStorage::C64(_) => NdArrayStorage::C64(Vec::new()),
            NdArrayStorage::C128(_) => NdArrayStorage::C128(Vec::new()),
        };
    }
    if storage.len() == 1 {
        return match storage {
            NdArrayStorage::Bool(v) => NdArrayStorage::Bool(vec![v[0]; size]),
            NdArrayStorage::I8(v) => NdArrayStorage::I8(vec![v[0]; size]),
            NdArrayStorage::I16(v) => NdArrayStorage::I16(vec![v[0]; size]),
            NdArrayStorage::I32(v) => NdArrayStorage::I32(vec![v[0]; size]),
            NdArrayStorage::I64(v) => NdArrayStorage::I64(vec![v[0]; size]),
            NdArrayStorage::U8(v) => NdArrayStorage::U8(vec![v[0]; size]),
            NdArrayStorage::U16(v) => NdArrayStorage::U16(vec![v[0]; size]),
            NdArrayStorage::U32(v) => NdArrayStorage::U32(vec![v[0]; size]),
            NdArrayStorage::U64(v) => NdArrayStorage::U64(vec![v[0]; size]),
            NdArrayStorage::F32(v) => NdArrayStorage::F32(vec![v[0]; size]),
            NdArrayStorage::F64(v) => NdArrayStorage::F64(vec![v[0]; size]),
            NdArrayStorage::C64(v) => NdArrayStorage::C64(vec![v[0]; size]),
            NdArrayStorage::C128(v) => NdArrayStorage::C128(vec![v[0]; size]),
        };
    }
    let rank = to.len();
    let offset = rank - from.len();
    let from_strides = row_major_strides(from);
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

pub(crate) fn storage_to_nums(storage: &NdArrayStorage) -> Vec<Num> {
    match storage {
        NdArrayStorage::Bool(values) => values
            .iter()
            .map(|v| Num::I(i128::from(u8::from(*v))))
            .collect(),
        NdArrayStorage::I8(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        NdArrayStorage::I16(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        NdArrayStorage::I32(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        NdArrayStorage::I64(values) => values.iter().map(|v| Num::I(i128::from(*v))).collect(),
        NdArrayStorage::U8(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        NdArrayStorage::U16(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        NdArrayStorage::U32(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        NdArrayStorage::U64(values) => values.iter().map(|v| Num::U(u128::from(*v))).collect(),
        NdArrayStorage::F32(values) => values.iter().map(|v| Num::F(f64::from(*v))).collect(),
        NdArrayStorage::F64(values) => values.iter().map(|v| Num::F(*v)).collect(),
        NdArrayStorage::C64(values) => values
            .iter()
            .map(|v| Num::C(f64::from(v.re), f64::from(v.im)))
            .collect(),
        NdArrayStorage::C128(values) => values.iter().map(|v| Num::C(v.re, v.im)).collect(),
    }
}

pub(crate) fn num_to_f64(value: Num) -> f64 {
    match value {
        Num::I(value) => value as f64,
        Num::U(value) => value as f64,
        Num::F(value) => value,
        Num::C(re, _) => re,
    }
}

pub(crate) fn num_to_i128(value: Num) -> i128 {
    match value {
        Num::I(value) => value,
        Num::U(value) => value as i128,
        Num::F(value) => value.trunc() as i128,
        Num::C(re, _) => re.trunc() as i128,
    }
}

pub(crate) fn num_to_u128(value: Num) -> u128 {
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

pub(crate) fn nums_to_storage(values: &[Num], dtype: DType) -> NdArrayStorage {
    let int_value = |value: Num| num_to_i128(value) as u128;
    match dtype {
        DType::Bool => NdArrayStorage::Bool(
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
        DType::Int8 => NdArrayStorage::I8(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 8) as i8)
                .collect(),
        ),
        DType::Int16 => NdArrayStorage::I16(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 16) as i16)
                .collect(),
        ),
        DType::Int32 => NdArrayStorage::I32(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 32) as i32)
                .collect(),
        ),
        DType::Int64 => NdArrayStorage::I64(
            values
                .iter()
                .map(|value| wrap_signed(int_value(*value), 64) as i64)
                .collect(),
        ),
        DType::Uint8 => NdArrayStorage::U8(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 8) as u8)
                .collect(),
        ),
        DType::Uint16 => NdArrayStorage::U16(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 16) as u16)
                .collect(),
        ),
        DType::Uint32 => NdArrayStorage::U32(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 32) as u32)
                .collect(),
        ),
        DType::Uint64 => NdArrayStorage::U64(
            values
                .iter()
                .map(|value| wrap_unsigned(num_to_u128(*value), 64) as u64)
                .collect(),
        ),
        DType::Float32 => NdArrayStorage::F32(
            values
                .iter()
                .map(|value| num_to_f64(*value) as f32)
                .collect(),
        ),
        DType::Float64 => NdArrayStorage::F64(values.iter().map(|value| num_to_f64(*value)).collect()),
        DType::Complex64 => NdArrayStorage::C64(
            values
                .iter()
                .map(|value| match value {
                    Num::C(re, im) => Complex32::new(*re as f32, *im as f32),
                    other => Complex32::new(num_to_f64(*other) as f32, 0.0),
                })
                .collect(),
        ),
        DType::Complex128 => NdArrayStorage::C128(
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

fn cast_storage(storage: &NdArrayStorage, dtype: DType) -> NdArrayStorage {
    if storage.dtype() == dtype {
        return storage.clone();
    }
    match (storage, dtype) {
        (NdArrayStorage::F32(v), DType::Float64) => {
            NdArrayStorage::F64(v.iter().map(|&x| f64::from(x)).collect())
        }
        (NdArrayStorage::F64(v), DType::Float32) => {
            NdArrayStorage::F32(v.iter().map(|&x| x as f32).collect())
        }
        (NdArrayStorage::I32(v), DType::Int64) => {
            NdArrayStorage::I64(v.iter().map(|&x| i64::from(x)).collect())
        }
        (NdArrayStorage::I64(v), DType::Int32) => {
            NdArrayStorage::I32(v.iter().map(|&x| x as i32).collect())
        }
        (NdArrayStorage::I32(v), DType::Float64) => {
            NdArrayStorage::F64(v.iter().map(|&x| f64::from(x)).collect())
        }
        (NdArrayStorage::I32(v), DType::Float32) => {
            NdArrayStorage::F32(v.iter().map(|&x| x as f32).collect())
        }
        (NdArrayStorage::I64(v), DType::Float64) => {
            NdArrayStorage::F64(v.iter().map(|&x| x as f64).collect())
        }
        (NdArrayStorage::I64(v), DType::Float32) => {
            NdArrayStorage::F32(v.iter().map(|&x| (x as f64) as f32).collect())
        }
        (NdArrayStorage::Bool(v), DType::Float64) => {
            NdArrayStorage::F64(v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect())
        }
        (NdArrayStorage::Bool(v), DType::Float32) => {
            NdArrayStorage::F32(v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect())
        }
        (NdArrayStorage::Bool(v), DType::Int64) => {
            NdArrayStorage::I64(v.iter().map(|&b| i64::from(b)).collect())
        }
        (NdArrayStorage::Bool(v), DType::Int32) => {
            NdArrayStorage::I32(v.iter().map(|&b| i32::from(b)).collect())
        }
        (NdArrayStorage::F64(v), DType::Bool) => {
            NdArrayStorage::Bool(v.iter().map(|&x| x != 0.0).collect())
        }
        (NdArrayStorage::F32(v), DType::Bool) => {
            NdArrayStorage::Bool(v.iter().map(|&x| x != 0.0).collect())
        }
        (NdArrayStorage::I64(v), DType::Bool) => {
            NdArrayStorage::Bool(v.iter().map(|&x| x != 0).collect())
        }
        (NdArrayStorage::I32(v), DType::Bool) => {
            NdArrayStorage::Bool(v.iter().map(|&x| x != 0).collect())
        }
        (NdArrayStorage::F64(v), DType::Complex128) => {
            NdArrayStorage::C128(v.iter().map(|&x| Complex64::new(x, 0.0)).collect())
        }
        (NdArrayStorage::F32(v), DType::Complex64) => {
            NdArrayStorage::C64(v.iter().map(|&x| Complex32::new(x, 0.0)).collect())
        }
        (NdArrayStorage::C64(v), DType::Complex128) => NdArrayStorage::C128(
            v.iter()
                .map(|&z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                .collect(),
        ),
        (NdArrayStorage::C128(v), DType::Complex64) => NdArrayStorage::C64(
            v.iter()
                .map(|&z| Complex32::new(z.re as f32, z.im as f32))
                .collect(),
        ),
        _ => nums_to_storage(&storage_to_nums(storage), dtype),
    }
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
    matches!(
        dtype,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
    )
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
pub fn numpy_promote(left: DType, right: DType) -> Result<DType, NdArrayValueError> {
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
    Err(NdArrayValueError::Message(format!(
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

fn promote_int_with_float(integer: DType, float: DType) -> Result<DType, NdArrayValueError> {
    if float == DType::Float64 {
        return Ok(DType::Float64);
    }
    // NumPy keeps float32 only when the integer precision fits its mantissa.
    Ok(match int_bits(integer) {
        8 | 16 => DType::Float32,
        _ => DType::Float64,
    })
}

fn promote_real_with_complex(real: DType, complex: DType) -> Result<DType, NdArrayValueError> {
    Ok(if complex == DType::Complex128 || real == DType::Float64 {
        DType::Complex128
    } else {
        DType::Complex64
    })
}

/// Source `np.result_type` over the supported dtype set.
pub fn numpy_result_type(dtypes: &[DType]) -> Result<DType, NdArrayValueError> {
    let mut iter = dtypes.iter();
    let Some(first) = iter.next() else {
        return Err(NdArrayValueError::Message(
            "at least one dtype is required".to_owned(),
        ));
    };
    let mut result = *first;
    for dtype in iter {
        result = numpy_promote(result, *dtype)?;
    }
    Ok(result)
}

impl NdArrayValue {
    /// Source `np.reshape`, including one `-1` inference.
    pub fn reshape(&self, shape: &[isize]) -> Result<Self, NdArrayValueError> {
        let size = self.size();
        let mut target = Vec::with_capacity(shape.len());
        let mut inferred: Option<usize> = None;
        let mut known: usize = 1;
        for (index, dim) in shape.iter().enumerate() {
            if *dim == -1 {
                if inferred.is_some() {
                    return Err(NdArrayValueError::Message(
                        "can only specify one unknown dimension".to_owned(),
                    ));
                }
                inferred = Some(index);
                target.push(0);
            } else if *dim < 0 {
                return Err(NdArrayValueError::Message(format!(
                    "negative dimensions are not allowed: {shape:?}"
                )));
            } else {
                known = known.saturating_mul(*dim as usize);
                target.push(*dim as usize);
            }
        }
        if let Some(index) = inferred {
            if known == 0 || !size.is_multiple_of(known) {
                return Err(NdArrayValueError::ShapeSizeMismatch {
                    size,
                    shape: target.clone(),
                });
            }
            target[index] = size / known;
        } else if known != size {
            return Err(NdArrayValueError::ShapeSizeMismatch {
                size,
                shape: target,
            });
        }
        let dtype = self.dtype();
        let array = self
            .as_ndarray()
            .to_shape(IxDyn(&target))
            .map_err(|_| NdArrayValueError::ShapeSizeMismatch {
                size,
                shape: target.clone(),
            })?
            .to_owned();
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Source `np.transpose` with the default reversed permutation.
    pub fn transpose(&self, permutation: Option<&[usize]>) -> Result<Self, NdArrayValueError> {
        let ndim = self.ndim();
        let permutation: Vec<usize> = match permutation {
            None => (0..ndim).rev().collect(),
            Some(values) => values.to_vec(),
        };
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        if sorted != (0..ndim).collect::<Vec<_>>() {
            return Err(NdArrayValueError::InvalidPermutation(permutation));
        }
        let dtype = self.dtype();
        let array = self
            .as_ndarray()
            .permuted_axes(IxDyn(&permutation))
            .to_owned();
        Ok(Self::from_ndarray(array, dtype))
    }
}
impl NdArrayStorage {
    /// Only valid for `NdArrayStorage::Bool`; used by the bool kernels.
    fn bools(&self) -> &[bool] {
        match self {
            NdArrayStorage::Bool(values) => values,
            other => unreachable!("expected bool storage, found {}", other.dtype()),
        }
    }
}


/// XLA's integer `pow`: the exponent is taken modulo 64 and the magnitude is raised with
/// wrapping arithmetic, with the sign following the (masked) exponent's parity. `0 ** 0` is 1
/// and other zero bases stay 0 — this matches the values Python JAX produces for `jnp.power`
/// on integer dtypes (including negative exponents, which are not errors there).
fn xla_int_power(base: i128, exponent: i128) -> i128 {
    if base == 0 {
        return if exponent == 0 { 1 } else { 0 };
    }
    let power = (exponent as u128) & 63;
    let magnitude = base.unsigned_abs();
    let mut result: u128 = 1;
    for _ in 0..power {
        result = result.wrapping_mul(magnitude);
    }
    if base < 0 && (power & 1) == 1 {
        -(result as i128)
    } else {
        result as i128
    }
}

/// Binary operations implemented by the host-array layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinOp {
    Add,
    Subtract,
    Multiply,
    TrueDivide,
    FloorDivide,
    Remainder,
    Power,
    Maximum,
    Minimum,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    LogicalAnd,
    LogicalOr,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

impl BinOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::TrueDivide => "true_divide",
            Self::FloorDivide => "floor_divide",
            Self::Remainder => "remainder",
            Self::Power => "power",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::BitwiseAnd => "bitwise_and",
            Self::BitwiseOr => "bitwise_or",
            Self::BitwiseXor => "bitwise_xor",
            Self::LogicalAnd => "logical_and",
            Self::LogicalOr => "logical_or",
            Self::Equal => "equal",
            Self::NotEqual => "not_equal",
            Self::Less => "less",
            Self::LessEqual => "less_equal",
            Self::Greater => "greater",
            Self::GreaterEqual => "greater_equal",
        }
    }

    fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Equal
                | Self::NotEqual
                | Self::Less
                | Self::LessEqual
                | Self::Greater
                | Self::GreaterEqual
        )
    }

    fn is_logical(self) -> bool {
        matches!(self, Self::LogicalAnd | Self::LogicalOr)
    }

    fn is_bitwise(self) -> bool {
        matches!(self, Self::BitwiseAnd | Self::BitwiseOr | Self::BitwiseXor)
    }
}

/// Unary operations implemented by the host-array layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnOp {
    Negative,
    Abs,
    Sign,
    Square,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Floor,
    Ceil,
    IsFinite,
    IsInf,
    IsNan,
    LogicalNot,
    BitwiseNot,
    Conjugate,
    Reciprocal,
}

impl UnOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Negative => "negative",
            Self::Abs => "absolute",
            Self::Sign => "sign",
            Self::Square => "square",
            Self::Sqrt => "sqrt",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::IsFinite => "isfinite",
            Self::IsInf => "isinf",
            Self::IsNan => "isnan",
            Self::LogicalNot => "logical_not",
            Self::BitwiseNot => "invert",
            Self::Conjugate => "conjugate",
            Self::Reciprocal => "reciprocal",
        }
    }

    fn is_float_math(self) -> bool {
        matches!(
            self,
            Self::Sqrt
                | Self::Exp
                | Self::Log
                | Self::Sin
                | Self::Cos
                | Self::Tan
                | Self::Floor
                | Self::Ceil
                | Self::Reciprocal
        )
    }
}

fn bool_value(value: Num) -> bool {
    match value {
        Num::I(inner) => inner != 0,
        Num::U(inner) => inner != 0,
        Num::F(inner) => inner != 0.0,
        Num::C(re, im) => re != 0.0 || im != 0.0,
    }
}

fn py_floor_div(left: i128, right: i128) -> i128 {
    let quotient = left / right;
    let remainder = left % right;
    if remainder != 0 && ((remainder < 0) != (right < 0)) {
        quotient - 1
    } else {
        quotient
    }
}

fn py_remainder(left: i128, right: i128) -> i128 {
    left - right * py_floor_div(left, right)
}


fn bits_to_int(bits: &NdArrayStorage) -> Vec<u128> {
    match bits {
        NdArrayStorage::Bool(values) => values.iter().map(|v| u128::from(u8::from(*v))).collect(),
        NdArrayStorage::I8(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::I16(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::I32(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::I64(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::U8(values) => values.iter().map(|v| u128::from(*v)).collect(),
        NdArrayStorage::U16(values) => values.iter().map(|v| u128::from(*v)).collect(),
        NdArrayStorage::U32(values) => values.iter().map(|v| u128::from(*v)).collect(),
        NdArrayStorage::U64(values) => values.iter().map(|v| u128::from(*v)).collect(),
        other => unreachable!("expected integer storage, found {}", other.dtype()),
    }
}


fn binary_ints(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<NdArrayStorage, NdArrayValueError> {
    if let (NdArrayStorage::I64(lv), NdArrayStorage::I64(rv)) = (left, right)
        && dtype == DType::Int64
    {
        let mut out = Vec::with_capacity(lv.len());
        for (&a, &b) in lv.iter().zip(rv.iter()) {
            let v = match operation {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Subtract => a.wrapping_sub(b),
                BinOp::Multiply => a.wrapping_mul(b),
                BinOp::Maximum => a.max(b),
                BinOp::Minimum => a.min(b),
                BinOp::BitwiseAnd => a & b,
                BinOp::BitwiseOr => a | b,
                BinOp::BitwiseXor => a ^ b,
                // XLA: integer division by zero is all-ones, floored one further -> -2.
                BinOp::FloorDivide => {
                    if b == 0 {
                        b.wrapping_sub(2)
                    } else {
                        let q = a.wrapping_div(b);
                        let r = a.wrapping_rem(b);
                        if r != 0 && ((r < 0) != (b < 0)) {
                            q.wrapping_sub(1)
                        } else {
                            q
                        }
                    }
                }
                // XLA: remainder with a zero divisor is zero.
                BinOp::Remainder => {
                    if b == 0 {
                        b
                    } else {
                        let r = a.wrapping_rem(b);
                        if r != 0 && ((r < 0) != (b < 0)) {
                            r.wrapping_add(b)
                        } else {
                            r
                        }
                    }
                }
                BinOp::Power => xla_int_power(a as i128, b as i128) as i64,
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype,
                    });
                }
            };
            out.push(v);
        }
        return Ok(NdArrayStorage::I64(out));
    }
    if let (NdArrayStorage::I32(lv), NdArrayStorage::I32(rv)) = (left, right)
        && dtype == DType::Int32
    {
        let mut out = Vec::with_capacity(lv.len());
        for (&a, &b) in lv.iter().zip(rv.iter()) {
            let v = match operation {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Subtract => a.wrapping_sub(b),
                BinOp::Multiply => a.wrapping_mul(b),
                BinOp::Maximum => a.max(b),
                BinOp::Minimum => a.min(b),
                BinOp::BitwiseAnd => a & b,
                BinOp::BitwiseOr => a | b,
                BinOp::BitwiseXor => a ^ b,
                // XLA: integer division by zero is all-ones, floored one further -> -2.
                BinOp::FloorDivide => {
                    if b == 0 {
                        b.wrapping_sub(2)
                    } else {
                        let q = a.wrapping_div(b);
                        let r = a.wrapping_rem(b);
                        if r != 0 && ((r < 0) != (b < 0)) {
                            q.wrapping_sub(1)
                        } else {
                            q
                        }
                    }
                }
                // XLA: remainder with a zero divisor is zero.
                BinOp::Remainder => {
                    if b == 0 {
                        b
                    } else {
                        let r = a.wrapping_rem(b);
                        if r != 0 && ((r < 0) != (b < 0)) {
                            r.wrapping_add(b)
                        } else {
                            r
                        }
                    }
                }
                BinOp::Power => xla_int_power(a as i128, b as i128) as i32,
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype,
                    });
                }
            };
            out.push(v);
        }
        return Ok(NdArrayStorage::I32(out));
    }
    let left_values = bits_to_int(left);
    let right_values = bits_to_int(right);
    let signed = is_signed_dtype(dtype);
    let bits = int_bits(dtype);
    let modulus = 1u128 << bits;
    let mut results: Vec<u128> = Vec::with_capacity(left_values.len());
    for (left, right) in left_values.iter().zip(right_values.iter()) {
        let left_signed = *left as i128;
        let right_signed = *right as i128;
        let value = match operation {
            BinOp::Add => left.wrapping_add(*right),
            BinOp::Subtract => left.wrapping_sub(*right),
            BinOp::Multiply => left.wrapping_mul(*right),
            BinOp::Maximum => {
                if signed {
                    if left_signed >= right_signed {
                        *left
                    } else {
                        *right
                    }
                } else if left >= right {
                    *left
                } else {
                    *right
                }
            }
            BinOp::Minimum => {
                if signed {
                    if left_signed <= right_signed {
                        *left
                    } else {
                        *right
                    }
                } else if left <= right {
                    *left
                } else {
                    *right
                }
            }
            BinOp::BitwiseAnd => left & right,
            BinOp::BitwiseOr => left | right,
            BinOp::BitwiseXor => left ^ right,
            BinOp::FloorDivide => {
                if *right == 0 {
                    // XLA defines integer division by zero as all-ones (-1) and floors it one
                    // further, so `jnp.floor_divide(x, 0)` is -2 for signed and max-1 for unsigned.
                    modulus.wrapping_sub(2)
                } else if signed {
                    py_floor_div(left_signed, right_signed) as u128
                } else {
                    left / right
                }
            }
            BinOp::Remainder => {
                if *right == 0 {
                    // XLA's remainder with a zero divisor is zero (`jnp.remainder(x, 0)`).
                    0
                } else if signed {
                    py_remainder(left_signed, right_signed) as u128
                } else {
                    left % right
                }
            }
            BinOp::Power => xla_int_power(*left as i128, *right as i128) as u128,
            other => {
                return Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                });
            }
        };
        results.push(value % modulus);
    }
    Ok(if signed {
        let half = 1u128 << (bits - 1);
        let values: Vec<Num> = results
            .into_iter()
            .map(|value| {
                if value >= half {
                    Num::I(value as i128 - modulus as i128)
                } else {
                    Num::I(value as i128)
                }
            })
            .collect();
        nums_to_storage(&values, dtype)
    } else {
        let values: Vec<Num> = results.into_iter().map(Num::U).collect();
        nums_to_storage(&values, dtype)
    })
}

fn binary_floats(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<NdArrayStorage, NdArrayValueError> {
    if dtype == DType::Float64
        && let (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) = (left, right)
    {
        let mut out = Vec::with_capacity(lv.len());
        match operation {
            BinOp::Add => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a + b)),
            BinOp::Subtract => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a - b)),
            BinOp::Multiply => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a * b)),
            BinOp::TrueDivide => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a / b)),
            BinOp::FloorDivide => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| (a / b).floor())),
            BinOp::Remainder => out.extend(
                lv.iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| numpy_float_remainder(a, b)),
            ),
            BinOp::Power => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a.powf(b))),
            BinOp::Maximum => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.max(b)
                }
            })),
            BinOp::Minimum => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.min(b)
                }
            })),
            other => {
                return Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                });
            }
        }
        return Ok(NdArrayStorage::F64(out));
    }
    if dtype == DType::Float32
        && let (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) = (left, right)
    {
        let mut out = Vec::with_capacity(lv.len());
        match operation {
            BinOp::Add => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a + b)),
            BinOp::Subtract => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a - b)),
            BinOp::Multiply => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a * b)),
            BinOp::TrueDivide => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| a / b)),
            BinOp::FloorDivide => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| (a / b).floor())),
            BinOp::Remainder => out.extend(
                lv.iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| numpy_float_remainder(f64::from(a), f64::from(b)) as f32),
            ),
            BinOp::Power => out.extend(
                lv.iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| f64::from(a).powf(f64::from(b)) as f32),
            ),
            BinOp::Maximum => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| {
                if a.is_nan() || b.is_nan() {
                    f32::NAN
                } else {
                    a.max(b)
                }
            })),
            BinOp::Minimum => out.extend(lv.iter().zip(rv.iter()).map(|(&a, &b)| {
                if a.is_nan() || b.is_nan() {
                    f32::NAN
                } else {
                    a.min(b)
                }
            })),
            other => {
                return Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                });
            }
        }
        return Ok(NdArrayStorage::F32(out));
    }
    let left_values = float_values(left);
    let right_values = float_values(right);
    let mut out = Vec::with_capacity(left_values.len());
    for (left, right) in left_values.iter().zip(right_values.iter()) {
        out.push(match operation {
            BinOp::Add => left + right,
            BinOp::Subtract => left - right,
            BinOp::Multiply => left * right,
            BinOp::TrueDivide => left / right,
            BinOp::FloorDivide => (left / right).floor(),
            BinOp::Remainder => numpy_float_remainder(*left, *right),
            BinOp::Power => left.powf(*right),
            BinOp::Maximum => {
                if left.is_nan() || right.is_nan() {
                    f64::NAN
                } else {
                    left.max(*right)
                }
            }
            BinOp::Minimum => {
                if left.is_nan() || right.is_nan() {
                    f64::NAN
                } else {
                    left.min(*right)
                }
            }
            other => {
                return Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                });
            }
        });
    }
    Ok(if dtype == DType::Float32 {
        NdArrayStorage::F32(out.into_iter().map(|value| value as f32).collect())
    } else {
        NdArrayStorage::F64(out)
    })
}

fn float_values(storage: &NdArrayStorage) -> Vec<f64> {
    match storage {
        NdArrayStorage::F32(values) => values.iter().map(|value| f64::from(*value)).collect(),
        NdArrayStorage::F64(values) => values.clone(),
        other => unreachable!("expected float storage, found {}", other.dtype()),
    }
}

fn numpy_float_remainder(left: f64, right: f64) -> f64 {
    if right == 0.0 {
        return f64::NAN;
    }
    left - right * (left / right).floor()
}

fn complex_values(storage: &NdArrayStorage) -> Vec<Complex64> {
    match storage {
        NdArrayStorage::C64(values) => values
            .iter()
            .map(|value| Complex64::new(f64::from(value.re), f64::from(value.im)))
            .collect(),
        NdArrayStorage::C128(values) => values.clone(),
        other => unreachable!("expected complex storage, found {}", other.dtype()),
    }
}

fn complex_mul_f32(a: Complex32, b: Complex32) -> Complex32 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        Complex32::new(
            a.re.mul_add(b.re, -(a.im * b.im)),
            a.re.mul_add(b.im, a.im * b.re),
        )
    } else {
        a * b
    }
}

fn complex_mul_f64(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        Complex64::new(
            a.re.mul_add(b.re, -(a.im * b.im)),
            a.re.mul_add(b.im, a.im * b.re),
        )
    } else {
        a * b
    }
}

fn complex_div_f32(a: Complex32, b: Complex32) -> Complex32 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        if b.re.abs() >= b.im.abs() {
            if b.re != 0.0 {
                let r = b.im / b.re;
                let d = b.re + b.im * r;
                if d.is_finite() && d != 0.0 {
                    return Complex32::new((a.re + a.im * r) / d, (a.im - a.re * r) / d);
                }
            }
        } else {
            let r = b.re / b.im;
            let d = b.im + b.re * r;
            if d.is_finite() && d != 0.0 {
                return Complex32::new((a.re * r + a.im) / d, (a.im * r - a.re) / d);
            }
        }
    }
    a / b
}

fn complex_div_f64(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        if b.re.abs() >= b.im.abs() {
            if b.re != 0.0 {
                let r = b.im / b.re;
                let d = b.re + b.im * r;
                if d.is_finite() && d != 0.0 {
                    return Complex64::new((a.re + a.im * r) / d, (a.im - a.re * r) / d);
                }
            }
        } else {
            let r = b.re / b.im;
            let d = b.im + b.re * r;
            if d.is_finite() && d != 0.0 {
                return Complex64::new((a.re * r + a.im) / d, (a.im * r - a.re) / d);
            }
        }
    }
    a / b
}

fn binary_complex(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<NdArrayStorage, NdArrayValueError> {
    if dtype == DType::Complex64
        && let (NdArrayStorage::C64(left_values), NdArrayStorage::C64(right_values)) = (left, right)
    {
        let mut out = Vec::with_capacity(left_values.len());
        for (&left, &right) in left_values.iter().zip(right_values.iter()) {
            out.push(match operation {
                BinOp::Add => left + right,
                BinOp::Subtract => left - right,
                BinOp::Multiply => complex_mul_f32(left, right),
                BinOp::TrueDivide => complex_div_f32(left, right),
                BinOp::Power => left.powc(right),
                BinOp::Maximum => {
                    if if left.re == right.re {
                        left.im > right.im
                    } else {
                        left.re > right.re
                    } {
                        left
                    } else {
                        right
                    }
                }
                BinOp::Minimum => {
                    if if left.re == right.re {
                        left.im < right.im
                    } else {
                        left.re < right.re
                    } {
                        left
                    } else {
                        right
                    }
                }
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype,
                    });
                }
            });
        }
        return Ok(NdArrayStorage::C64(out));
    }
    if dtype == DType::Complex128
        && let (NdArrayStorage::C128(left_values), NdArrayStorage::C128(right_values)) = (left, right)
    {
        let mut out = Vec::with_capacity(left_values.len());
        for (&left, &right) in left_values.iter().zip(right_values.iter()) {
            out.push(match operation {
                BinOp::Add => left + right,
                BinOp::Subtract => left - right,
                BinOp::Multiply => complex_mul_f64(left, right),
                BinOp::TrueDivide => complex_div_f64(left, right),
                BinOp::Power => left.powc(right),
                BinOp::Maximum => {
                    if if left.re == right.re {
                        left.im > right.im
                    } else {
                        left.re > right.re
                    } {
                        left
                    } else {
                        right
                    }
                }
                BinOp::Minimum => {
                    if if left.re == right.re {
                        left.im < right.im
                    } else {
                        left.re < right.re
                    } {
                        left
                    } else {
                        right
                    }
                }
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype,
                    });
                }
            });
        }
        return Ok(NdArrayStorage::C128(out));
    }
    let left_values = complex_values(left);
    let right_values = complex_values(right);
    let mut out = Vec::with_capacity(left_values.len());
    for (&left, &right) in left_values.iter().zip(right_values.iter()) {
        out.push(match operation {
            BinOp::Add => left + right,
            BinOp::Subtract => left - right,
            BinOp::Multiply => complex_mul_f64(left, right),
            BinOp::TrueDivide => complex_div_f64(left, right),
            BinOp::Power => left.powc(right),
            BinOp::Maximum => {
                if if left.re == right.re {
                    left.im > right.im
                } else {
                    left.re > right.re
                } {
                    left
                } else {
                    right
                }
            }
            BinOp::Minimum => {
                if if left.re == right.re {
                    left.im < right.im
                } else {
                    left.re < right.re
                } {
                    left
                } else {
                    right
                }
            }
            other => {
                return Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                });
            }
        });
    }
    Ok(if dtype == DType::Complex64 {
        NdArrayStorage::C64(
            out.into_iter()
                .map(|value| Complex32::new(value.re as f32, value.im as f32))
                .collect(),
        )
    } else {
        NdArrayStorage::C128(out)
    })
}

fn compare_storage(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<Vec<bool>, NdArrayValueError> {
    match (left, right) {
        (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::I64(lv), NdArrayStorage::I64(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::I32(lv), NdArrayStorage::I32(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::Bool(lv), NdArrayStorage::Bool(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| !a && b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a && !b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::C64(lv), NdArrayStorage::C64(rv)) => {
            return Ok(lv
                .iter()
                .zip(rv.iter())
                .map(|(&a, &b)| match operation {
                    BinOp::Equal => a.re == b.re && a.im == b.im,
                    BinOp::NotEqual => a.re != b.re || a.im != b.im,
                    BinOp::Less => if a.re == b.re { a.im < b.im } else { a.re < b.re },
                    BinOp::LessEqual => if a.re == b.re { a.im <= b.im } else { a.re <= b.re },
                    BinOp::Greater => if a.re == b.re { a.im > b.im } else { a.re > b.re },
                    BinOp::GreaterEqual => if a.re == b.re { a.im >= b.im } else { a.re >= b.re },
                    _ => unreachable!(),
                })
                .collect());
        }
        (NdArrayStorage::C128(lv), NdArrayStorage::C128(rv)) => {
            return Ok(lv
                .iter()
                .zip(rv.iter())
                .map(|(&a, &b)| match operation {
                    BinOp::Equal => a.re == b.re && a.im == b.im,
                    BinOp::NotEqual => a.re != b.re || a.im != b.im,
                    BinOp::Less => if a.re == b.re { a.im < b.im } else { a.re < b.re },
                    BinOp::LessEqual => if a.re == b.re { a.im <= b.im } else { a.re <= b.re },
                    BinOp::Greater => if a.re == b.re { a.im > b.im } else { a.re > b.re },
                    BinOp::GreaterEqual => if a.re == b.re { a.im >= b.im } else { a.re >= b.re },
                    _ => unreachable!(),
                })
                .collect());
        }
        _ => {}
    }
    let same = |left: f64, right: f64| match operation {
        BinOp::Equal => left == right,
        BinOp::NotEqual => left != right,
        BinOp::Less => left < right,
        BinOp::LessEqual => left <= right,
        BinOp::Greater => left > right,
        BinOp::GreaterEqual => left >= right,
        _ => unreachable!(),
    };
    if is_complex_dtype(dtype) {
        let left_values = complex_values(left);
        let right_values = complex_values(right);
        return Ok(left_values
            .iter()
            .zip(right_values.iter())
            .map(|(a, b)| match operation {
                BinOp::Equal => a.re == b.re && a.im == b.im,
                BinOp::NotEqual => a.re != b.re || a.im != b.im,
                BinOp::Less => if a.re == b.re { a.im < b.im } else { a.re < b.re },
                BinOp::LessEqual => if a.re == b.re { a.im <= b.im } else { a.re <= b.re },
                BinOp::Greater => if a.re == b.re { a.im > b.im } else { a.re > b.re },
                BinOp::GreaterEqual => if a.re == b.re { a.im >= b.im } else { a.re >= b.re },
                _ => unreachable!(),
            })
            .collect());
    }
    if is_float_dtype(dtype) {
        let left_values = float_values(left);
        let right_values = float_values(right);
        return Ok(left_values
            .iter()
            .zip(right_values.iter())
            .map(|(left, right)| same(*left, *right))
            .collect());
    }
    let left_values = bits_to_int(left);
    let right_values = bits_to_int(right);
    let signed = is_signed_dtype(dtype);
    Ok(left_values
        .iter()
        .zip(right_values.iter())
        .map(|(left, right)| {
            let ordering = if signed {
                (*left as i128).cmp(&(*right as i128))
            } else {
                left.cmp(right)
            };
            match operation {
                BinOp::Equal => ordering.is_eq(),
                BinOp::NotEqual => ordering.is_ne(),
                BinOp::Less => ordering.is_lt(),
                BinOp::LessEqual => ordering.is_le(),
                BinOp::Greater => ordering.is_gt(),
                BinOp::GreaterEqual => ordering.is_ge(),
                _ => unreachable!(),
            }
        })
        .collect())
}
impl NdArrayValue {
    /// Source ufuncs over two arrays: promote, broadcast, then apply.
    pub fn binary(&self, other: &NdArrayValue, operation: BinOp) -> Result<Self, NdArrayValueError> {
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        let left = self.broadcast_cow(&shape)?;
        let right = other.broadcast_cow(&shape)?;
        let promoted = numpy_promote(left.dtype(), right.dtype())?;
        if operation.is_logical() {
            let is_and = operation == BinOp::LogicalAnd;
            let values: Vec<bool> = match (left.storage(), right.storage()) {
                (NdArrayStorage::Bool(lv), NdArrayStorage::Bool(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { a && b } else { a || b })
                    .collect(),
                (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0.0) && (b != 0.0) } else { (a != 0.0) || (b != 0.0) })
                    .collect(),
                (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0.0) && (b != 0.0) } else { (a != 0.0) || (b != 0.0) })
                    .collect(),
                (NdArrayStorage::I64(lv), NdArrayStorage::I64(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0) && (b != 0) } else { (a != 0) || (b != 0) })
                    .collect(),
                (NdArrayStorage::I32(lv), NdArrayStorage::I32(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0) && (b != 0) } else { (a != 0) || (b != 0) })
                    .collect(),
                _ => {
                    let left_values = storage_to_nums(left.storage());
                    let right_values = storage_to_nums(right.storage());
                    left_values
                        .iter()
                        .zip(right_values.iter())
                        .map(|(left, right)| {
                            if is_and {
                                bool_value(*left) && bool_value(*right)
                            } else {
                                bool_value(*left) || bool_value(*right)
                            }
                        })
                        .collect()
                }
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if operation.is_comparison() {
            let left = left.cast_cow(promoted)?;
            let right = right.cast_cow(promoted)?;
            let values = compare_storage(left.storage(), right.storage(), operation, promoted)?;
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if promoted == DType::Bool {
            let left_values = left.storage.bools();
            let right_values = right.storage.bools();
            let values: Vec<bool> = match operation {
                BinOp::Add | BinOp::LogicalOr | BinOp::BitwiseOr | BinOp::Maximum => left_values
                    .iter()
                    .zip(right_values.iter())
                    .map(|(a, b)| *a || *b)
                    .collect(),
                BinOp::Multiply | BinOp::LogicalAnd | BinOp::BitwiseAnd | BinOp::Minimum => {
                    left_values
                        .iter()
                        .zip(right_values.iter())
                        .map(|(a, b)| *a && *b)
                        .collect()
                }
                BinOp::BitwiseXor => left_values
                    .iter()
                    .zip(right_values.iter())
                    .map(|(a, b)| *a ^ *b)
                    .collect(),
                BinOp::Subtract => {
                    return Err(NdArrayValueError::Message(
                        "numpy boolean subtract, the `-` operator, is not supported, use the \
                         bitwise_xor, the `^` operator, or the logical_xor function instead."
                            .to_owned(),
                    ));
                }
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype: DType::Bool,
                    });
                }
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if operation.is_bitwise() && !is_integer_dtype(promoted) {
            return Err(NdArrayValueError::Message(format!(
                "ufunc '{}' not supported for the input types",
                operation.name()
            )));
        }
        if operation == BinOp::TrueDivide {
            let target = if is_complex_dtype(promoted) {
                promoted
            } else {
                DType::Float64
            };
            let left = left.cast_cow(target)?;
            let right = right.cast_cow(target)?;
            let storage = if is_complex_dtype(target) {
                binary_complex(left.storage(), right.storage(), operation, target)?
            } else {
                binary_floats(left.storage(), right.storage(), operation, target)?
            };
            return Self::from_parts(shape, storage);
        }
        let left = left.cast_cow(promoted)?;
        let right = right.cast_cow(promoted)?;
        let storage = if promoted == DType::Float32 || promoted == DType::Float64 {
            binary_floats(left.storage(), right.storage(), operation, promoted)?
        } else if is_complex_dtype(promoted) {
            binary_complex(left.storage(), right.storage(), operation, promoted)?
        } else {
            binary_ints(left.storage(), right.storage(), operation, promoted)?
        };
        Self::from_parts(shape, storage)
    }

    fn broadcast_cow(&self, shape: &[usize]) -> Result<Cow<'_, Self>, NdArrayValueError> {
        if self.shape == shape {
            return Ok(Cow::Borrowed(self));
        }
        let storage = broadcast_storage(&self.storage, &self.shape, shape);
        Ok(Cow::Owned(Self::from_parts(shape.to_vec(), storage)?))
    }

    fn cast_cow(&self, dtype: DType) -> Result<Cow<'_, Self>, NdArrayValueError> {
        check_supported(dtype)?;
        if dtype == self.dtype() {
            return Ok(Cow::Borrowed(self));
        }
        let out = cast_storage(&self.storage, dtype);
        Ok(Cow::Owned(Self::from_parts(self.shape.clone(), out)?))
    }

    /// Source unary ufuncs.
    pub fn unary(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        let shape = self.shape.clone();
        if operation == UnOp::LogicalNot {
            let values: Vec<bool> = match &self.storage {
                NdArrayStorage::Bool(v) => v.iter().map(|&b| !b).collect(),
                NdArrayStorage::F64(v) => v.iter().map(|&x| x == 0.0).collect(),
                NdArrayStorage::F32(v) => v.iter().map(|&x| x == 0.0).collect(),
                NdArrayStorage::I64(v) => v.iter().map(|&x| x == 0).collect(),
                NdArrayStorage::I32(v) => v.iter().map(|&x| x == 0).collect(),
                other => storage_to_nums(other)
                    .into_iter()
                    .map(|value| !bool_value(value))
                    .collect(),
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if matches!(operation, UnOp::IsFinite | UnOp::IsInf | UnOp::IsNan) {
            let values: Vec<bool> = match &self.storage {
                NdArrayStorage::F64(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|x| x.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|x| x.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|x| x.is_nan()).collect(),
                    _ => unreachable!(),
                },
                NdArrayStorage::F32(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|x| x.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|x| x.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|x| x.is_nan()).collect(),
                    _ => unreachable!(),
                },
                NdArrayStorage::C64(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|z| z.re.is_finite() && z.im.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|z| z.re.is_infinite() || z.im.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|z| z.re.is_nan() || z.im.is_nan()).collect(),
                    _ => unreachable!(),
                },
                NdArrayStorage::C128(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|z| z.re.is_finite() && z.im.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|z| z.re.is_infinite() || z.im.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|z| z.re.is_nan() || z.im.is_nan()).collect(),
                    _ => unreachable!(),
                },
                other => vec![operation == UnOp::IsFinite; other.len()],
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if dtype == DType::Bool {
            return match operation {
                UnOp::BitwiseNot => {
                    let values: Vec<bool> =
                        self.storage.bools().iter().map(|value| !*value).collect();
                    Self::from_parts(shape, NdArrayStorage::Bool(values))
                }
                UnOp::Conjugate | UnOp::Abs => Ok(self.clone()),
                UnOp::Negative => Err(NdArrayValueError::Message(
                    "numpy boolean negative, the `-` operator, is not supported, use the \
                     bitwise_xor, the `^` operator, or the logical_xor function instead."
                        .to_owned(),
                )),
                other => Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                }),
            };
        }
        if is_integer_dtype(dtype) {
            if operation.is_float_math() {
                return self.cast(DType::Float64)?.unary(operation);
            }
            return self.unary_int(operation);
        }
        if is_float_dtype(dtype) {
            return self.unary_float(operation);
        }
        if is_complex_dtype(dtype) {
            return self.unary_complex(operation);
        }
        Err(NdArrayValueError::UnsupportedDtype(dtype))
    }

    fn unary_int(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        match &self.storage {
            NdArrayStorage::I64(values) => {
                let out: Vec<i64> = match operation {
                    UnOp::Negative => values.iter().map(|&v| v.wrapping_neg()).collect(),
                    UnOp::Abs => values.iter().map(|&v| v.wrapping_abs()).collect(),
                    UnOp::Sign => values
                        .iter()
                        .map(|&v| if v < 0 { -1 } else if v > 0 { 1 } else { 0 })
                        .collect(),
                    UnOp::Square => values.iter().map(|&v| v.wrapping_mul(v)).collect(),
                    UnOp::BitwiseNot => values.iter().map(|&v| !v).collect(),
                    UnOp::Conjugate => values.clone(),
                    other => {
                        return Err(NdArrayValueError::UnsupportedOperation {
                            operation: other.name(),
                            dtype,
                        });
                    }
                };
                return Self::from_parts(self.shape.clone(), NdArrayStorage::I64(out));
            }
            NdArrayStorage::I32(values) => {
                let out: Vec<i32> = match operation {
                    UnOp::Negative => values.iter().map(|&v| v.wrapping_neg()).collect(),
                    UnOp::Abs => values.iter().map(|&v| v.wrapping_abs()).collect(),
                    UnOp::Sign => values
                        .iter()
                        .map(|&v| if v < 0 { -1 } else if v > 0 { 1 } else { 0 })
                        .collect(),
                    UnOp::Square => values.iter().map(|&v| v.wrapping_mul(v)).collect(),
                    UnOp::BitwiseNot => values.iter().map(|&v| !v).collect(),
                    UnOp::Conjugate => values.clone(),
                    other => {
                        return Err(NdArrayValueError::UnsupportedOperation {
                            operation: other.name(),
                            dtype,
                        });
                    }
                };
                return Self::from_parts(self.shape.clone(), NdArrayStorage::I32(out));
            }
            _ => {}
        }
        let signed = is_signed_dtype(dtype);
        let bits = int_bits(dtype);
        let modulus = 1u128 << bits;
        let values = bits_to_int(&self.storage);
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            let signed_value = value as i128;
            let result = match operation {
                UnOp::Negative => value.wrapping_neg(),
                UnOp::Abs => {
                    if signed && signed_value < 0 {
                        (signed_value.wrapping_neg() as u128) % modulus
                    } else {
                        value
                    }
                }
                UnOp::Sign => {
                    if signed {
                        match signed_value.cmp(&0) {
                            std::cmp::Ordering::Less => modulus.wrapping_sub(1),
                            std::cmp::Ordering::Equal => 0,
                            std::cmp::Ordering::Greater => 1,
                        }
                    } else if value == 0 {
                        0
                    } else {
                        1
                    }
                }
                UnOp::Square => value.wrapping_mul(value),
                UnOp::BitwiseNot => (!value) % modulus,
                UnOp::Conjugate => value,
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype,
                    });
                }
            };
            out.push(result % modulus);
        }
        let storage = if signed {
            let half = 1u128 << (bits - 1);
            let values: Vec<Num> = out
                .into_iter()
                .map(|value| {
                    if value >= half {
                        Num::I(value as i128 - modulus as i128)
                    } else {
                        Num::I(value as i128)
                    }
                })
                .collect();
            nums_to_storage(&values, dtype)
        } else {
            let values: Vec<Num> = out.into_iter().map(Num::U).collect();
            nums_to_storage(&values, dtype)
        };
        Self::from_parts(self.shape.clone(), storage)
    }

    fn unary_float(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        let storage = match &self.storage {
            NdArrayStorage::F64(values) => {
                let mut out = Vec::with_capacity(values.len());
                match operation {
                    UnOp::Negative => out.extend(values.iter().map(|&v| -v)),
                    UnOp::Abs => out.extend(values.iter().map(|&v| v.abs())),
                    UnOp::Sign => out.extend(values.iter().map(|&v| numpy_float_sign(v))),
                    UnOp::Square => out.extend(values.iter().map(|&v| v * v)),
                    UnOp::Sqrt => out.extend(values.iter().map(|&v| v.sqrt())),
                    UnOp::Exp => out.extend(values.iter().map(|&v| v.exp())),
                    UnOp::Log => out.extend(values.iter().map(|&v| v.ln())),
                    UnOp::Sin => out.extend(values.iter().map(|&v| v.sin())),
                    UnOp::Cos => out.extend(values.iter().map(|&v| v.cos())),
                    UnOp::Tan => out.extend(values.iter().map(|&v| v.tan())),
                    UnOp::Floor => out.extend(values.iter().map(|&v| v.floor())),
                    UnOp::Ceil => out.extend(values.iter().map(|&v| v.ceil())),
                    UnOp::Reciprocal => out.extend(values.iter().map(|&v| 1.0 / v)),
                    UnOp::Conjugate => out.extend_from_slice(values),
                    other => {
                        return Err(NdArrayValueError::UnsupportedOperation {
                            operation: other.name(),
                            dtype,
                        });
                    }
                }
                NdArrayStorage::F64(out)
            }
            NdArrayStorage::F32(values) => {
                let mut out = Vec::with_capacity(values.len());
                match operation {
                    UnOp::Negative => out.extend(values.iter().map(|&v| -v)),
                    UnOp::Abs => out.extend(values.iter().map(|&v| v.abs())),
                    UnOp::Sign => out.extend(values.iter().map(|&v| {
                        if v.is_nan() {
                            f32::NAN
                        } else if v > 0.0 {
                            1.0
                        } else if v < 0.0 {
                            -1.0
                        } else {
                            0.0
                        }
                    })),
                    UnOp::Square => out.extend(values.iter().map(|&v| v * v)),
                    UnOp::Sqrt => out.extend(values.iter().map(|&v| f64::from(v).sqrt() as f32)),
                    UnOp::Exp => out.extend(values.iter().map(|&v| f64::from(v).exp() as f32)),
                    UnOp::Log => out.extend(values.iter().map(|&v| f64::from(v).ln() as f32)),
                    UnOp::Sin => out.extend(values.iter().map(|&v| f64::from(v).sin() as f32)),
                    UnOp::Cos => out.extend(values.iter().map(|&v| f64::from(v).cos() as f32)),
                    UnOp::Tan => out.extend(values.iter().map(|&v| f64::from(v).tan() as f32)),
                    UnOp::Floor => out.extend(values.iter().map(|&v| v.floor())),
                    UnOp::Ceil => out.extend(values.iter().map(|&v| v.ceil())),
                    UnOp::Reciprocal => out.extend(values.iter().map(|&v| (1.0 / f64::from(v)) as f32)),
                    UnOp::Conjugate => out.extend_from_slice(values),
                    other => {
                        return Err(NdArrayValueError::UnsupportedOperation {
                            operation: other.name(),
                            dtype,
                        });
                    }
                }
                NdArrayStorage::F32(out)
            }
            other => unreachable!("expected float storage, found {}", other.dtype()),
        };
        Self::from_parts(self.shape.clone(), storage)
    }

    fn unary_complex(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        let values = complex_values(&self.storage);
        if operation == UnOp::Abs {
            let magnitudes: Vec<f64> = values.iter().map(|value| value.norm()).collect();
            let storage = if dtype == DType::Complex64 {
                NdArrayStorage::F32(magnitudes.into_iter().map(|value| value as f32).collect())
            } else {
                NdArrayStorage::F64(magnitudes)
            };
            return Self::from_parts(self.shape.clone(), storage);
        }
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            out.push(match operation {
                UnOp::Negative => -value,
                UnOp::Conjugate => value.conj(),
                UnOp::Sign => {
                    let norm = value.norm();
                    if norm == 0.0 {
                        Complex64::new(0.0, 0.0)
                    } else {
                        value / norm
                    }
                }
                UnOp::Square => value * value,
                UnOp::Sqrt => value.sqrt(),
                UnOp::Exp => value.exp(),
                UnOp::Log => value.ln(),
                UnOp::Reciprocal => Complex64::new(1.0, 0.0) / value,
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype,
                    });
                }
            });
        }
        let storage = if dtype == DType::Complex64 {
            NdArrayStorage::C64(
                out.into_iter()
                    .map(|value| Complex32::new(value.re as f32, value.im as f32))
                    .collect(),
            )
        } else {
            NdArrayStorage::C128(out)
        };
        Self::from_parts(self.shape.clone(), storage)
    }
}

fn numpy_float_sign(value: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}
/// Cumulative operation kind for [`NdArrayValue::cumulative`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CumulativeOp {
    Sum,
    Prod,
}

fn combine_nums(left: Num, right: Num, op: CumulativeOp) -> Num {
    let complex = |value: Num| -> (f64, f64) {
        match value {
            Num::C(re, im) => (re, im),
            Num::F(inner) => (inner, 0.0),
            Num::I(inner) => (inner as f64, 0.0),
            Num::U(inner) => (inner as f64, 0.0),
        }
    };
    if matches!(left, Num::C(..)) || matches!(right, Num::C(..)) {
        let (lr, li) = complex(left);
        let (rr, ri) = complex(right);
        return match op {
            CumulativeOp::Sum => Num::C(lr + rr, li + ri),
            CumulativeOp::Prod => Num::C(lr * rr - li * ri, lr * ri + li * rr),
        };
    }
    match (left, right) {
        (Num::I(lhs), Num::I(rhs)) => match op {
            CumulativeOp::Sum => Num::I(lhs + rhs),
            CumulativeOp::Prod => Num::I(lhs * rhs),
        },
        (Num::U(lhs), Num::U(rhs)) => match op {
            CumulativeOp::Sum => Num::U(lhs + rhs),
            CumulativeOp::Prod => Num::U(lhs * rhs),
        },
        (lhs, rhs) => {
            let lhs = match lhs {
                Num::F(inner) => inner,
                Num::I(inner) => inner as f64,
                Num::U(inner) => inner as f64,
                Num::C(re, _) => re,
            };
            let rhs = match rhs {
                Num::F(inner) => inner,
                Num::I(inner) => inner as f64,
                Num::U(inner) => inner as f64,
                Num::C(re, _) => re,
            };
            Num::F(match op {
                CumulativeOp::Sum => lhs + rhs,
                CumulativeOp::Prod => lhs * rhs,
            })
        }
    }
}

/// Arg-reduction kind for [`NdArrayValue::argreduce`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArgReduceOp {
    Max,
    Min,
}

fn is_nan_num(value: Num) -> bool {
    match value {
        Num::F(inner) => inner.is_nan(),
        Num::C(re, im) => re.is_nan() || im.is_nan(),
        Num::I(_) | Num::U(_) => false,
    }
}

fn compare_nums(left: Num, right: Num) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    fn float(value: Num) -> f64 {
        match value {
            Num::I(inner) => inner as f64,
            Num::U(inner) => inner as f64,
            Num::F(inner) => inner,
            Num::C(re, _) => re,
        }
    }
    let left_float = matches!(left, Num::F(_) | Num::C(..));
    let right_float = matches!(right, Num::F(_) | Num::C(..));
    let left_value = float(left);
    let right_value = float(right);
    if left_value.is_nan() || right_value.is_nan() {
        // NaN sorts above every value, and equal NaNs keep the first index.
        return match (left_value.is_nan(), right_value.is_nan()) {
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => Ordering::Equal,
        };
    }
    if left_float || right_float {
        left_value.total_cmp(&right_value)
    } else {
        match (left, right) {
            (Num::I(lhs), Num::I(rhs)) => lhs.cmp(&rhs),
            (Num::U(lhs), Num::U(rhs)) => lhs.cmp(&rhs),
            (Num::I(lhs), Num::U(rhs)) => lhs.cmp(&i128::try_from(rhs).unwrap_or(i128::MAX)),
            (Num::U(lhs), Num::I(rhs)) => i128::try_from(lhs).unwrap_or(i128::MAX).cmp(&rhs),
            _ => Ordering::Equal,
        }
    }
}

/// Reduction operations implemented by the host-array layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReduceOp {
    Sum,
    Prod,
    Max,
    Min,
    Any,
    All,
    Mean,
}

impl ReduceOp {
    fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Prod => "prod",
            Self::Max => "maximum",
            Self::Min => "minimum",
            Self::Any => "any",
            Self::All => "all",
            Self::Mean => "mean",
        }
    }
}

fn normalize_axes(axes: Option<&[isize]>, ndim: usize) -> Result<Vec<usize>, NdArrayValueError> {
    let Some(axes) = axes else {
        return Ok((0..ndim).collect());
    };
    let mut out = Vec::with_capacity(axes.len());
    for axis in axes {
        let normalized = if *axis < 0 {
            let shifted = ndim as isize + *axis;
            if shifted < 0 {
                return Err(NdArrayValueError::AxisOutOfBounds {
                    axis: axis.unsigned_abs(),
                    ndim,
                });
            }
            shifted as usize
        } else {
            *axis as usize
        };
        if normalized >= ndim && ndim != 0 {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis: normalized,
                ndim,
            });
        }
        if !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn accumulation_dtype(op: ReduceOp, dtype: DType) -> DType {
    match op {
        ReduceOp::Any | ReduceOp::All => DType::Bool,
        ReduceOp::Mean => match dtype {
            DType::Float32 => DType::Float32,
            DType::Complex64 => DType::Complex64,
            DType::Complex128 => DType::Complex128,
            _ => DType::Float64,
        },
        ReduceOp::Sum | ReduceOp::Prod => match dtype {
            DType::Bool | DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => DType::Int64,
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => DType::Uint64,
            other => other,
        },
        ReduceOp::Max | ReduceOp::Min => dtype,
    }
}

pub(crate) fn num_ordering(left: Num, right: Num, dtype: DType) -> Option<std::cmp::Ordering> {
    if is_complex_dtype(dtype) {
        let (left_re, left_im) = match left {
            Num::C(re, im) => (re, im),
            _ => unreachable!(),
        };
        let (right_re, right_im) = match right {
            Num::C(re, im) => (re, im),
            _ => unreachable!(),
        };
        return left_re
            .partial_cmp(&right_re)
            .and_then(|ordering| match ordering {
                std::cmp::Ordering::Equal => {
                    if left_im.is_nan() || right_im.is_nan() {
                        None
                    } else {
                        left_im.partial_cmp(&right_im)
                    }
                }
                other => Some(other),
            });
    }
    if is_float_dtype(dtype) {
        let left = num_to_f64(left);
        let right = num_to_f64(right);
        return left.partial_cmp(&right);
    }
    if is_signed_dtype(dtype) {
        return Some(num_to_i128(left).cmp(&num_to_i128(right)));
    }
    Some(num_to_u128(left).cmp(&num_to_u128(right)))
}

fn num_is_nan(value: Num) -> bool {
    match value {
        Num::F(inner) => inner.is_nan(),
        Num::C(re, im) => re.is_nan() || im.is_nan(),
        _ => false,
    }
}

fn num_zero(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(0.0, 0.0)
    } else if is_float_dtype(dtype) {
        Num::F(0.0)
    } else if is_signed_dtype(dtype) {
        Num::I(0)
    } else {
        Num::U(0)
    }
}

fn num_one(dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        Num::C(1.0, 0.0)
    } else if is_float_dtype(dtype) {
        Num::F(1.0)
    } else if is_signed_dtype(dtype) {
        Num::I(1)
    } else {
        Num::U(1)
    }
}

fn num_add(left: Num, right: Num, dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        let (a_re, a_im) = match left {
            Num::C(re, im) => (re, im),
            _ => (num_to_f64(left), 0.0),
        };
        let (b_re, b_im) = match right {
            Num::C(re, im) => (re, im),
            _ => (num_to_f64(right), 0.0),
        };
        return Num::C(a_re + b_re, a_im + b_im);
    }
    if is_float_dtype(dtype) {
        return Num::F(num_to_f64(left) + num_to_f64(right));
    }
    if is_signed_dtype(dtype) {
        return Num::I(num_to_i128(left).wrapping_add(num_to_i128(right)));
    }
    Num::U(num_to_u128(left).wrapping_add(num_to_u128(right)))
}

fn num_mul(left: Num, right: Num, dtype: DType) -> Num {
    if is_complex_dtype(dtype) {
        let a = complex_from_num(left);
        let b = complex_from_num(right);
        let product = a * b;
        return Num::C(product.re, product.im);
    }
    if is_float_dtype(dtype) {
        return Num::F(num_to_f64(left) * num_to_f64(right));
    }
    if is_signed_dtype(dtype) {
        return Num::I(num_to_i128(left).wrapping_mul(num_to_i128(right)));
    }
    Num::U(num_to_u128(left).wrapping_mul(num_to_u128(right)))
}

fn complex_from_num(value: Num) -> Complex64 {
    match value {
        Num::C(re, im) => Complex64::new(re, im),
        other => Complex64::new(num_to_f64(other), 0.0),
    }
}

impl NdArrayValue {
    /// Source reductions (`sum`, `prod`, `max`, `min`, `any`, `all`, `mean`).
    ///
    /// `axes == None` reduces every axis, like the source default.
    pub fn reduce(
        &self,
        op: ReduceOp,
        axes: Option<&[isize]>,
        keepdims: bool,
    ) -> Result<Self, NdArrayValueError> {
        let axes = normalize_axes(axes, self.ndim())?;
        let in_shape = self.shape.clone();
        let mut out_shape = Vec::new();
        for (dim, size) in in_shape.iter().enumerate() {
            if axes.contains(&dim) {
                if keepdims {
                    out_shape.push(1);
                }
            } else {
                out_shape.push(*size);
            }
        }
        let out_size: usize = out_shape.iter().product();
        let out_strides = row_major_strides(&out_shape);
        let dim_out_stride: Vec<usize> = {
            let mut position = 0usize;
            in_shape
                .iter()
                .enumerate()
                .map(|(dim, _size)| {
                    if axes.contains(&dim) {
                        if keepdims {
                            position += 1;
                        }
                        0
                    } else {
                        let stride = out_strides[position];
                        position += 1;
                        stride
                    }
                })
                .collect()
        };
        let output_index = |flat: usize| -> usize {
            let mut remainder = flat;
            let mut offset = 0usize;
            for dim in (0..in_shape.len()).rev() {
                let size = in_shape[dim];
                let coordinate = if size == 0 { 0 } else { remainder % size };
                remainder /= size.max(1);
                let stride = dim_out_stride[dim];
                if stride != 0 {
                    offset += coordinate * stride;
                }
            }
            offset
        };
        // Fast typed paths avoiding `Vec<Num>` allocations for hot dtypes.
        match op {
            ReduceOp::Any | ReduceOp::All => {
                let is_all = op == ReduceOp::All;
                if out_size == 0 {
                    return Self::from_parts(out_shape, NdArrayStorage::Bool(Vec::new()));
                }
                if out_size == 1 {
                    let result = match &self.storage {
                        NdArrayStorage::Bool(v) => Some(if is_all {
                            v.iter().all(|&x| x)
                        } else {
                            v.iter().any(|&x| x)
                        }),
                        NdArrayStorage::F64(v) => Some(if is_all {
                            v.iter().all(|&x| x != 0.0)
                        } else {
                            v.iter().any(|&x| x != 0.0)
                        }),
                        NdArrayStorage::F32(v) => Some(if is_all {
                            v.iter().all(|&x| x != 0.0)
                        } else {
                            v.iter().any(|&x| x != 0.0)
                        }),
                        NdArrayStorage::I64(v) => Some(if is_all {
                            v.iter().all(|&x| x != 0)
                        } else {
                            v.iter().any(|&x| x != 0)
                        }),
                        NdArrayStorage::I32(v) => Some(if is_all {
                            v.iter().all(|&x| x != 0)
                        } else {
                            v.iter().any(|&x| x != 0)
                        }),
                        _ => None,
                    };
                    if let Some(flag) = result {
                        return Self::from_parts(out_shape, NdArrayStorage::Bool(vec![flag]));
                    }
                } else {
                    let mut out = vec![is_all; out_size];
                    let handled = match &self.storage {
                        NdArrayStorage::Bool(v) => {
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                if is_all {
                                    out[slot] &= x;
                                } else {
                                    out[slot] |= x;
                                }
                            }
                            true
                        }
                        NdArrayStorage::F64(v) => {
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                let t = x != 0.0;
                                if is_all {
                                    out[slot] &= t;
                                } else {
                                    out[slot] |= t;
                                }
                            }
                            true
                        }
                        NdArrayStorage::F32(v) => {
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                let t = x != 0.0;
                                if is_all {
                                    out[slot] &= t;
                                } else {
                                    out[slot] |= t;
                                }
                            }
                            true
                        }
                        NdArrayStorage::I64(v) => {
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                let t = x != 0;
                                if is_all {
                                    out[slot] &= t;
                                } else {
                                    out[slot] |= t;
                                }
                            }
                            true
                        }
                        NdArrayStorage::I32(v) => {
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                let t = x != 0;
                                if is_all {
                                    out[slot] &= t;
                                } else {
                                    out[slot] |= t;
                                }
                            }
                            true
                        }
                        _ => false,
                    };
                    if handled {
                        return Self::from_parts(out_shape, NdArrayStorage::Bool(out));
                    }
                }
            }
            ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Mean if self.size() > 0 && out_size > 0 => {
                let fast: Option<NdArrayStorage> = if out_size == 1 {
                    match (&self.storage, op) {
                        (NdArrayStorage::F64(v), ReduceOp::Sum) => {
                            Some(NdArrayStorage::F64(vec![v.iter().copied().sum()]))
                        }
                        (NdArrayStorage::F64(v), ReduceOp::Prod) => {
                            Some(NdArrayStorage::F64(vec![v.iter().copied().product()]))
                        }
                        (NdArrayStorage::F64(v), ReduceOp::Mean) => {
                            let s: f64 = v.iter().copied().sum();
                            Some(NdArrayStorage::F64(vec![s / v.len() as f64]))
                        }
                        (NdArrayStorage::F32(v), ReduceOp::Sum) => {
                            let s: f64 = v.iter().map(|&x| f64::from(x)).sum();
                            Some(NdArrayStorage::F32(vec![s as f32]))
                        }
                        (NdArrayStorage::F32(v), ReduceOp::Prod) => {
                            let p: f64 = v.iter().map(|&x| f64::from(x)).product();
                            Some(NdArrayStorage::F32(vec![p as f32]))
                        }
                        (NdArrayStorage::F32(v), ReduceOp::Mean) => {
                            let s: f64 = v.iter().map(|&x| f64::from(x)).sum();
                            Some(NdArrayStorage::F32(vec![(s / v.len() as f64) as f32]))
                        }
                        (NdArrayStorage::I64(v), ReduceOp::Sum) => {
                            let s = v.iter().fold(0i64, |a, &b| a.wrapping_add(b));
                            Some(NdArrayStorage::I64(vec![s]))
                        }
                        (NdArrayStorage::I64(v), ReduceOp::Prod) => {
                            let p = v.iter().fold(1i64, |a, &b| a.wrapping_mul(b));
                            Some(NdArrayStorage::I64(vec![p]))
                        }
                        (NdArrayStorage::I64(v), ReduceOp::Mean) => {
                            let s: f64 = v.iter().map(|&x| x as f64).sum();
                            Some(NdArrayStorage::F64(vec![s / v.len() as f64]))
                        }
                        (NdArrayStorage::I32(v), ReduceOp::Sum) => {
                            let s = v.iter().fold(0i64, |a, &b| a.wrapping_add(i64::from(b)));
                            Some(NdArrayStorage::I64(vec![s]))
                        }
                        (NdArrayStorage::I32(v), ReduceOp::Prod) => {
                            let p = v.iter().fold(1i64, |a, &b| a.wrapping_mul(i64::from(b)));
                            Some(NdArrayStorage::I64(vec![p]))
                        }
                        (NdArrayStorage::I32(v), ReduceOp::Mean) => {
                            let s: f64 = v.iter().map(|&x| f64::from(x)).sum();
                            Some(NdArrayStorage::F64(vec![s / v.len() as f64]))
                        }
                        (NdArrayStorage::Bool(v), ReduceOp::Sum) => {
                            let s = v.iter().filter(|&&b| b).count() as i64;
                            Some(NdArrayStorage::I64(vec![s]))
                        }
                        (NdArrayStorage::Bool(v), ReduceOp::Prod) => {
                            let p = i64::from(v.iter().all(|&b| b));
                            Some(NdArrayStorage::I64(vec![p]))
                        }
                        (NdArrayStorage::Bool(v), ReduceOp::Mean) => {
                            let s = v.iter().filter(|&&b| b).count() as f64;
                            Some(NdArrayStorage::F64(vec![s / v.len() as f64]))
                        }
                        _ => None,
                    }
                } else {
                    let count_per_slot = self.size() / out_size;
                    match (&self.storage, op) {
                        (NdArrayStorage::F64(v), ReduceOp::Sum | ReduceOp::Mean) => {
                            let mut out = vec![0.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] += x;
                            }
                            if op == ReduceOp::Mean {
                                let denom = count_per_slot as f64;
                                for val in &mut out {
                                    *val /= denom;
                                }
                            }
                            Some(NdArrayStorage::F64(out))
                        }
                        (NdArrayStorage::F64(v), ReduceOp::Prod) => {
                            let mut out = vec![1.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] *= x;
                            }
                            Some(NdArrayStorage::F64(out))
                        }
                        (NdArrayStorage::F32(v), ReduceOp::Sum | ReduceOp::Mean) => {
                            let mut out = vec![0.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] += f64::from(x);
                            }
                            if op == ReduceOp::Mean {
                                let denom = count_per_slot as f64;
                                Some(NdArrayStorage::F32(
                                    out.into_iter().map(|val| (val / denom) as f32).collect(),
                                ))
                            } else {
                                Some(NdArrayStorage::F32(
                                    out.into_iter().map(|val| val as f32).collect(),
                                ))
                            }
                        }
                        (NdArrayStorage::F32(v), ReduceOp::Prod) => {
                            let mut out = vec![1.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] *= f64::from(x);
                            }
                            Some(NdArrayStorage::F32(
                                out.into_iter().map(|val| val as f32).collect(),
                            ))
                        }
                        (NdArrayStorage::I64(v), ReduceOp::Sum) => {
                            let mut out = vec![0i64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                out[slot] = out[slot].wrapping_add(x);
                            }
                            Some(NdArrayStorage::I64(out))
                        }
                        (NdArrayStorage::I64(v), ReduceOp::Prod) => {
                            let mut out = vec![1i64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                out[slot] = out[slot].wrapping_mul(x);
                            }
                            Some(NdArrayStorage::I64(out))
                        }
                        (NdArrayStorage::I64(v), ReduceOp::Mean) => {
                            let mut out = vec![0.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] += x as f64;
                            }
                            let denom = count_per_slot as f64;
                            for val in &mut out {
                                *val /= denom;
                            }
                            Some(NdArrayStorage::F64(out))
                        }
                        (NdArrayStorage::I32(v), ReduceOp::Sum) => {
                            let mut out = vec![0i64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                out[slot] = out[slot].wrapping_add(i64::from(x));
                            }
                            Some(NdArrayStorage::I64(out))
                        }
                        (NdArrayStorage::I32(v), ReduceOp::Prod) => {
                            let mut out = vec![1i64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                out[slot] = out[slot].wrapping_mul(i64::from(x));
                            }
                            Some(NdArrayStorage::I64(out))
                        }
                        (NdArrayStorage::I32(v), ReduceOp::Mean) => {
                            let mut out = vec![0.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] += f64::from(x);
                            }
                            let denom = count_per_slot as f64;
                            for val in &mut out {
                                *val /= denom;
                            }
                            Some(NdArrayStorage::F64(out))
                        }
                        (NdArrayStorage::Bool(v), ReduceOp::Sum) => {
                            let mut out = vec![0i64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                out[output_index(flat)] += i64::from(x);
                            }
                            Some(NdArrayStorage::I64(out))
                        }
                        (NdArrayStorage::Bool(v), ReduceOp::Prod) => {
                            let mut out = vec![1i64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                if !x {
                                    out[output_index(flat)] = 0;
                                }
                            }
                            Some(NdArrayStorage::I64(out))
                        }
                        (NdArrayStorage::Bool(v), ReduceOp::Mean) => {
                            let mut out = vec![0.0f64; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                if x {
                                    out[output_index(flat)] += 1.0;
                                }
                            }
                            let denom = count_per_slot as f64;
                            for val in &mut out {
                                *val /= denom;
                            }
                            Some(NdArrayStorage::F64(out))
                        }
                        _ => None,
                    }
                };
                if let Some(storage) = fast {
                    return Self::from_parts(out_shape, storage);
                }
            }
            ReduceOp::Max | ReduceOp::Min if self.size() > 0 && out_size > 0 => {
                let is_max = op == ReduceOp::Max;
                let fast: Option<NdArrayStorage> = if out_size == 1 {
                    match &self.storage {
                        NdArrayStorage::F64(v) => {
                            let mut best = v[0];
                            for &x in &v[1..] {
                                if x.is_nan()
                                    || (!best.is_nan()
                                        && if is_max { x > best } else { x < best })
                                {
                                    best = x;
                                }
                            }
                            Some(NdArrayStorage::F64(vec![best]))
                        }
                        NdArrayStorage::F32(v) => {
                            let mut best = v[0];
                            for &x in &v[1..] {
                                if x.is_nan()
                                    || (!best.is_nan()
                                        && if is_max { x > best } else { x < best })
                                {
                                    best = x;
                                }
                            }
                            Some(NdArrayStorage::F32(vec![best]))
                        }
                        NdArrayStorage::I64(v) => {
                            let best = if is_max {
                                *v.iter().max().unwrap()
                            } else {
                                *v.iter().min().unwrap()
                            };
                            Some(NdArrayStorage::I64(vec![best]))
                        }
                        NdArrayStorage::I32(v) => {
                            let best = if is_max {
                                *v.iter().max().unwrap()
                            } else {
                                *v.iter().min().unwrap()
                            };
                            Some(NdArrayStorage::I32(vec![best]))
                        }
                        NdArrayStorage::Bool(v) => {
                            let best = if is_max {
                                v.iter().any(|&b| b)
                            } else {
                                v.iter().all(|&b| b)
                            };
                            Some(NdArrayStorage::Bool(vec![best]))
                        }
                        _ => None,
                    }
                } else {
                    match &self.storage {
                        NdArrayStorage::F64(v) => {
                            let mut best: Vec<Option<f64>> = vec![None; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                best[slot] = Some(match best[slot] {
                                    None => x,
                                    Some(cur) => {
                                        if x.is_nan()
                                            || (!cur.is_nan()
                                                && if is_max { x > cur } else { x < cur })
                                        {
                                            x
                                        } else {
                                            cur
                                        }
                                    }
                                });
                            }
                            Some(NdArrayStorage::F64(
                                best.into_iter().map(Option::unwrap).collect(),
                            ))
                        }
                        NdArrayStorage::F32(v) => {
                            let mut best: Vec<Option<f32>> = vec![None; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                best[slot] = Some(match best[slot] {
                                    None => x,
                                    Some(cur) => {
                                        if x.is_nan()
                                            || (!cur.is_nan()
                                                && if is_max { x > cur } else { x < cur })
                                        {
                                            x
                                        } else {
                                            cur
                                        }
                                    }
                                });
                            }
                            Some(NdArrayStorage::F32(
                                best.into_iter().map(Option::unwrap).collect(),
                            ))
                        }
                        NdArrayStorage::I64(v) => {
                            let mut best: Vec<Option<i64>> = vec![None; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                best[slot] = Some(match best[slot] {
                                    None => x,
                                    Some(cur) => if is_max { cur.max(x) } else { cur.min(x) },
                                });
                            }
                            Some(NdArrayStorage::I64(
                                best.into_iter().map(Option::unwrap).collect(),
                            ))
                        }
                        NdArrayStorage::I32(v) => {
                            let mut best: Vec<Option<i32>> = vec![None; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                best[slot] = Some(match best[slot] {
                                    None => x,
                                    Some(cur) => if is_max { cur.max(x) } else { cur.min(x) },
                                });
                            }
                            Some(NdArrayStorage::I32(
                                best.into_iter().map(Option::unwrap).collect(),
                            ))
                        }
                        NdArrayStorage::Bool(v) => {
                            let mut out = vec![!is_max; out_size];
                            for (flat, &x) in v.iter().enumerate() {
                                let slot = output_index(flat);
                                if is_max {
                                    out[slot] |= x;
                                } else {
                                    out[slot] &= x;
                                }
                            }
                            Some(NdArrayStorage::Bool(out))
                        }
                        _ => None,
                    }
                };
                if let Some(storage) = fast {
                    return Self::from_parts(out_shape, storage);
                }
            }
            _ => {}
        }
        let acc_dtype = accumulation_dtype(op, self.dtype());
        let accumulated = self.cast_cow(acc_dtype)?;
        let values = storage_to_nums(accumulated.storage());
        match op {
            ReduceOp::Any | ReduceOp::All => {
                let mut out = vec![op == ReduceOp::All; out_size];
                for (flat, value) in values.iter().enumerate() {
                    let slot = output_index(flat);
                    let truthy = bool_value(*value);
                    if op == ReduceOp::All {
                        out[slot] = out[slot] && truthy;
                    } else {
                        out[slot] = out[slot] || truthy;
                    }
                }
                if out_size == 0 {
                    out = Vec::new();
                }
                Self::from_parts(out_shape, NdArrayStorage::Bool(out))
            }
            ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Mean => {
                if self.size() == 0 && out_size != 0 {
                    if op == ReduceOp::Mean {
                        return Self::from_parts(
                            out_shape,
                            nums_to_storage(&vec![Num::F(f64::NAN); out_size], acc_dtype),
                        );
                    }
                    let identity = if op == ReduceOp::Sum {
                        num_zero(acc_dtype)
                    } else {
                        num_one(acc_dtype)
                    };
                    return Self::from_parts(
                        out_shape,
                        nums_to_storage(&vec![identity; out_size], acc_dtype),
                    );
                }
                let mut out: Vec<Num> = (0..out_size)
                    .map(|_| {
                        if op == ReduceOp::Sum || op == ReduceOp::Mean {
                            num_zero(acc_dtype)
                        } else {
                            num_one(acc_dtype)
                        }
                    })
                    .collect();
                let mut counts = vec![0usize; out_size];
                for (flat, value) in values.iter().enumerate() {
                    let slot = output_index(flat);
                    out[slot] = if op == ReduceOp::Prod {
                        num_mul(out[slot], *value, acc_dtype)
                    } else {
                        num_add(out[slot], *value, acc_dtype)
                    };
                    counts[slot] += 1;
                }
                if op == ReduceOp::Mean {
                    for (slot, value) in out.iter_mut().enumerate() {
                        if counts[slot] == 0 {
                            *value = Num::F(f64::NAN);
                        } else if is_complex_dtype(acc_dtype) {
                            let complex = complex_from_num(*value) / counts[slot] as f64;
                            *value = Num::C(complex.re, complex.im);
                        } else {
                            *value = Num::F(num_to_f64(*value) / counts[slot] as f64);
                        }
                    }
                }
                // NumPy keeps the accumulator dtype when it widens the input
                // (integer sums/prods use the platform integers).
                let out_dtype = acc_dtype;
                if out_size == 0 && self.size() == 0 {
                    return Self::from_parts(out_shape, NdArrayStorage::Bool(Vec::new()));
                }
                Self::from_parts(out_shape, nums_to_storage(&out, out_dtype))
            }
            ReduceOp::Max | ReduceOp::Min => {
                if self.size() == 0 {
                    return Err(NdArrayValueError::Message(format!(
                        "zero-size array to reduction operation {} which has no identity",
                        op.name()
                    )));
                }
                let mut best: Vec<Option<Num>> = vec![None; out_size];
                for (flat, value) in values.iter().enumerate() {
                    let slot = output_index(flat);
                    best[slot] = Some(match best[slot] {
                        None => *value,
                        Some(current) => {
                            let ordering = num_ordering(*value, current, self.dtype());
                            match ordering {
                                None => {
                                    // NaN participates like NumPy's reduction: it wins.
                                    if num_is_nan(*value) { *value } else { current }
                                }
                                Some(std::cmp::Ordering::Greater) => {
                                    if op == ReduceOp::Max {
                                        *value
                                    } else {
                                        current
                                    }
                                }
                                Some(std::cmp::Ordering::Less) => {
                                    if op == ReduceOp::Max {
                                        current
                                    } else {
                                        *value
                                    }
                                }
                                Some(std::cmp::Ordering::Equal) => current,
                            }
                        }
                    });
                }
                let out: Vec<Num> = best.into_iter().map(|value| value.unwrap()).collect();
                Self::from_parts(out_shape, nums_to_storage(&out, self.dtype()))
            }
        }
    }

    /// Source `np.sum`.
    pub fn sum(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Sum, axes, keepdims)
    }

    /// Source `np.prod`.
    pub fn prod(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Prod, axes, keepdims)
    }

    /// Source `np.max`.
    pub fn max(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Max, axes, keepdims)
    }

    /// Source `np.min`.
    pub fn min(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Min, axes, keepdims)
    }

    /// Source `np.any`.
    pub fn any(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Any, axes, keepdims)
    }

    /// Source `np.all`.
    pub fn all(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::All, axes, keepdims)
    }

    /// Source `np.mean`.
    pub fn mean(&self, axes: Option<&[isize]>, keepdims: bool) -> Result<Self, NdArrayValueError> {
        self.reduce(ReduceOp::Mean, axes, keepdims)
    }
}
impl NdArrayValue {
    /// Source `np.where(cond, x, y)`; all three operands broadcast.
    pub fn where_select(
        cond: &NdArrayValue,
        x: &NdArrayValue,
        y: &NdArrayValue,
    ) -> Result<Self, NdArrayValueError> {
        let shape = broadcast_shapes(&cond.shape, &x.shape)?;
        let shape = broadcast_shapes(&shape, &y.shape)?;
        let cond = cond.broadcast_cow(&shape)?;
        let x = x.broadcast_cow(&shape)?;
        let y = y.broadcast_cow(&shape)?;
        let promoted = numpy_promote(x.dtype(), y.dtype())?;
        let x = x.cast_cow(promoted)?;
        let y = y.cast_cow(promoted)?;
        let cond_array = cond.as_ndarray();
        let x_array = x.as_ndarray();
        let y_array = y.as_ndarray();
        let out = Zip::from(&cond_array)
            .and(&x_array)
            .and(&y_array)
            .map_collect(|cond, x, y| if bool_value(*cond) { *x } else { *y });
        Self::from_parts(shape, nums_to_storage(
            &out.iter().copied().collect::<Vec<_>>(),
            promoted,
        ))
    }

    /// Source `np.take(array, indices, axis)` for a 1-D index array.
    pub fn take(&self, indices: &[i64], axis: usize) -> Result<Self, NdArrayValueError> {
        if axis >= self.ndim() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis,
                ndim: self.ndim(),
            });
        }
        let axis_size = self.shape[axis];
        let mut normalized = Vec::with_capacity(indices.len());
        for index in indices {
            let value = if *index < 0 {
                axis_size as i128 + i128::from(*index)
            } else {
                i128::from(*index)
            };
            if value < 0 || value >= axis_size as i128 {
                return Err(NdArrayValueError::Message(format!(
                    "index {index} is out of bounds for size {axis_size}"
                )));
            }
            normalized.push(value as usize);
        }
        let mut out_shape = self.shape.clone();
        out_shape[axis] = normalized.len();
        let dtype = self.dtype();
        let array = self.as_ndarray().select(Axis(axis), &normalized);
        let _ = out_shape;
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Cumulative sum/product along one axis (`jnp.cumsum`/`cumprod` kernels).
    pub fn cumulative(&self, op: CumulativeOp, axis: usize) -> Result<Self, NdArrayValueError> {
        if axis >= self.ndim() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis,
                ndim: self.ndim(),
            });
        }
        let dtype = self.dtype();
        let mut array = self.as_ndarray();
        array.accumulate_axis_inplace(Axis(axis), |&previous, current| {
            *current = combine_nums(previous, *current, op);
        });
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Source `np.argmax`/`np.argmin` reduced along one axis.
    ///
    /// NaNs compare as larger than every non-NaN value (so they win both
    /// argmax and argmin), and ties keep the first occurrence, matching NumPy.
    pub fn argreduce(&self, op: ArgReduceOp, axis: usize) -> Result<Self, NdArrayValueError> {
        if axis >= self.ndim() {
            return Err(NdArrayValueError::AxisOutOfBounds {
                axis,
                ndim: self.ndim(),
            });
        }
        let axis_size = self.shape[axis];
        if axis_size == 0 {
            return Err(NdArrayValueError::Message(
                "attempt to get argmax/argmin of an empty sequence".to_owned(),
            ));
        }
        let out = self.as_ndarray().map_axis(Axis(axis), |lane| {
            let mut best = 0usize;
            let mut best_value = lane[0];
            for (index, candidate) in lane.iter().enumerate().skip(1) {
                let ordering = compare_nums(*candidate, best_value);
                let candidate_nan = is_nan_num(*candidate);
                let best_nan = is_nan_num(best_value);
                let better = match op {
                    ArgReduceOp::Max => ordering.is_gt(),
                    ArgReduceOp::Min => {
                        if candidate_nan && !best_nan {
                            true
                        } else if best_nan {
                            false
                        } else {
                            ordering.is_lt()
                        }
                    }
                };
                if better {
                    best = index;
                    best_value = *candidate;
                }
            }
            Num::I(best as i128)
        });
        Ok(Self::from_ndarray(out, DType::Int64))
    }

    /// Source `np.concatenate(arrays, axis)`.
    pub fn concatenate(arrays: &[NdArrayValue], axis: usize) -> Result<Self, NdArrayValueError> {
        let Some(first) = arrays.first() else {
            return Err(NdArrayValueError::Message(
                "need at least one array to concatenate".to_owned(),
            ));
        };
        let ndim = first.ndim();
        if axis >= ndim {
            return Err(NdArrayValueError::AxisOutOfBounds { axis, ndim });
        }
        let dtype = numpy_result_type(&arrays.iter().map(NdArrayValue::dtype).collect::<Vec<_>>())?;
        let mut out_shape = first.shape.clone();
        out_shape[axis] = 0;
        for array in arrays {
            if array.ndim() != ndim {
                return Err(NdArrayValueError::Message(format!(
                    "all the input arrays must have same number of dimensions, but the array at \
                     index 0 has {ndim} dimension(s) and the array at index ? has {} dimension(s)",
                    array.ndim()
                )));
            }
            for dim in 0..ndim {
                if dim != axis && array.shape[dim] != first.shape[dim] {
                    return Err(NdArrayValueError::Message(format!(
                        "all the input array dimensions except for the concatenation axis must \
                         match exactly, but along dimension {dim}, the array at index 0 has size \
                         {} and the array at index ? has size {}",
                        first.shape[dim], array.shape[dim]
                    )));
                }
            }
            out_shape[axis] += array.shape[axis];
        }
        let _ = out_shape;
        let casted: Vec<NdArrayValue> = arrays
            .iter()
            .map(|array| array.cast(dtype))
            .collect::<Result<_, _>>()?;
        let ndarrays: Vec<ArrayD<Num>> = casted.iter().map(NdArrayValue::as_ndarray).collect();
        let views: Vec<ArrayViewD<'_, Num>> = ndarrays.iter().map(|a| a.view()).collect();
        let out = ndarray::concatenate(Axis(axis), &views)
            .map_err(|error| NdArrayValueError::Message(error.to_string()))?;
        Ok(Self::from_ndarray(out, dtype))
    }

    /// Source `np.stack(arrays, axis)`.
    pub fn stack(arrays: &[NdArrayValue], axis: usize) -> Result<Self, NdArrayValueError> {
        let Some(first) = arrays.first() else {
            return Err(NdArrayValueError::Message(
                "need at least one array to stack".to_owned(),
            ));
        };
        let ndim = first.ndim() + 1;
        if axis >= ndim {
            return Err(NdArrayValueError::AxisOutOfBounds { axis, ndim });
        }
        for array in arrays {
            if array.shape != first.shape {
                return Err(NdArrayValueError::Message(
                    "all input arrays must have the same shape".to_owned(),
                ));
            }
        }
        let dtype = numpy_result_type(&arrays.iter().map(NdArrayValue::dtype).collect::<Vec<_>>())?;
        let casted: Vec<NdArrayValue> = arrays
            .iter()
            .map(|array| array.cast(dtype))
            .collect::<Result<_, _>>()?;
        let ndarrays: Vec<ArrayD<Num>> = casted.iter().map(NdArrayValue::as_ndarray).collect();
        let views: Vec<ArrayViewD<'_, Num>> = ndarrays.iter().map(|a| a.view()).collect();
        let out = ndarray::stack(Axis(axis), &views)
            .map_err(|error| NdArrayValueError::Message(error.to_string()))?;
        Ok(Self::from_ndarray(out, dtype))
    }

    /// Source `np.matmul` for 1-D and 2-D operands.
    pub fn matmul(&self, other: &NdArrayValue) -> Result<Self, NdArrayValueError> {
        let dtype = numpy_promote(self.dtype(), other.dtype())?;
        let left = self.cast(dtype)?;
        let right = other.cast(dtype)?;
        let (left_rows, left_cols, left_was_vector) = match left.shape() {
            [k] => (1usize, *k, true),
            [m, k] => (*m, *k, false),
            _ => {
                return Err(NdArrayValueError::Message(
                    "matmul currently supports 1-D and 2-D operands".to_owned(),
                ));
            }
        };
        let (right_rows, right_cols, right_was_vector) = match right.shape() {
            [k] => (*k, 1usize, true),
            [k, n] => (*k, *n, false),
            _ => {
                return Err(NdArrayValueError::Message(
                    "matmul currently supports 1-D and 2-D operands".to_owned(),
                ));
            }
        };
        if left_cols != right_rows {
            return Err(NdArrayValueError::Message(format!(
                "matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc \
                 signature (m?,n),(n,p?)->(m?,p?) (size {} is different from {})",
                left_cols, right_rows
            )));
        }
        let out_storage = match (left.storage(), right.storage()) {
            (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) if dtype == DType::Float64 => {
                let l = Array2::from_shape_vec((left_rows, left_cols), lv.clone())
                    .expect("left matmul shape");
                let r = Array2::from_shape_vec((right_rows, right_cols), rv.clone())
                    .expect("right matmul shape");
                let out = l.dot(&r);
                NdArrayStorage::F64(out.iter().copied().collect())
            }
            (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) if dtype == DType::Float32 => {
                let l = Array2::from_shape_vec((left_rows, left_cols), lv.clone())
                    .expect("left matmul shape");
                let r = Array2::from_shape_vec((right_rows, right_cols), rv.clone())
                    .expect("right matmul shape");
                let out = l.dot(&r);
                NdArrayStorage::F32(out.iter().copied().collect())
            }
            _ => {
                let left_values = storage_to_nums(left.storage());
                let right_values = storage_to_nums(right.storage());
                let mut out = Vec::with_capacity(left_rows * right_cols);
                for row in 0..left_rows {
                    for col in 0..right_cols {
                        let mut accumulator = num_zero(dtype);
                        for inner in 0..left_cols {
                            let product = num_mul(
                                left_values[row * left_cols + inner],
                                right_values[inner * right_cols + col],
                                dtype,
                            );
                            accumulator = num_add(accumulator, product, dtype);
                        }
                        out.push(accumulator);
                    }
                }
                nums_to_storage(&out, dtype)
            }
        };
        let out_shape = match (left_was_vector, right_was_vector) {
            (true, true) => Vec::new(),
            (true, false) => vec![right_cols],
            (false, true) => vec![left_rows],
            (false, false) => vec![left_rows, right_cols],
        };
        Self::from_parts(out_shape, out_storage)
    }
}
// __PART5__

impl NdArrayValue {
    /// Source `np.frombuffer(bytes).reshape(shape).view(dtype)` for equal-size
    /// dtype reinterpreting (used by `lax.bitcast_convert_type`).
    pub fn from_bytes(
        shape: Vec<usize>,
        dtype: DType,
        bytes: &[u8],
    ) -> Result<Self, NdArrayValueError> {
        check_supported(dtype)?;
        let size: usize = shape.iter().product();
        let mut reader = ByteReader { bytes, position: 0 };
        let storage = match dtype {
            DType::Bool => NdArrayStorage::Bool(
                (0..size)
                    .map(|_| Ok(reader.next_u8()? != 0))
                    .collect::<Result<_, NdArrayValueError>>()?,
            ),
            DType::Int8 => NdArrayStorage::I8(
                (0..size)
                    .map(|_| reader.next_u8().map(|value| value as i8))
                    .collect::<Result<_, _>>()?,
            ),
            DType::Int16 => NdArrayStorage::I16(
                (0..size)
                    .map(|_| reader.next_i16())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Int32 => NdArrayStorage::I32(
                (0..size)
                    .map(|_| reader.next_i32())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Int64 => NdArrayStorage::I64(
                (0..size)
                    .map(|_| reader.next_i64())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint8 => NdArrayStorage::U8(
                (0..size)
                    .map(|_| reader.next_u8())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint16 => NdArrayStorage::U16(
                (0..size)
                    .map(|_| reader.next_u16())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint32 => NdArrayStorage::U32(
                (0..size)
                    .map(|_| reader.next_u32())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Uint64 => NdArrayStorage::U64(
                (0..size)
                    .map(|_| reader.next_u64())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Float32 => NdArrayStorage::F32(
                (0..size)
                    .map(|_| reader.next_f32())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Float64 => NdArrayStorage::F64(
                (0..size)
                    .map(|_| reader.next_f64())
                    .collect::<Result<_, _>>()?,
            ),
            DType::Complex64 => NdArrayStorage::C64(
                (0..size)
                    .map(|_| {
                        let re = reader.next_f32()?;
                        let im = reader.next_f32()?;
                        Ok(Complex32::new(re, im))
                    })
                    .collect::<Result<_, NdArrayValueError>>()?,
            ),
            DType::Complex128 => NdArrayStorage::C128(
                (0..size)
                    .map(|_| {
                        let re = reader.next_f64()?;
                        let im = reader.next_f64()?;
                        Ok(Complex64::new(re, im))
                    })
                    .collect::<Result<_, NdArrayValueError>>()?,
            ),
            other => return Err(NdArrayValueError::UnsupportedDtype(other)),
        };
        if reader.position != bytes.len() {
            return Err(NdArrayValueError::Message(format!(
                "buffer size must be a multiple of element size: {} bytes for {} elements",
                bytes.len(),
                size
            )));
        }
        Self::from_parts(shape, storage)
    }

    /// Source `np.pad(value, pads, mode='constant')` for a single fill value.
    pub fn pad(&self, pads: &[(usize, usize)], fill: &NdArrayScalar) -> Result<Self, NdArrayValueError> {
        if pads.len() != self.ndim() {
            return Err(NdArrayValueError::Message(format!(
                "pad widths must match the array rank: {} vs {}",
                pads.len(),
                self.ndim()
            )));
        }
        let fill = Self::scalar(*fill)?;
        let fill = fill.cast(self.dtype())?;
        let fill_values = storage_to_nums(fill.storage());
        let out_shape: Vec<usize> = self
            .shape
            .iter()
            .zip(pads.iter())
            .map(|(size, (before, after))| size + before + after)
            .collect();
        let out_size: usize = out_shape.iter().product();
        let mut values = vec![fill_values[0]; out_size];
        let out_strides = row_major_strides(&out_shape);
        let in_strides = row_major_strides(&self.shape);
        let in_values = storage_to_nums(&self.storage);
        #[allow(clippy::too_many_arguments)]
        fn walk(
            dim: usize,
            in_shape: &[usize],
            pads: &[(usize, usize)],
            out_strides: &[usize],
            in_strides: &[usize],
            offset_inner: usize,
            offset_out: usize,
            in_values: &[Num],
            out_values: &mut [Num],
        ) {
            if dim == in_shape.len() {
                out_values[offset_out] = in_values[offset_inner];
                return;
            }
            for index in 0..in_shape[dim] {
                walk(
                    dim + 1,
                    in_shape,
                    pads,
                    out_strides,
                    in_strides,
                    offset_inner + index * in_strides[dim],
                    offset_out + (pads[dim].0 + index) * out_strides[dim],
                    in_values,
                    out_values,
                );
            }
        }
        walk(
            0,
            &self.shape,
            pads,
            &out_strides,
            &in_strides,
            0,
            0,
            &in_values,
            &mut values,
        );
        Self::from_parts(out_shape, nums_to_storage(&values, self.dtype()))
    }

    /// Source basic slicing with `(start, stop)` ranges per dimension.
    pub fn slice_ranges(&self, ranges: &[(usize, usize)]) -> Result<Self, NdArrayValueError> {
        if ranges.len() != self.ndim() {
            return Err(NdArrayValueError::Message(format!(
                "slice ranges must match the array rank: {} vs {}",
                ranges.len(),
                self.ndim()
            )));
        }
        let mut out_shape = Vec::with_capacity(self.ndim());
        for (dim, (start, stop)) in ranges.iter().enumerate() {
            let size = self.shape[dim];
            if start > stop || *stop > size {
                return Err(NdArrayValueError::Message(format!(
                    "slice range {start}..{stop} is out of bounds for dimension {dim} of size {size}"
                )));
            }
            out_shape.push(stop - start);
        }
        let dtype = self.dtype();
        let array = self.as_ndarray();
        let sliced = array.slice_each_axis(|axis| {
            let (start, stop) = ranges[axis.axis.index()];
            Slice::new(start as isize, Some(stop as isize), 1)
        });
        Ok(Self::from_ndarray(sliced.to_owned(), dtype))
    }

    /// Source `np.flip(array, dims)`.
    pub fn flip(&self, dims: &[usize]) -> Result<Self, NdArrayValueError> {
        for dim in dims {
            if *dim >= self.ndim() {
                return Err(NdArrayValueError::AxisOutOfBounds {
                    axis: *dim,
                    ndim: self.ndim(),
                });
            }
        }
        let dtype = self.dtype();
        let mut array = self.as_ndarray();
        for dim in dims {
            array.invert_axis(Axis(*dim));
        }
        Ok(Self::from_ndarray(array, dtype))
    }

    /// Source `lax.dynamic_update_slice` for host arrays.
    pub fn dynamic_update_slice(
        &self,
        update: &NdArrayValue,
        starts: &[usize],
    ) -> Result<Self, NdArrayValueError> {
        if starts.len() != self.ndim() || update.ndim() != self.ndim() {
            return Err(NdArrayValueError::Message(
                "dynamic_update_slice operands must have matching rank".to_owned(),
            ));
        }
        let update = update.cast(self.dtype())?;
        for dim in 0..self.ndim() {
            if starts[dim].saturating_add(update.shape()[dim]) > self.shape[dim] {
                return Err(NdArrayValueError::Message(format!(
                    "dynamic_update_slice update is out of bounds on dimension {dim}"
                )));
            }
        }
        let mut values = storage_to_nums(&self.storage);
        let update_values = storage_to_nums(update.storage());
        let in_strides = row_major_strides(&self.shape);
        let update_size = update.size();
        for (flat, update_value) in update_values.iter().enumerate().take(update_size) {
            let mut remainder = flat;
            let mut offset = 0usize;
            for dim in (0..self.ndim()).rev() {
                let dim_size = update.shape()[dim];
                let coordinate = if dim_size == 0 {
                    0
                } else {
                    remainder % dim_size
                };
                remainder /= dim_size.max(1);
                offset += (starts[dim] + coordinate) * in_strides[dim];
            }
            values[offset] = *update_value;
        }
        Self::from_parts(self.shape.clone(), nums_to_storage(&values, self.dtype()))
    }

    /// Apply a scalar real function elementwise (`np.<ufunc>` reference math).
    ///
    /// Inputs must be floating point; values are computed in `f64` and cast
    /// back to the array dtype, matching the reference layer's accuracy goals.
    pub fn map_float(&self, operation: impl Fn(f64) -> f64) -> Result<Self, NdArrayValueError> {
        if self.dtype() != DType::Float32 && self.dtype() != DType::Float64 {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "map_float",
                dtype: self.dtype(),
            });
        }
        let dtype = self.dtype();
        let out = self
            .as_ndarray()
            .mapv(|value| Num::F(operation(num_to_f64(value))));
        Ok(Self::from_ndarray(out, dtype))
    }

    /// Apply a binary real function elementwise with NumPy broadcasting.
    pub fn zip_float(
        &self,
        other: &NdArrayValue,
        operation: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, NdArrayValueError> {
        let dtype = numpy_promote(self.dtype(), other.dtype())?;
        if dtype != DType::Float32 && dtype != DType::Float64 {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: "zip_float",
                dtype,
            });
        }
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        let left = self.broadcast_cow(&shape)?;
        let right = other.broadcast_cow(&shape)?;
        let left = left.cast_cow(dtype)?;
        let right = right.cast_cow(dtype)?;
        let left_array = left.as_ndarray();
        let right_array = right.as_ndarray();
        let out = Zip::from(&left_array)
            .and(&right_array)
            .map_collect(|left, right| {
                Num::F(operation(num_to_f64(*left), num_to_f64(*right)))
            });
        Self::from_parts(
            shape,
            nums_to_storage(&out.iter().copied().collect::<Vec<_>>(), dtype),
        )
    }

    /// Source `np.arange(start, stop, step)` for integer dtypes.
    pub fn arange(start: i64, stop: i64, step: i64, dtype: DType) -> Result<Self, NdArrayValueError> {
        if step == 0 {
            return Err(NdArrayValueError::Message(
                "arange: step cannot be zero".to_owned(),
            ));
        }
        let mut values: Vec<Num> = Vec::new();
        let mut current = start;
        while (step > 0 && current < stop) || (step < 0 && current > stop) {
            values.push(Num::I(i128::from(current)));
            current += step;
        }
        let shape = vec![values.len()];
        Self::from_parts(shape, nums_to_storage(&values, dtype))
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ByteReader<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], NdArrayValueError> {
        if self.position + N > self.bytes.len() {
            return Err(NdArrayValueError::Message(format!(
                "buffer is too small for a {N}-byte element at offset {}",
                self.position
            )));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.bytes[self.position..self.position + N]);
        self.position += N;
        Ok(out)
    }

    fn next_u8(&mut self) -> Result<u8, NdArrayValueError> {
        Ok(self.take::<1>()?[0])
    }
    fn next_u16(&mut self) -> Result<u16, NdArrayValueError> {
        Ok(u16::from_le_bytes(self.take()?))
    }
    fn next_u32(&mut self) -> Result<u32, NdArrayValueError> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn next_u64(&mut self) -> Result<u64, NdArrayValueError> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn next_i16(&mut self) -> Result<i16, NdArrayValueError> {
        Ok(i16::from_le_bytes(self.take()?))
    }
    fn next_i32(&mut self) -> Result<i32, NdArrayValueError> {
        Ok(i32::from_le_bytes(self.take()?))
    }
    fn next_i64(&mut self) -> Result<i64, NdArrayValueError> {
        Ok(i64::from_le_bytes(self.take()?))
    }
    fn next_f32(&mut self) -> Result<f32, NdArrayValueError> {
        Ok(f32::from_le_bytes(self.take()?))
    }
    fn next_f64(&mut self) -> Result<f64, NdArrayValueError> {
        Ok(f64::from_le_bytes(self.take()?))
    }
}

/// Source `np.iinfo(dtype)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegerInfo {
    pub bits: u32,
    pub min: i128,
    pub max: i128,
}

/// Source `np.iinfo` for the supported integer dtypes.
pub fn integer_info(dtype: DType) -> Result<IntegerInfo, NdArrayValueError> {
    Ok(match dtype {
        DType::Bool => IntegerInfo {
            bits: 1,
            min: 0,
            max: 1,
        },
        DType::Int8 => IntegerInfo {
            bits: 8,
            min: -128,
            max: 127,
        },
        DType::Int16 => IntegerInfo {
            bits: 16,
            min: -32768,
            max: 32767,
        },
        DType::Int32 => IntegerInfo {
            bits: 32,
            min: -2147483648,
            max: 2147483647,
        },
        DType::Int64 => IntegerInfo {
            bits: 64,
            min: i64::MIN as i128,
            max: i64::MAX as i128,
        },
        DType::Uint8 => IntegerInfo {
            bits: 8,
            min: 0,
            max: 255,
        },
        DType::Uint16 => IntegerInfo {
            bits: 16,
            min: 0,
            max: 65535,
        },
        DType::Uint32 => IntegerInfo {
            bits: 32,
            min: 0,
            max: 4294967295,
        },
        DType::Uint64 => IntegerInfo {
            bits: 64,
            min: 0,
            max: u64::MAX as i128,
        },
        other => return Err(NdArrayValueError::UnsupportedDtype(other)),
    })
}

/// Provider for host-array values: shapes/dtypes for the translated
/// partial-evaluation and discharge layers.
pub struct HostValueProvider;

impl crate::_src::interpreters::partial_eval::PartialEvalValueProvider for HostValueProvider {
    fn typeof_val(
        &self,
        val: &CoreIrValue,
    ) -> Result<crate::_src::core::AbstractValueRef, crate::_src::core::CoreIrError> {
        let any = &**val as &dyn Any;
        if let Some(array) = any.downcast_ref::<NdArrayValue>() {
            return Ok(crate::_src::core::AbstractValueRef::new(
                crate::_src::core::ShapedArray::new(
                    array.shape().iter().map(|dim| BigInt::from(*dim)).collect(),
                    array.dtype(),
                    false,
                ),
            ));
        }
        Err(crate::_src::core::CoreIrError::Source(
            crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "host value provider received a non-host-array value",
            ),
        ))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        (&**val as &dyn Any).is::<NdArrayValue>()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

/// XLA total order for floats: `-inf < ... < 0 < ... < inf < NaN`, with
/// `-0.0 == 0.0` and all NaN payloads equal.
pub(crate) fn compare_float_total(left: f64, right: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (left.is_nan(), right.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if left == right {
                Ordering::Equal
            } else {
                left.partial_cmp(&right).unwrap_or(Ordering::Equal)
            }
        }
    }
}

/// Source sort comparator for one pair, covering complex lexicographic
/// ordering and the float total order.
pub(crate) fn num_compare(left: Num, right: Num) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (left, right) {
        (Num::I(a), Num::I(b)) => a.cmp(&b),
        (Num::U(a), Num::U(b)) => a.cmp(&b),
        (Num::I(a), Num::U(b)) => {
            if b > i128::MAX as u128 {
                Ordering::Less
            } else {
                a.cmp(&(b as i128))
            }
        }
        (Num::U(a), Num::I(b)) => {
            if a > i128::MAX as u128 {
                Ordering::Greater
            } else {
                (a as i128).cmp(&b)
            }
        }
        (Num::F(a), Num::F(b)) => compare_float_total(a, b),
        (Num::C(are, aim), Num::C(bre, bim)) => {
            compare_float_total(are, bre).then_with(|| compare_float_total(aim, bim))
        }
        (a, b) => compare_float_total(num_to_f64(a), num_to_f64(b)),
    }
}
