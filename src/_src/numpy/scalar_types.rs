//! Port of `jax/_src/numpy/scalar_types.py` (dtype aliases).

use crate::_src::dtypes::DType;

pub const BOOL: DType = DType::Bool;
pub const INT8: DType = DType::Int8;
pub const INT16: DType = DType::Int16;
pub const INT32: DType = DType::Int32;
pub const INT64: DType = DType::Int64;
pub const UINT8: DType = DType::Uint8;
pub const UINT16: DType = DType::Uint16;
pub const UINT32: DType = DType::Uint32;
pub const UINT64: DType = DType::Uint64;
pub const BFLOAT16: DType = DType::Bfloat16;
pub const FLOAT16: DType = DType::Float16;
pub const FLOAT32: DType = DType::Float32;
pub const FLOAT64: DType = DType::Float64;
pub const COMPLEX64: DType = DType::Complex64;
pub const COMPLEX128: DType = DType::Complex128;
