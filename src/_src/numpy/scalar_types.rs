//! Port of `jax/_src/numpy/scalar_types.py` (dtype aliases).

use crate::_src::dtypes::DType;

pub const BOOL: DType = DType::Bool;
pub const INT2: DType = DType::Int2;
pub const INT4: DType = DType::Int4;
pub const INT8: DType = DType::Int8;
pub const INT16: DType = DType::Int16;
pub const INT32: DType = DType::Int32;
pub const INT64: DType = DType::Int64;
pub const UINT2: DType = DType::Uint2;
pub const UINT4: DType = DType::Uint4;
pub const UINT8: DType = DType::Uint8;
pub const UINT16: DType = DType::Uint16;
pub const UINT32: DType = DType::Uint32;
pub const UINT64: DType = DType::Uint64;
pub const BFLOAT16: DType = DType::Bfloat16;
pub const FLOAT4_E2M1FN: DType = DType::Float4E2M1Fn;
pub const FLOAT6_E2M3FN: DType = DType::Float6E2M3Fn;
pub const FLOAT6_E3M2FN: DType = DType::Float6E3M2Fn;
pub const FLOAT16: DType = DType::Float16;
pub const FLOAT32: DType = DType::Float32;
pub const FLOAT64: DType = DType::Float64;
pub const FLOAT8_E3M4: DType = DType::Float8E3M4;
pub const FLOAT8_E4M3: DType = DType::Float8E4M3;
pub const FLOAT8_E4M3B11FNUZ: DType = DType::Float8E4M3B11Fnuz;
pub const COMPLEX64: DType = DType::Complex64;
pub const COMPLEX128: DType = DType::Complex128;
pub const BCOMPLEX32: DType = DType::Bcomplex32;
pub const COMPLEX32: DType = DType::Complex32;

pub const FLOAT8_E4M3FN: DType = DType::Float8E4M3Fn;
pub const FLOAT8_E4M3FNUZ: DType = DType::Float8E4M3Fnuz;
pub const FLOAT8_E5M2: DType = DType::Float8E5M2;
pub const FLOAT8_E5M2FNUZ: DType = DType::Float8E5M2Fnuz;
pub const FLOAT8_E5M3FNU: DType = DType::Float8E5M3Fnu;
pub const FLOAT8_E8M0FNU: DType = DType::Float8E8M0Fnu;
pub const SINGLE: DType = FLOAT32;
pub const DOUBLE: DType = FLOAT64;
pub const CSINGLE: DType = COMPLEX64;
pub const CDOUBLE: DType = COMPLEX128;
pub const INT_: DType = INT64;
pub const UINT: DType = UINT64;
pub const FLOAT_: DType = FLOAT64;
pub const COMPLEX_: DType = COMPLEX128;
