//! Concise abstract-value builders from `jax._src.avals` (`jax.avals`).

use super::core::ShapedArray;
use super::dtypes::DType;

/// Source `AvalDType`: dtype helper supporting shaped `ShapedArray` construction.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AvalDType {
    pub dtype: DType,
}

impl AvalDType {
    pub const fn new(dtype: DType) -> Self {
        Self { dtype }
    }

    pub fn shaped(&self, shape: impl IntoIterator<Item = usize>) -> ShapedArray {
        ShapedArray::new(shape, self.dtype, false)
    }

    pub fn scalar(&self) -> ShapedArray {
        ShapedArray::new([], self.dtype, false)
    }
}

/// Helper function backing `jax::macros::_src::avals::shaped!`.
pub fn aval_shaped(aval_dtype: AvalDType, shape: impl IntoIterator<Item = usize>) -> ShapedArray {
    aval_dtype.shaped(shape)
}

#[allow(non_upper_case_globals)]
pub const bool_: AvalDType = AvalDType::new(DType::Bool);
#[allow(non_upper_case_globals)]
pub const i2: AvalDType = AvalDType::new(DType::Int2);
#[allow(non_upper_case_globals)]
pub const i4: AvalDType = AvalDType::new(DType::Int4);
#[allow(non_upper_case_globals)]
pub const i8: AvalDType = AvalDType::new(DType::Int8);
#[allow(non_upper_case_globals)]
pub const i16: AvalDType = AvalDType::new(DType::Int16);
#[allow(non_upper_case_globals)]
pub const i32: AvalDType = AvalDType::new(DType::Int32);
#[allow(non_upper_case_globals)]
pub const i64: AvalDType = AvalDType::new(DType::Int64);
#[allow(non_upper_case_globals)]
pub const u2: AvalDType = AvalDType::new(DType::Uint2);
#[allow(non_upper_case_globals)]
pub const u4: AvalDType = AvalDType::new(DType::Uint4);
#[allow(non_upper_case_globals)]
pub const u8: AvalDType = AvalDType::new(DType::Uint8);
#[allow(non_upper_case_globals)]
pub const u16: AvalDType = AvalDType::new(DType::Uint16);
#[allow(non_upper_case_globals)]
pub const u32: AvalDType = AvalDType::new(DType::Uint32);
#[allow(non_upper_case_globals)]
pub const u64: AvalDType = AvalDType::new(DType::Uint64);
#[allow(non_upper_case_globals)]
pub const bf16: AvalDType = AvalDType::new(DType::Bfloat16);
#[allow(non_upper_case_globals)]
pub const f16: AvalDType = AvalDType::new(DType::Float16);
#[allow(non_upper_case_globals)]
pub const f32: AvalDType = AvalDType::new(DType::Float32);
#[allow(non_upper_case_globals)]
pub const f64: AvalDType = AvalDType::new(DType::Float64);
#[allow(non_upper_case_globals)]
pub const c64: AvalDType = AvalDType::new(DType::Complex64);
#[allow(non_upper_case_globals)]
pub const c128: AvalDType = AvalDType::new(DType::Complex128);
#[allow(non_upper_case_globals)]
pub const float0: AvalDType = AvalDType::new(DType::Float0);

pub const BOOL: AvalDType = bool_;
pub const I2: AvalDType = i2;
pub const I4: AvalDType = i4;
pub const I8: AvalDType = i8;
pub const I16: AvalDType = i16;
pub const I32: AvalDType = i32;
pub const I64: AvalDType = i64;
pub const U2: AvalDType = u2;
pub const U4: AvalDType = u4;
pub const U8: AvalDType = u8;
pub const U16: AvalDType = u16;
pub const U32: AvalDType = u32;
pub const U64: AvalDType = u64;
pub const BF16: AvalDType = bf16;
pub const F16: AvalDType = f16;
pub const F32: AvalDType = f32;
pub const F64: AvalDType = f64;
pub const C64: AvalDType = c64;
pub const C128: AvalDType = c128;
pub const FLOAT0: AvalDType = float0;
