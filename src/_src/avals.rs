//! Port of `jax/_src/avals.py` (`AvalDType` constructors for `ShapedArray`).

use num_bigint::BigInt;

use crate::_src::core::{ShapedArray, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::mesh::AxisType;

/// Typed abstract-value constructor matching `jax.avals.AvalDType`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AvalDType {
    pub dtype: DType,
}

impl AvalDType {
    /// Construct a new [`AvalDType`] for `dtype`.
    pub const fn new(dtype: DType) -> Self {
        Self { dtype }
    }

    /// Build a [`ShapedArray`] with the supplied shape (Rust equivalent of
    /// `f32[2, 3]`).
    pub fn shape(&self, dims: &[i64]) -> ShapedArray {
        ShapedArray::new(
            dims.iter().copied().map(BigInt::from).collect(),
            self.dtype,
            false,
        )
    }

    /// Build a scalar (rank-0) [`ShapedArray`].
    pub fn scalar(&self) -> ShapedArray {
        ShapedArray::new(Vec::new(), self.dtype, false)
    }

    /// Build an aval from host-sized dimensions without a lossy cast.
    pub fn shape_usize(&self, dims: &[usize]) -> ShapedArray {
        ShapedArray::new(
            dims.iter().copied().map(BigInt::from).collect(),
            self.dtype,
            false,
        )
    }
}

/// Validate the `AvalDType[ShardedMeshAxis]` explicit-axis contract.
pub fn validate_explicit_mesh_axes(
    axis_names: &[String],
    axis_types: &[AxisType],
) -> Result<(), SourceError> {
    if axis_names.len() != axis_types.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "mesh axis names and axis types must have the same length",
        ));
    }
    for (name, axis_type) in axis_names.iter().zip(axis_types) {
        if *axis_type != AxisType::Explicit {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Sharded axis {name:?} is not an Explicit axis in the active context mesh"
                ),
            ));
        }
    }
    Ok(())
}

pub const BOOL: AvalDType = AvalDType::new(DType::Bool);
pub const I2: AvalDType = AvalDType::new(DType::Int2);
pub const I4: AvalDType = AvalDType::new(DType::Int4);
pub const I8: AvalDType = AvalDType::new(DType::Int8);
pub const I16: AvalDType = AvalDType::new(DType::Int16);
pub const I32: AvalDType = AvalDType::new(DType::Int32);
pub const I64: AvalDType = AvalDType::new(DType::Int64);
pub const U2: AvalDType = AvalDType::new(DType::Uint2);
pub const U4: AvalDType = AvalDType::new(DType::Uint4);
pub const U8: AvalDType = AvalDType::new(DType::Uint8);
pub const U16: AvalDType = AvalDType::new(DType::Uint16);
pub const U32: AvalDType = AvalDType::new(DType::Uint32);
pub const U64: AvalDType = AvalDType::new(DType::Uint64);
pub const BF16: AvalDType = AvalDType::new(DType::Bfloat16);
pub const F16: AvalDType = AvalDType::new(DType::Float16);
pub const F32: AvalDType = AvalDType::new(DType::Float32);
pub const F64: AvalDType = AvalDType::new(DType::Float64);
pub const C64: AvalDType = AvalDType::new(DType::Complex64);
pub const C128: AvalDType = AvalDType::new(DType::Complex128);
pub const FLOAT0: AvalDType = AvalDType::new(DType::Float0);
