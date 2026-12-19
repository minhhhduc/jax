//! Port of `jax/_src/pallas/mosaic/lowering.py` (core constants and stubs).

use crate::_src::dtypes::DType;

/// Booleans are stored as `int32` in Mosaic memrefs (`BOOL_MEMREF_TYPE`).
pub const BOOL_MEMREF_DTYPE: DType = DType::Int32;

/// Value interpreted as a dynamic dimension by MLIR (`MLIR_DYNAMIC`).
pub const MLIR_DYNAMIC: i64 = i64::MIN;

/// Upper bound for specialized Mosaic dimensions (`DIM_UPPER_BOUND`).
pub const DIM_UPPER_BOUND: i32 = i32::MAX;

/// Lower bound for specialized Mosaic dimensions (`DIM_LOWER_BOUND`).
pub const DIM_LOWER_BOUND: i32 = -128;

pub const MODULE_NAME: &str = "lowering";
