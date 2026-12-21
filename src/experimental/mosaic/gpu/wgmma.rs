//! Source translation of `jax/experimental/mosaic/gpu/wgmma.py` validation helpers.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const MIN_SM_ARCH: &str = "sm_90a";

/// Validates `m`, `n`, and `is_signed` matching `WGMMAAccumulator.zero`.
pub fn validate_wgmma_zero_args(
    m: usize,
    n: usize,
    is_signed: Option<bool>,
) -> Result<(), CoreIrError> {
    if !m.is_multiple_of(64) || !n.is_multiple_of(8) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("WGMMA requires m and n to be multiples of 64 and 8, got {m} and {n}"),
        )));
    }
    if is_signed == Some(false) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "PTX does not support unsigned WGMMA accumulators",
        )));
    }
    Ok(())
}

/// Validate the shape contract consumed by the native WGMMA lowering.
pub fn validate_wgmma_shape_contract(
    a_shape: &[usize],
    b_shape: &[usize],
    accumulator_shape: &[usize],
    swizzle_bytes: usize,
    element_bytes: usize,
) -> Result<(usize, usize, usize), CoreIrError> {
    if swizzle_bytes == 16 {
        return Err(CoreIrError::NotImplemented {
            method: "wgmma unswizzled descriptors",
        });
    }
    if element_bytes == 0 || !swizzle_bytes.is_multiple_of(element_bytes) {
        return Err(value_error(
            "WGMMA swizzle must be divisible by element width",
        ));
    }
    let a = tiled_shape(a_shape)?;
    let b = tiled_shape(b_shape)?;
    if a[1] != b[0] {
        return Err(value_error(format!(
            "WGMMA requires A and B to have the same contraction dimension (K), got {} and {}",
            a[1], b[0]
        )));
    }
    if accumulator_shape != [a[0], b[1]] {
        return Err(value_error(format!(
            "Accumulator shape mismatch: expected [{}, {}], got {accumulator_shape:?}",
            a[0], b[1]
        )));
    }
    if b[1] > 256 || !b[1].is_multiple_of(8) {
        return Err(value_error(format!(
            "N must be a multiple of 8 and <= 256, got: {}",
            b[1]
        )));
    }
    if !a[0].is_multiple_of(64) {
        return Err(value_error(format!(
            "M must be a multiple of 64, got: {}",
            a[0]
        )));
    }
    let k_group = swizzle_bytes / element_bytes;
    if !a[1].is_multiple_of(k_group) {
        return Err(value_error(format!(
            "K must be a multiple of {k_group}, got: {}",
            a[1]
        )));
    }
    Ok((a[0], b[1], a[1]))
}

/// Validate the dtype/accumulator contract before dispatching to WGMMA PTX.
///
/// This mirrors the source checks in `wgmma`: FP8 inputs may be mixed only
/// with the two supported FP8 encodings, floating accumulators are restricted
/// by input family, and register-backed integer A operands must be signed.
pub fn validate_wgmma_dtype_contract(
    a_dtype: DType,
    b_dtype: DType,
    accumulator_dtype: DType,
    accumulator_signed: bool,
    a_in_registers: bool,
    a_signed: Option<bool>,
) -> Result<(), CoreIrError> {
    let a_fp8 = is_supported_fp8(a_dtype);
    let b_fp8 = is_supported_fp8(b_dtype);
    if a_dtype != b_dtype && !(a_fp8 && b_fp8) {
        return Err(value_error(format!(
            "WGMMA requires A and B to have the same element type (or be a mix of the e4m3/e5m2 FP8 types), got: {a_dtype} and {b_dtype}"
        )));
    }

    match b_dtype {
        DType::Float32 | DType::Bfloat16 => {
            if accumulator_dtype != DType::Float32 {
                return Err(value_error(format!(
                    "WGMMA with element type {b_dtype} only supports accumulators of type f32, but got: {accumulator_dtype}"
                )));
            }
        }
        DType::Float16 | DType::Float8E5M2 | DType::Float8E4M3Fn => {
            if !matches!(accumulator_dtype, DType::Float16 | DType::Float32) {
                return Err(value_error(format!(
                    "WGMMA with element type {b_dtype} only supports accumulators of type f32 or f16, but got: {accumulator_dtype}"
                )));
            }
        }
        DType::Int8 | DType::Uint8 => {
            if a_in_registers && a_signed == Some(false) {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    "WGMMA with lhs of type u8",
                )));
            }
            if accumulator_dtype != DType::Int32 || !accumulator_signed {
                return Err(value_error(format!(
                    "WGMMA with element type {b_dtype} only supports accumulators of type s32, but got: {accumulator_dtype}"
                )));
            }
        }
        other => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("Unsupported element type: {other}"),
            )));
        }
    }
    Ok(())
}

const fn is_supported_fp8(dtype: DType) -> bool {
    matches!(dtype, DType::Float8E4M3Fn | DType::Float8E5M2)
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn tiled_shape(shape: &[usize]) -> Result<[usize; 2], CoreIrError> {
    if shape.len() != 4 {
        return Err(value_error(format!(
            "WGMMA operands must be rank-4 tiled memrefs, got rank {}",
            shape.len()
        )));
    }
    Ok([
        shape[0]
            .checked_mul(shape[2])
            .ok_or_else(|| value_error("WGMMA M shape exceeds usize"))?,
        shape[1]
            .checked_mul(shape[3])
            .ok_or_else(|| value_error("WGMMA K/N shape exceeds usize"))?,
    ])
}
