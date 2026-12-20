//! Source translation of `jax/experimental/mosaic/gpu/tcgen05.py`
//! (constants and `create_instr_descriptor` bit encoder).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const MIN_SM_ARCH: &str = "sm_100a";
pub const TMEM_ROWS: usize = 128;
pub const TMEM_MAX_COLS: usize = 512;
pub const TMEM_EXCLUSIVE_MAX_COLS: usize = 576;
pub const TCGEN05_SMEM_DESCRIPTOR_BIT: u64 = 1 << 46;

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn input_encoding(ty: DType, acc_dtype: DType) -> Result<u32, CoreIrError> {
    match ty {
        DType::Float16 if matches!(acc_dtype, DType::Float16 | DType::Float32) => Ok(0),
        DType::Bfloat16 if acc_dtype == DType::Float32 => Ok(1),
        DType::Float8E4M3Fn if matches!(acc_dtype, DType::Float16 | DType::Float32) => Ok(0),
        DType::Float8E5M2 if matches!(acc_dtype, DType::Float16 | DType::Float32) => Ok(1),
        DType::Int8 if acc_dtype == DType::Int32 => Ok(1),
        other => Err(not_implemented(format!(
            "Unsupported input dtype: {other:?}"
        ))),
    }
}

/// Exact bit-encoding translation of `create_instr_descriptor`.
#[allow(clippy::too_many_arguments)]
pub fn create_instr_descriptor(
    m: usize,
    n: usize,
    acc_dtype: DType,
    a_dtype: DType,
    b_dtype: DType,
    transpose_a: bool,
    transpose_b: bool,
    sparsity_selector: Option<u32>,
) -> Result<u32, CoreIrError> {
    let mut desc = 0_u32;
    if let Some(sel) = sparsity_selector {
        if sel >= 3 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "sparsity_selector must be less than 3",
            )));
        }
        desc |= sel;
        desc |= 1 << 2;
    }
    let d_type_val = match acc_dtype {
        DType::Float16 => 0_u32,
        DType::Float32 => 1_u32,
        DType::Int32 => 2_u32,
        other => {
            return Err(not_implemented(format!(
                "Unsupported accumulator dtype: {other:?}"
            )));
        }
    };
    desc |= d_type_val << 4;
    let a_val = input_encoding(a_dtype, acc_dtype)?;
    let b_val = input_encoding(b_dtype, acc_dtype)?;
    desc |= a_val << 7;
    desc |= b_val << 10;
    desc |= u32::from(transpose_a) << 15;
    desc |= u32::from(transpose_b) << 16;
    if n % 8 != 0 || n > 256 {
        return Err(value_error(format!(
            "N must be a multiple of 8 and <= 256, got: {n}"
        )));
    }
    desc |= ((n >> 3) as u32) << 17;
    if m % 16 != 0 || m > 256 {
        return Err(value_error(format!(
            "M must be a multiple of 16 and <= 256, got: {m}"
        )));
    }
    desc |= ((m >> 4) as u32) << 24;
    Ok(desc)
}
