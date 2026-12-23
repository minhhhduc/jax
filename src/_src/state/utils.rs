//! Port of `jax/_src/state/utils.py` (bitcast shape evaluation helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, itemsize_bits};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn dtype_bitwidth(dtype: DType) -> Result<usize, CoreIrError> {
    itemsize_bits(dtype)
        .map(|bits| bits as usize)
        .map_err(|error| value_error(error.to_string()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitcastPlan {
    pub output_shape: Vec<usize>,
    pub source_bits: usize,
    pub target_bits: usize,
    pub reshape_ratio: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoistedConstPlan {
    pub insertion_index: usize,
    pub input_count: usize,
    pub const_is_ref: Vec<bool>,
}

/// Describes the source `hoist_consts_to_refs` rewrite before Jaxpr tracing.
pub fn plan_hoist_consts_to_refs(
    input_count: usize,
    const_is_ref: &[bool],
    index: usize,
) -> HoistedConstPlan {
    HoistedConstPlan {
        insertion_index: index.min(input_count),
        input_count: input_count + const_is_ref.len(),
        const_is_ref: const_is_ref.to_vec(),
    }
}

/// Compute the output shape of a stateful ref bitcast from `src_dtype` to
/// `dst_dtype` (source `eval_bitcast_shape`).
pub fn eval_bitcast_shape(
    src_shape: &[usize],
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<Vec<usize>, CoreIrError> {
    let x_bits = dtype_bitwidth(src_dtype)?;
    let y_bits = dtype_bitwidth(dst_dtype)?;
    let mut shape = src_shape.to_vec();
    if x_bits != y_bits {
        if shape.len() < 2 {
            return Err(not_implemented(
                "Bitcast 1D ref with bitwidth change is not supported.",
            ));
        }
        let idx = shape.len() - 2;
        let source_bits = shape[idx]
            .checked_mul(x_bits)
            .ok_or_else(|| value_error("bitcast shape is too large"))?;
        if source_bits % y_bits != 0 {
            return Err(value_error(
                "Expected input and output shapes are the same after multiplying \
                 the second-minor dimension by the bitwidths.",
            ));
        }
        shape[idx] = source_bits / y_bits;
    }
    Ok(shape)
}

/// Builds the source-visible bitcast shape/reshape contract without executing a kernel.
pub fn plan_bitcast(
    src_shape: &[usize],
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<BitcastPlan, CoreIrError> {
    let source_bits = dtype_bitwidth(src_dtype)?;
    let target_bits = dtype_bitwidth(dst_dtype)?;
    let output_shape = eval_bitcast_shape(src_shape, src_dtype, dst_dtype)?;
    let reshape_ratio = match source_bits.cmp(&target_bits) {
        std::cmp::Ordering::Less => Some(target_bits / source_bits),
        std::cmp::Ordering::Greater => Some(source_bits / target_bits),
        std::cmp::Ordering::Equal => None,
    };
    Ok(BitcastPlan {
        output_shape,
        source_bits,
        target_bits,
        reshape_ratio,
    })
}
