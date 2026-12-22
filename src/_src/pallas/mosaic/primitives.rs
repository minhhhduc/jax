//! Source translation of `jax/_src/pallas/mosaic/primitives.py`
//! (`BITCAST_PRIMITIVE_NAME` and `repeat_reps`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const BITCAST_PRIMITIVE_NAME: &str = "bitcast";

/// Computes tile repetition counts for `repeat(x, repeats, axis)`.
pub fn repeat_reps(ndim: usize, repeats: usize, axis: isize) -> Result<Vec<usize>, CoreIrError> {
    let ndim_i = ndim as isize;
    if axis < -ndim_i || axis >= ndim_i {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        )));
    }
    let ax = if axis < 0 {
        (axis + ndim_i) as usize
    } else {
        axis as usize
    };
    let mut reps = vec![1usize; ndim];
    reps[ax] = repeats;
    Ok(reps)
}

use crate::_src::dtypes::{DType, DTypeKind, itemsize_bits};
use crate::_src::pallas::mosaic::core::MemorySpace;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `bitcast`: canonicalizes and validates `dim` before tracing.
pub fn canonicalize_bitcast_dim(ndim: usize, dim: isize) -> Result<usize, CoreIrError> {
    if dim == -2 && ndim < 2 {
        return Err(value_error(
            "Cannot bitcast a 1D array along the second minor dimension. Pass dim=-1 to bitcast along the minormost dimension.",
        ));
    }
    let ndim_isize = ndim as isize;
    if dim < -ndim_isize || dim >= ndim_isize {
        return Err(value_error(format!(
            "axis {dim} is out of bounds for array of dimension {ndim}"
        )));
    }
    let dim = if dim < 0 {
        (dim + ndim_isize) as usize
    } else {
        dim as usize
    };
    if dim + 2 < ndim {
        return Err(value_error(format!(
            "Cannot bitcast along a dimension other than the second minor or the minormost one: dim={dim}, x.ndim={ndim}"
        )));
    }
    Ok(dim)
}

fn bitwidths(x_dtype: DType, ty: DType) -> Result<(u16, u16), CoreIrError> {
    let src = itemsize_bits(x_dtype).map_err(|err| value_error(err.to_string()))?;
    let dst = itemsize_bits(ty).map_err(|err| value_error(err.to_string()))?;
    Ok((src, dst))
}

/// Source `_bitcast_abstract_eval`: scales `dim` by the bitwidth ratio.
pub fn bitcast_abstract_eval(
    x_shape: &[usize],
    x_dtype: DType,
    ty: DType,
    dim: usize,
) -> Result<Vec<usize>, CoreIrError> {
    let (src_bitwidth, dst_bitwidth) = bitwidths(x_dtype, ty)?;
    let mut shape = x_shape.to_vec();
    let src_bitwidth = usize::from(src_bitwidth);
    let dst_bitwidth = usize::from(dst_bitwidth);
    if shape[dim] * src_bitwidth % dst_bitwidth != 0 {
        return Err(value_error(format!(
            "dim {dim} of size {} cannot be perfectly packed or unpacked from {x_dtype} to {ty}",
            shape[dim]
        )));
    }
    shape[dim] = shape[dim] * src_bitwidth / dst_bitwidth;
    Ok(shape)
}

/// Source `roll` argument validation.
pub fn validate_roll(
    ndim: usize,
    shift: Option<i64>,
    axis: isize,
    stride: Option<i64>,
    stride_axis: Option<isize>,
) -> Result<(), CoreIrError> {
    if let Some(shift) = shift
        && shift < 0
    {
        return Err(value_error("shift must be non-negative."));
    }
    let ndim_isize = ndim as isize;
    if axis < 0 || axis >= ndim_isize {
        return Err(value_error("axis is out of range."));
    }
    if stride.is_some() != stride_axis.is_some() {
        return Err(value_error(
            "stride and stride_axis must be both specified or not.",
        ));
    }
    if let (Some(stride), Some(stride_axis)) = (stride, stride_axis) {
        if stride < 0 {
            return Err(value_error("stride must be non-negative."));
        }
        if stride_axis < 0 || stride_axis >= ndim_isize {
            return Err(value_error("stride_axis is out of range"));
        }
        if axis == stride_axis {
            return Err(value_error("expected axis and stride_axis are different."));
        }
    }
    Ok(())
}

/// Source `_roll_abstract_eval`: the ref type is unchanged.
pub fn roll_abstract_eval(
    x: &crate::_src::core::AbstractValueRef,
) -> crate::_src::core::AbstractValueRef {
    x.clone()
}

/// Source `AsyncCopyDescriptor.__post_init__` contract.
pub fn validate_async_copy_descriptor(
    has_device_id: bool,
    has_src_semaphore: bool,
    has_dst_semaphore: bool,
) -> Result<(), CoreIrError> {
    if has_device_id && (!has_src_semaphore || !has_dst_semaphore) {
        return Err(value_error(
            "Both `src_sem` and `dst_sem` (`sem`) must be set when `device_id` is set.",
        ));
    }
    Ok(())
}

/// Source `AsyncCopyDescriptor.wait_send` guard.
pub fn validate_async_wait_send(is_remote: bool) -> Result<(), CoreIrError> {
    if !is_remote {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            "Cannot `wait_send` on a local copy. Use `wait_read()` to await `src_ref` read, or `wait()` to also await the write to `dst_ref`.",
        )));
    }
    Ok(())
}

/// Source `request_p_state` validation.
pub fn validate_request_p_state(p_state: i64) -> Result<(), CoreIrError> {
    if p_state < 0 {
        return Err(value_error(format!(
            "p_state must be non-negative, got {p_state}"
        )));
    }
    Ok(())
}

/// Source `stochastic_round` abstract-evaluation contract.
pub fn validate_stochastic_round(
    x_shape: &[usize],
    random_bits_shape: &[usize],
    random_bits_dtype: DType,
) -> Result<(), CoreIrError> {
    if random_bits_shape != x_shape {
        return Err(value_error(format!(
            "The shape of `random_bits` must match the shape of `x` for stochastic_round, but got {random_bits_shape:?} and {x_shape:?}"
        )));
    }
    if random_bits_dtype != DType::Uint32 {
        return Err(value_error(format!(
            "The dtype of `random_bits` must be uint32 for stochastic_round, but got {random_bits_dtype}"
        )));
    }
    Ok(())
}

fn packing_factor(unpacked_dtype: DType, packed_dtype: DType) -> Result<usize, CoreIrError> {
    let unpacked =
        usize::from(itemsize_bits(unpacked_dtype).map_err(|err| value_error(err.to_string()))?);
    let packed =
        usize::from(itemsize_bits(packed_dtype).map_err(|err| value_error(err.to_string()))?);
    if unpacked % packed != 0 {
        return Err(value_error(format!(
            "Unpacked bitwidth must be a multiple of packed bitwidth, got {unpacked} and {packed}"
        )));
    }
    Ok(unpacked / packed)
}

/// Source `_pack_elementwise_abstract_eval` contract.
pub fn validate_pack_elementwise(
    source_shapes: &[&[usize]],
    source_dtypes: &[DType],
    packed_dtype: DType,
) -> Result<usize, CoreIrError> {
    if source_shapes.is_empty() {
        return Err(value_error("At least one source is required"));
    }
    if source_shapes.len() != source_dtypes.len() {
        return Err(value_error(
            "The number of sources must match the number of dtypes",
        ));
    }
    let shape = source_shapes[0];
    let dtype = source_dtypes[0];
    if source_shapes.iter().any(|candidate| *candidate != shape) {
        return Err(value_error("All sources must have the same shape"));
    }
    if source_dtypes.iter().any(|candidate| *candidate != dtype) {
        return Err(value_error("All sources must have the same dtype"));
    }
    let supported = (dtype == DType::Float32 && packed_dtype == DType::Bfloat16)
        || (matches!(
            dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) && matches!(
            packed_dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ));
    if !supported {
        return Err(value_error(format!(
            "Only f32 -> bf16 and int -> int are supported. Got {dtype} and {packed_dtype}"
        )));
    }
    let factor = packing_factor(dtype, packed_dtype)?;
    if source_shapes.len() != factor {
        return Err(value_error(format!(
            "The number of sources must match the packing factor ({factor}), got {}",
            source_shapes.len()
        )));
    }
    Ok(factor)
}

/// Source `_unpack_elementwise_abstract_eval` contract.
pub fn validate_unpack_elementwise(
    x_dtype: DType,
    packed_dtype: DType,
    unpacked_dtype: DType,
    index: isize,
) -> Result<usize, CoreIrError> {
    if itemsize_bits(x_dtype).ok() != itemsize_bits(unpacked_dtype).ok() {
        return Err(value_error(format!(
            "The bitwidth of `x` must match the bitwidth of `unpacked_dtype` for unpack_elementwise, but got {x_dtype} and {unpacked_dtype}"
        )));
    }
    let factor = packing_factor(unpacked_dtype, packed_dtype)? as isize;
    if index < 0 || index >= factor {
        return Err(value_error(format!(
            "Index {index} is out of bounds for packing factor {factor}"
        )));
    }
    Ok(factor as usize)
}

/// Source `_trace_value_abstract_eval` contract.
pub fn validate_trace_value(shape: &[usize], dtype: DType) -> Result<(), CoreIrError> {
    if !shape.is_empty() {
        return Err(value_error(format!(
            "trace_value requires a scalar value, got shape {shape:?}"
        )));
    }
    if !matches!(dtype, DType::Int32 | DType::Float32) {
        return Err(value_error(format!(
            "trace_value requires i32 or f32, got {dtype}"
        )));
    }
    Ok(())
}

/// Source `with_memory_space_constraint` accepted TPU spaces.
pub fn validate_memory_space_constraint(space: Option<MemorySpace>) -> Result<(), CoreIrError> {
    if matches!(
        space,
        Some(MemorySpace::VmemShared | MemorySpace::Cmem | MemorySpace::Semaphore)
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "with_memory_space_constraint only supports HBM, VMEM, SMEM, and HOST.",
        )));
    }
    Ok(())
}

/// Native primitive lowering remains a provider boundary.
pub fn primitive_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
