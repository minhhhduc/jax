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
    let ax = if axis < 0 { (axis + ndim_i) as usize } else { axis as usize };
    let mut reps = vec![1usize; ndim];
    reps[ax] = repeats;
    Ok(reps)
}

use crate::_src::dtypes::{DType, itemsize_bits};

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
    let dim = if dim < 0 { (dim + ndim_isize) as usize } else { dim as usize };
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
