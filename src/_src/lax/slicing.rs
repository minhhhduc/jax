//! Port of `jax/_src/lax/slicing.py` (1-D/N-D slicing index helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Compute a clamped dynamic slice start index matching XLA `DynamicSlice`
/// semantics: `clamp(start, 0, dim_size - slice_size)`.
pub fn clamp_dynamic_slice_start(
    start: isize,
    dim_size: usize,
    slice_size: usize,
) -> Result<usize, CoreIrError> {
    if slice_size > dim_size {
        return Err(value_error(format!(
            "slice_size {slice_size} exceeds dimension size {dim_size}"
        )));
    }
    let max_start = (dim_size - slice_size) as isize;
    Ok(start.clamp(0, max_start) as usize)
}

/// Validate `(start_indices, limit_indices, strides)` for `lax.slice`.
pub fn slice_output_shape(
    shape: &[usize],
    start_indices: &[usize],
    limit_indices: &[usize],
    strides: Option<&[usize]>,
) -> Result<Vec<usize>, CoreIrError> {
    let rank = shape.len();
    if start_indices.len() != rank || limit_indices.len() != rank {
        return Err(value_error(
            "slice start_indices and limit_indices must match operand rank",
        ));
    }
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let s = start_indices[i];
        let l = limit_indices[i];
        let stride = strides.map(|st| st[i]).unwrap_or(1);
        if stride == 0 {
            return Err(value_error("slice stride must be positive"));
        }
        if l > shape[i] || s > l {
            return Err(value_error(format!(
                "invalid slice bounds [{s}..{l}] for dimension size {}",
                shape[i]
            )));
        }
        out.push((l - s).div_ceil(stride));
    }
    Ok(out)
}
