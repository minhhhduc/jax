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
