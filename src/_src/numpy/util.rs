//! Port of `jax/_src/numpy/util.py` (shape and axis normalization helpers).

/// Normalizes a potentially negative axis index against `ndim`.
pub fn canonicalize_axis(axis: isize, ndim: usize) -> Result<usize, String> {
    let n = ndim as isize;
    let resolved = if axis < 0 { axis + n } else { axis };
    if resolved < 0 || resolved >= n {
        Err(format!(
            "axis {axis} is out of bounds for array of dimension {ndim}"
        ))
    } else {
        Ok(resolved as usize)
    }
}

/// Computes the element count of a shape slice.
pub fn shape_size(shape: &[usize]) -> usize {
    shape.iter().product()
}
