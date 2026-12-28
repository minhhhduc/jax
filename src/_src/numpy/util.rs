//! Port of `jax/_src/numpy/util.py` (shape and axis normalization helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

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

/// Computes a NumPy-compatible broadcast shape for a sequence of shapes.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>, CoreIrError> {
    let Some(first) = shapes.first() else {
        return Ok(Vec::new());
    };
    let mut result = first.to_vec();
    for shape in &shapes[1..] {
        result = crate::_src::ndarray_host::broadcast_shapes(&result, shape).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?;
    }
    Ok(result)
}

/// Computes a shape size without allowing `usize` overflow.
pub fn checked_shape_size(shape: &[usize]) -> Result<usize, CoreIrError> {
    shape.iter().try_fold(1usize, |size, &dimension| {
        size.checked_mul(dimension).ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("shape size overflows usize: {shape:?}"),
            ))
        })
    })
}

/// Exact upstream `_rank_promotion_warning_or_error` message for `raise` mode.
pub fn rank_promotion_error(fun_name: &str, shapes: &[&[usize]]) -> CoreIrError {
    let joined = shapes
        .iter()
        .map(|s| format!("{s:?}"))
        .collect::<Vec<_>>()
        .join(" ");
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!(
            "Operands could not be broadcast together for {fun_name} on shapes {joined} \
and with the config option jax_numpy_rank_promotion='raise'. \
For more information, see https://docs.jax.dev/en/latest/101/rank_promotion_warning.html."
        ),
    ))
}

/// Exact upstream `_ref_arg_error` message.
pub fn ref_arg_error(fun_name: &str, ref_type: &str, pos: Option<usize>) -> CoreIrError {
    let where_str = pos.map_or_else(String::new, |p| format!(" at position {p}"));
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        format!(
            "{fun_name} got a Ref of type {ref_type}{where_str}, but a Ref \
can't be passed where an array is expected. Did you forget to read its value with `ref[...]`?"
        ),
    ))
}

/// Checks that none of the dtypes is `float0` (matches `check_no_float0s`).
pub fn check_no_float0s(fun_name: &str, dtypes: &[DType]) -> Result<(), CoreIrError> {
    if dtypes.contains(&DType::Float0) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Called {fun_name} with a float0 array. \
float0s do not support any operations by design because they are not compatible with non-trivial vector spaces."
            ),
        )));
    }
    Ok(())
}
