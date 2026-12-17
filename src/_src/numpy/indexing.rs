//! Indexing helpers from jax/_src/numpy/indexing.py.

use super::lax_numpy::{canonicalize_axis, host_array, host_shape, ravel, shape_error};
use crate::_src::core::{CoreIrError, CoreIrValue};

pub fn take(
    x: &CoreIrValue,
    indices: &[i64],
    axis: Option<isize>,
) -> Result<CoreIrValue, CoreIrError> {
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let rank = host_shape(&source)?.len();
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let array = host_array(&source)?
        .take(indices, axis)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}
