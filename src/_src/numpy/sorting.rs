//! Port of `jax/_src/numpy/sorting.py` (`sort` and `argsort`).

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;

use super::lax_numpy::{canonicalize_axis, host_shape, ravel};

/// `jnp.sort`.
///
/// `axis=None` flattens first; `descending` reverses the ascending result, so
/// NaNs move to the front, matching `jax.numpy` rather than NumPy.
pub fn sort(
    a: &CoreIrValue,
    axis: Option<isize>,
    stable: bool,
    descending: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let (array, axis) = match axis {
        None => (ravel(a)?, 0usize),
        Some(axis) => {
            let rank = host_shape(a)?.len();
            (std::sync::Arc::clone(a), canonicalize_axis(axis, rank)?)
        }
    };
    let mut sorted = lax::sort(&[array], axis as isize, stable, 1)?
        .pop()
        .expect("sort returns one result");
    if descending {
        sorted = lax::rev(&sorted, &[axis])?;
    }
    Ok(sorted)
}

/// `jnp.argsort`.
pub fn argsort(
    a: &CoreIrValue,
    axis: Option<isize>,
    stable: bool,
    descending: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let (array, axis) = match axis {
        None => (ravel(a)?, 0usize),
        Some(axis) => {
            let rank = host_shape(a)?.len();
            (std::sync::Arc::clone(a), canonicalize_axis(axis, rank)?)
        }
    };
    let shape = host_shape(&array)?;
    let mut iota = lax::iota(DType::Int32, &shape, axis)?;
    let mut array = array;
    if descending && stable {
        array = lax::rev(&array, &[axis])?;
        iota = lax::rev(&iota, &[axis])?;
    }
    let (_, mut indices) = lax::sort_key_val(&array, &iota, axis as isize, stable)?;
    if descending {
        indices = lax::rev(&indices, &[axis])?;
    }
    Ok(indices)
}
