//! Port of `jax/_src/numpy/sorting.py` (`sort` and `argsort`).

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, num_to_i128, storage_to_nums};
use crate::_src::lax::lax;

use super::lax_numpy::{canonicalize_axis, ndarray_host, host_shape, ravel, shape_error};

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

/// `jnp.lexsort`: lexicographic sort over a sequence of keys.
///
/// The last key is the primary key (NumPy convention), implemented by sorting
/// with the reversed key order and `num_keys = keys.len()`. The source's
/// `batch_size` only bounds program size on accelerators, so the host path
/// always sorts all keys at once; it still validates `batch_size > 0`.
pub fn lexsort(
    keys: &[CoreIrValue],
    axis: isize,
    batch_size: usize,
) -> Result<CoreIrValue, CoreIrError> {
    if batch_size == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "lexsort: batch_size must be positive, got 0".to_string(),
        )));
    }
    if keys.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            "need sequence of keys with len > 0 in lexsort".to_string(),
        )));
    }
    let shape = host_shape(&keys[0])?;
    if keys
        .iter()
        .any(|key| host_shape(key).unwrap_or_default() != shape)
    {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "all keys need to be the same shape".to_string(),
        )));
    }
    if shape.is_empty() {
        return Ok(std::sync::Arc::new(
            NdArrayValue::from_vec_i32(vec![0])
                .reshape(&[])
                .map_err(|error| shape_error(error.to_string()))?,
        ) as CoreIrValue);
    }
    let axis = canonicalize_axis(axis, shape.len())?;
    let iota = lax::iota(DType::Int32, &shape, axis)?;
    let mut operands: Vec<CoreIrValue> = keys.iter().rev().cloned().collect();
    operands.push(iota);
    let mut sorted = lax::sort(&operands, axis as isize, true, keys.len())?;
    Ok(sorted.pop().expect("lexsort returns the index operand"))
}

/// `jnp.searchsorted` (default `method="scan"` semantics).
///
/// `sorter` selects the ordering of `a`; the returned indices are positions in
/// `a`. The comparison uses the sort total order (NaNs sort last).
pub fn searchsorted(
    a: &CoreIrValue,
    v: &CoreIrValue,
    side: &str,
    sorter: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    let array = ndarray_host(a)?;
    if array.shape().len() != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            "a should be 1-dimensional".to_string(),
        )));
    }
    if !matches!(side, "left" | "right") {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::ValueError,
            format!("invalid argument side='{side}', expected 'left' or 'right'"),
        )));
    }
    let sorter_array = sorter.map(ndarray_host).transpose()?;
    if let Some(sorter_array) = &sorter_array {
        if sorter_array.shape() != array.shape() {
            return Err(CoreIrError::Source(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                "searchsorted: sorter must have the same shape as a".to_string(),
            )));
        }
        if !matches!(
            sorter_array.dtype(),
            DType::Int8
                | DType::Int16
                | DType::Int32
                | DType::Int64
                | DType::Uint8
                | DType::Uint16
                | DType::Uint32
                | DType::Uint64
        ) {
            return Err(CoreIrError::Source(SourceError::new(
                crate::_src::core::SourceErrorClass::TypeError,
                "searchsorted: sorter must contain integer indices".to_string(),
            )));
        }
    }
    let order: Vec<usize> = match sorter {
        Some(sorter) => storage_to_nums(ndarray_host(sorter)?.storage())
            .into_iter()
            .map(num_to_i128)
            .map(|value| {
                if value < 0 || value >= array.shape()[0] as i128 {
                    Err(CoreIrError::Source(SourceError::new(
                        crate::_src::core::SourceErrorClass::ValueError,
                        format!(
                            "searchsorted: sorter index {value} is out of bounds for length {}",
                            array.shape()[0]
                        ),
                    )))
                } else {
                    Ok(value as usize)
                }
            })
            .collect::<Result<_, _>>()?,
        None => (0..array.shape()[0]).collect(),
    };
    let ordered: Vec<crate::_src::ndarray_host::Num> = storage_to_nums(array.storage());
    let queries = storage_to_nums(ndarray_host(v)?.storage());
    let mut results = Vec::with_capacity(queries.len());
    for query in queries {
        let mut position = 0usize;
        for &source in &order {
            let ordering = crate::_src::ndarray_host::num_compare(ordered[source], query);
            let take = match side {
                "left" => ordering == std::cmp::Ordering::Less,
                _ => ordering != std::cmp::Ordering::Greater,
            };
            if !take {
                break;
            }
            position += 1;
        }
        results.push(position);
    }
    let output = NdArrayValue::from_vec_i32(results.iter().map(|&value| value as i32).collect());
    let out_shape = host_shape(v)?;
    let reshaped = output
        .reshape(
            &out_shape
                .iter()
                .map(|&dim| dim as isize)
                .collect::<Vec<_>>(),
        )
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(reshaped) as CoreIrValue)
}

/// `jnp.partition`: return a partitioned copy of an array along `axis` (reuses `sort`).
pub fn partition(a: &CoreIrValue, kth: isize, axis: isize) -> Result<CoreIrValue, CoreIrError> {
    if matches!(
        ndarray_host(a)?.dtype(),
        DType::Complex64 | DType::Complex128
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::NotImplementedError,
            "jnp.partition for complex dtype is not implemented.".to_string(),
        )));
    }
    let shape = host_shape(a)?;
    let axis_idx = canonicalize_axis(axis, shape.len())?;
    canonicalize_axis(kth, shape[axis_idx])?;
    sort(a, Some(axis), true, false)
}

/// `jnp.argpartition`: return indices that would partition an array along `axis` (reuses `argsort`).
pub fn argpartition(a: &CoreIrValue, kth: isize, axis: isize) -> Result<CoreIrValue, CoreIrError> {
    if matches!(
        ndarray_host(a)?.dtype(),
        DType::Complex64 | DType::Complex128
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            crate::_src::core::SourceErrorClass::NotImplementedError,
            "jnp.argpartition for complex dtype is not implemented.".to_string(),
        )));
    }
    let shape = host_shape(a)?;
    let axis_idx = canonicalize_axis(axis, shape.len())?;
    canonicalize_axis(kth, shape[axis_idx])?;
    argsort(a, Some(axis), true, false)
}
