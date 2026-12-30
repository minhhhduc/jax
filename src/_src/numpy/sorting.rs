//! Port of `jax/_src/numpy/sorting.py` (`sort` and `argsort`).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;
use crate::_src::ndarray_host::{NdArrayStorage, NdArrayValue};

use super::lax_numpy::{
    astype, canonicalize_axis, host_shape, is_dynamic_tracer, ravel, reshape, shape_error,
    value_dtype,
};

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
/// `jnp.searchsorted`: binary/compare-all insertion positions into sorted 1-D
/// `a` (`jax/_src/numpy/hijax.py::_searchsorted_compare_all_impl`).
/// The comparison uses the sort total order (NaNs sort last).
pub fn searchsorted(
    a: &CoreIrValue,
    v: &CoreIrValue,
    side: &str,
    sorter: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = host_shape(a)?;
    if a_shape.len() != 1 {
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
    let n = a_shape[0];
    let v_shape = host_shape(v)?;
    let m: usize = v_shape.iter().product();

    let ordered = if let Some(s) = sorter {
        let s_shape = host_shape(s)?;
        let s_dt = value_dtype(s)?;
        if s_shape != a_shape {
            return Err(CoreIrError::Source(SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                "searchsorted: sorter must have the same shape as a".to_string(),
            )));
        }
        if !matches!(
            s_dt,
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
        if n > 0 && !is_dynamic_tracer(s) {
            let s_i64 = if s_dt == DType::Int64 {
                Arc::clone(s)
            } else {
                astype(s, DType::Int64)?
            };
            let zero = lax::broadcast_in_dim(
                &(Arc::new(
                    NdArrayValue::from_storage(vec![], NdArrayStorage::I64(vec![0]))
                        .expect("scalar i64"),
                ) as CoreIrValue),
                &[n],
                &[],
            )?;
            let limit = lax::broadcast_in_dim(
                &(Arc::new(
                    NdArrayValue::from_storage(vec![], NdArrayStorage::I64(vec![n as i64]))
                        .expect("scalar i64"),
                ) as CoreIrValue),
                &[n],
                &[],
            )?;
            let oob = lax::reduce_or(
                &lax::bitwise_or(&lax::lt(&s_i64, &zero)?, &lax::ge(&s_i64, &limit)?)?,
                &[0],
            )?;
            if let Ok(arr) = crate::_src::lax::eval::value_as_ndarray_host(&oob) {
                if matches!(arr.storage(), NdArrayStorage::Bool(vals) if vals.first() == Some(&true))
                {
                    return Err(CoreIrError::Source(SourceError::new(
                        crate::_src::core::SourceErrorClass::ValueError,
                        format!("searchsorted: sorter index is out of bounds for length {n}"),
                    )));
                }
            }
        }
        if n == 0 {
            Arc::clone(a)
        } else {
            let idx = reshape(&astype(s, DType::Int32)?, &[n as isize, 1])?;
            let dnums = crate::_src::lax::lax::GatherDimensionNumbers {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                operand_batching_dims: vec![],
                start_indices_batching_dims: vec![],
                start_index_map: vec![0],
            };
            lax::gather(
                a,
                &idx,
                dnums,
                &[1],
                crate::_src::lax::lax::GatherScatterMode::PromiseInBounds,
            )?
        }
    } else {
        Arc::clone(a)
    };

    if n == 0 || m == 0 {
        return super::array_creation::zeros(&v_shape, DType::Int32);
    }

    let v_flat = ravel(v)?;
    let (a_prom, v_prom) = super::lax_numpy::promote_binary_args(&ordered, &v_flat)?;
    let dt = value_dtype(&a_prom)?;
    let a_b = lax::broadcast_in_dim(&a_prom, &[n, m], &[0])?;
    let v_b = lax::broadcast_in_dim(&v_prom, &[n, m], &[1])?;

    let cmp = if matches!(dt, DType::Float32 | DType::Float64 | DType::Float16 | DType::Bfloat16) {
        let a_nan = lax::ne(&a_b, &a_b)?;
        let v_nan = lax::ne(&v_b, &v_b)?;
        let finite_lt_nan = lax::bitwise_and(&lax::not(&a_nan)?, &v_nan)?;
        if side == "left" {
            lax::bitwise_or(&finite_lt_nan, &lax::lt(&a_b, &v_b)?)?
        } else {
            lax::bitwise_or(
                &lax::bitwise_or(&finite_lt_nan, &lax::le(&a_b, &v_b)?)?,
                &lax::bitwise_and(&a_nan, &v_nan)?,
            )?
        }
    } else if side == "left" {
        lax::lt(&a_b, &v_b)?
    } else {
        lax::le(&a_b, &v_b)?
    };
    let counts = lax::reduce_sum(&astype(&cmp, DType::Int32)?, &[0])?;
    let out_dims: Vec<isize> = v_shape.iter().map(|&d| d as isize).collect();
    reshape(&counts, &out_dims)
}

/// `jnp.partition`: return a partitioned copy of an array along `axis` (reuses `sort`).
pub fn partition(a: &CoreIrValue, kth: isize, axis: isize) -> Result<CoreIrValue, CoreIrError> {
    if matches!(value_dtype(a)?, DType::Complex64 | DType::Complex128) {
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
    if matches!(value_dtype(a)?, DType::Complex64 | DType::Complex128) {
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
