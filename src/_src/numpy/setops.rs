//! Port of `jax/_src/numpy/setops.py` `unique` family (host arrays).
//!
//! The implementation mirrors `_unique`/`_unique_sorted_mask`: lexicographically
//! sort slices along the axis with `lax.sort`, build the "new value" mask,
//! then derive values, first indices, inverse indices and counts.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage, Num, nums_to_storage, storage_to_nums};
use crate::_src::lax::lax;

use super::lax_numpy::{canonicalize_axis, shape_error};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// `lax.ne` with the `equal_nan` adjustment from `_unique_sorted_mask`.
fn nums_equal(left: Num, right: Num, equal_nan: bool) -> bool {
    match (left, right) {
        (Num::I(a), Num::I(b)) => a == b,
        (Num::U(a), Num::U(b)) => a == b,
        (Num::F(a), Num::F(b)) => (a == b) || (equal_nan && a.is_nan() && b.is_nan()),
        (Num::C(are, aim), Num::C(bre, bim)) => {
            let re_equal = (are == bre) || (equal_nan && are.is_nan() && bre.is_nan());
            let im_equal = (aim == bim) || (equal_nan && aim.is_nan() && bim.is_nan());
            re_equal && im_equal
        }
        (a, b) => crate::_src::host_array::num_to_f64(a) == crate::_src::host_array::num_to_f64(b),
    }
}

struct UniqueSorted {
    /// Sorted slices, shape `[size, rest]`.
    aux: HostArray,
    /// `true` where a slice differs from its predecessor (first entry is true).
    mask: Vec<bool>,
    /// Permutation that sorts `aux` back to the input order.
    perm: Vec<usize>,
}

fn unique_sorted(
    ar: &HostArray,
    axis: usize,
    equal_nan: bool,
) -> Result<UniqueSorted, CoreIrError> {
    let shape = ar.shape().to_vec();
    let rank = shape.len();
    let size = shape[axis];
    let rest: usize = shape
        .iter()
        .enumerate()
        .filter(|(dim, _)| *dim != axis)
        .map(|(_, &dim)| dim)
        .product();

    let mut order: Vec<usize> = vec![axis];
    order.extend((0..rank).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }
    let front = ar
        .transpose(Some(&order))
        .map_err(|error| shape_error(error.to_string()))?
        .reshape(&[size as isize, rest as isize])
        .map_err(|error| shape_error(error.to_string()))?;

    // Lexicographic sort of each column (`num_keys = rest`), carrying the
    // original row indices so the permutation is recoverable.
    let mut operands = Vec::with_capacity(rest + 1);
    for column in 0..rest {
        let slice = front
            .take(&[column as i64], 1)
            .and_then(|selected| selected.reshape(&[size as isize]))
            .map_err(|error| shape_error(error.to_string()))?;
        operands.push(Arc::new(slice) as CoreIrValue);
    }
    let iota = lax::iota(DType::Int32, &[size], 0)?;
    operands.push(iota);
    let sorted = lax::sort(&operands, 0, true, rest.max(1))?;
    let mut sorted_columns = Vec::with_capacity(rest);
    for value in sorted.iter().take(rest) {
        sorted_columns.push(
            value
                .as_ref()
                .downcast_ref::<HostArray>()
                .ok_or_else(|| value_error("sort returned a non-host array"))?
                .clone(),
        );
    }
    let iota_sorted = sorted[rest]
        .as_ref()
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("sort returned a non-host array"))?
        .clone();
    let perm: Vec<usize> = match iota_sorted.storage() {
        HostStorage::I32(values) => values.iter().map(|&value| value as usize).collect(),
        other => panic!("sort iota returned unexpected storage {other:?}"),
    };

    // Reassemble the sorted slices as `[size, rest]`.
    let mut columns = Vec::with_capacity(rest);
    for column in &sorted_columns {
        columns.push(
            column
                .reshape(&[size as isize, 1])
                .map_err(|error| shape_error(error.to_string()))?,
        );
    }
    let aux = if rest == 0 {
        HostArray::zeros(vec![size, 0], ar.dtype()).map_err(|error| shape_error(error.to_string()))?
    } else {
        HostArray::concatenate(&columns, 1).map_err(|error| shape_error(error.to_string()))?
    };

    let values: Vec<Num> = storage_to_nums(aux.storage());
    let mut mask = vec![false; size];
    if size > 0 {
        mask[0] = true;
        for row in 1..size {
            let mut differs = false;
            for column in 0..rest {
                if !nums_equal(
                    values[row * rest + column],
                    values[(row - 1) * rest + column],
                    equal_nan,
                ) {
                    differs = true;
                    break;
                }
            }
            mask[row] = differs;
        }
    }
    Ok(UniqueSorted { aux, mask, perm })
}

fn i32_array(values: Vec<i32>) -> CoreIrValue {
    Arc::new(HostArray::from_vec_i32(values)) as CoreIrValue
}

fn restore_axis(
    values: HostArray,
    axis: usize,
    rank: usize,
    front_shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    // `values` is `[count, rest]`; restore to `front_shape` with `axis` first,
    // then undo the transpose.
    let mut order: Vec<usize> = vec![axis];
    order.extend((0..rank).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; rank];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }
    // `values` is axis-first (`[count, rest...]`); reshape to that layout
    // before transposing back to the original axis order.
    let mut axis_first = vec![values.shape()[0]];
    axis_first.extend(
        front_shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != axis)
            .map(|(_, &dim)| dim),
    );
    let values = values
        .reshape(
            &axis_first
                .iter()
                .map(|&dim| dim as isize)
                .collect::<Vec<_>>(),
        )
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(Arc::new(
        values
            .transpose(Some(&inverse))
            .map_err(|error| shape_error(error.to_string()))?,
    ) as CoreIrValue)
}

/// `jnp.unique` result components; `None` marks an unrequested optional output.
pub struct UniqueResult {
    pub values: CoreIrValue,
    pub indices: Option<CoreIrValue>,
    pub inverse: Option<CoreIrValue>,
    pub counts: Option<CoreIrValue>,
}

/// `jnp.unique`.
#[allow(clippy::too_many_arguments)]
pub fn unique(
    ar: &CoreIrValue,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    axis: Option<isize>,
    equal_nan: bool,
    size: Option<usize>,
    fill_value: Option<&CoreIrValue>,
) -> Result<UniqueResult, CoreIrError> {
    let input = (&**ar as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("unique expects a host array"))?
        .clone();
    let original_shape = input.shape().to_vec();
    let (array, axis_index) = match axis {
        None => (
            input
                .reshape(&[-1])
                .map_err(|error| shape_error(error.to_string()))?,
            0usize,
        ),
        Some(axis) => {
            let rank = original_shape.len();
            (input.clone(), canonicalize_axis(axis, rank)?)
        }
    };
    let shape = array.shape().to_vec();
    let size_axis = shape[axis_index];

    if size_axis == 0 && size.unwrap_or(0) != 0 && fill_value.is_none() {
        return Err(value_error(
            "jnp.unique: for zero-sized input with nonzero size argument, fill_value must be \
             specified",
        ));
    }

    let UniqueSorted { aux, mask, perm } = unique_sorted(&array, axis_index, equal_nan)?;
    let unique_positions: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(index, &set)| set.then_some(index))
        .collect();
    let limit = size
        .unwrap_or(unique_positions.len())
        .min(unique_positions.len());
    let chosen: Vec<usize> = match (size, fill_value) {
        (Some(size), None) if size_axis > 0 => (0..size)
            .map(|i| unique_positions.get(i).copied().unwrap_or(0))
            .collect(),
        _ => unique_positions[..limit].to_vec(),
    };

    let take_rows = |rows: &[i64]| -> Result<HostArray, CoreIrError> {
        aux.take(rows, 0)
            .map_err(|error| shape_error(error.to_string()))
    };
    let rows: Vec<i64> = chosen.iter().map(|&index| index as i64).collect();
    let mut values = if aux.size() == 0 {
        aux.clone()
    } else if rows.is_empty() {
        HostArray::zeros(vec![0, aux.shape()[1]], aux.dtype())
            .map_err(|error| shape_error(error.to_string()))?
    } else {
        take_rows(&rows)?
    };

    // Optional padding to `size` when a fill value is supplied.
    if let (Some(size), Some(fill)) = (size, fill_value) {
        let rest = aux.shape()[1];
        let fill = (&**fill as &dyn std::any::Any)
            .downcast_ref::<HostArray>()
            .ok_or_else(|| value_error("unique fill_value must be a host array"))?
            .cast(aux.dtype())
            .map_err(|error| shape_error(error.to_string()))?;
        let present = values.shape()[0];
        if present < size {
            let padding = fill
                .broadcast_to(&[size - present, rest])
                .map_err(|error| shape_error(error.to_string()))?;
            values = if present == 0 {
                padding
            } else {
                HostArray::concatenate(&[values, padding], 0)
                    .map_err(|error| shape_error(error.to_string()))?
            };
        }
    }

    let values = restore_axis(values, axis_index, shape.len(), &shape)?;

    let indices = return_index.then(|| {
        i32_array(
            chosen
                .iter()
                .map(|&position| perm[position] as i32)
                .collect(),
        )
    });

    let inverse = if return_inverse {
        let mut imask = Vec::with_capacity(mask.len());
        let mut running = 0i32;
        for (index, &set) in mask.iter().enumerate() {
            if set {
                running += 1;
            }
            imask.push(if index == 0 { 0 } else { running - 1 });
        }
        let mut inverse = vec![0i32; mask.len()];
        for (position, &source) in perm.iter().enumerate() {
            inverse[source] = imask[position];
        }
        let inverse_array = HostArray::from_vec_i32(inverse);
        let reshaped = match axis {
            None => inverse_array
                .reshape(
                    &original_shape
                        .iter()
                        .map(|&dim| dim as isize)
                        .collect::<Vec<_>>(),
                )
                .map_err(|error| shape_error(error.to_string()))?,
            Some(_) => inverse_array,
        };
        Some(Arc::new(reshaped) as CoreIrValue)
    } else {
        None
    };

    let counts = if return_counts {
        if size_axis == 0 {
            Some(i32_array(Vec::new()))
        } else {
            match size {
                None => {
                    let mut idx: Vec<i64> =
                        unique_positions.iter().map(|&index| index as i64).collect();
                    idx.push(mask.len() as i64);
                    let mut counts = Vec::with_capacity(idx.len().saturating_sub(1));
                    for window in idx.windows(2) {
                        counts.push((window[1] - window[0]) as i32);
                    }
                    Some(i32_array(counts))
                }
                Some(size) => {
                    let mut idx: Vec<i64> = Vec::with_capacity(size + 1);
                    for index in 0..=size {
                        idx.push(unique_positions.get(index).map(|&p| p as i64).unwrap_or(0));
                    }
                    for slot in idx.iter_mut().skip(1) {
                        if *slot == 0 {
                            *slot = mask.len() as i64;
                        }
                    }
                    let mut counts = Vec::with_capacity(size);
                    for window in idx.windows(2) {
                        counts.push((window[1] - window[0]).max(0) as i32);
                    }
                    Some(i32_array(counts))
                }
            }
        }
    } else {
        None
    };

    Ok(UniqueResult {
        values,
        indices,
        inverse,
        counts,
    })
}

fn host_array_from_value(v: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    v.as_ref()
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn sorted_unique_f64(v: &CoreIrValue) -> Result<Vec<f64>, CoreIrError> {
    let arr = host_array_from_value(v)?;
    let mut vals: Vec<f64> = storage_to_nums(arr.storage())
        .into_iter()
        .map(crate::_src::host_array::num_to_f64)
        .collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    vals.dedup_by(|a, b| a.to_bits() == b.to_bits() || (*a == *b));
    Ok(vals)
}

fn sorted_unique_c64(v: &CoreIrValue) -> Result<Vec<(f64, f64)>, CoreIrError> {
    let arr = host_array_from_value(v)?;
    let mut vals: Vec<(f64, f64)> = storage_to_nums(arr.storage())
        .into_iter()
        .map(|n| match n {
            Num::C(re, im) => (re, im),
            other => (crate::_src::host_array::num_to_f64(other), 0.0),
        })
        .collect();
    vals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    vals.dedup_by(|a, b| {
        (a.0.to_bits() == b.0.to_bits() || a.0 == b.0)
            && (a.1.to_bits() == b.1.to_bits() || a.1 == b.1)
    });
    Ok(vals)
}

fn setop_dtype(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<DType, CoreIrError> {
    let left = host_array_from_value(ar1)?.dtype();
    let right = host_array_from_value(ar2)?.dtype();
    if left == right {
        Ok(left)
    } else if matches!(left, DType::Complex128) || matches!(right, DType::Complex128) {
        Ok(DType::Complex128)
    } else if matches!(left, DType::Complex64) || matches!(right, DType::Complex64) {
        if matches!(left, DType::Float64) || matches!(right, DType::Float64) {
            Ok(DType::Complex128)
        } else {
            Ok(DType::Complex64)
        }
    } else if matches!(left, DType::Float64) || matches!(right, DType::Float64) {
        Ok(DType::Float64)
    } else {
        Ok(DType::Float32)
    }
}

fn numeric_array(values: Vec<f64>, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let len = values.len();
    let nums: Vec<Num> = values.into_iter().map(Num::F).collect();
    let array = HostArray::from_storage(vec![len], nums_to_storage(&nums, dtype))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(Arc::new(array) as CoreIrValue)
}

fn complex_array(values: Vec<(f64, f64)>, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let len = values.len();
    let nums: Vec<Num> = values.into_iter().map(|(r, i)| Num::C(r, i)).collect();
    let array = HostArray::from_storage(vec![len], nums_to_storage(&nums, dtype))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(Arc::new(array) as CoreIrValue)
}

/// `jnp.union1d`: return the unique, sorted array of values that are in either input array.
pub fn union1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = setop_dtype(ar1, ar2)?;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        let mut vals = sorted_unique_c64(ar1)?;
        vals.extend(sorted_unique_c64(ar2)?);
        vals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        vals.dedup_by(|a, b| {
            (a.0.to_bits() == b.0.to_bits() || a.0 == b.0)
                && (a.1.to_bits() == b.1.to_bits() || a.1 == b.1)
        });
        return complex_array(vals, dtype);
    }
    let mut vals = sorted_unique_f64(ar1)?;
    vals.extend(sorted_unique_f64(ar2)?);
    vals.sort_by(|a, b| a.total_cmp(b));
    vals.dedup_by(|a, b| a.to_bits() == b.to_bits() || (*a == *b));
    numeric_array(vals, dtype)
}

/// `jnp.intersect1d`: return the sorted, unique values that are in both input arrays.
pub fn intersect1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = setop_dtype(ar1, ar2)?;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        let a = sorted_unique_c64(ar1)?;
        let b = sorted_unique_c64(ar2)?;
        let out: Vec<(f64, f64)> = a
            .into_iter()
            .filter(|x| b.iter().any(|y| x.0 == y.0 && x.1 == y.1))
            .collect();
        return complex_array(out, dtype);
    }
    let a = sorted_unique_f64(ar1)?;
    let b = sorted_unique_f64(ar2)?;
    let out: Vec<f64> = a
        .into_iter()
        .filter(|x| b.iter().any(|y| *x == *y))
        .collect();
    numeric_array(out, dtype)
}

/// `jnp.setdiff1d`: return the unique values in `ar1` that are not in `ar2`.
pub fn setdiff1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = host_array_from_value(ar1)?.dtype();
    if matches!(dtype, DType::Complex64 | DType::Complex128)
        || matches!(
            host_array_from_value(ar2)?.dtype(),
            DType::Complex64 | DType::Complex128
        )
    {
        let a = sorted_unique_c64(ar1)?;
        let b = sorted_unique_c64(ar2)?;
        let out: Vec<(f64, f64)> = a
            .into_iter()
            .filter(|x| !b.iter().any(|y| x.0 == y.0 && x.1 == y.1))
            .collect();
        return complex_array(out, dtype);
    }
    let a = sorted_unique_f64(ar1)?;
    let b = sorted_unique_f64(ar2)?;
    let out: Vec<f64> = a
        .into_iter()
        .filter(|x| !b.iter().any(|y| *x == *y))
        .collect();
    numeric_array(out, dtype)
}

/// `jnp.setxor1d`: return the sorted, unique values that are in only one of the input arrays.
pub fn setxor1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = setop_dtype(ar1, ar2)?;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        let a = sorted_unique_c64(ar1)?;
        let b = sorted_unique_c64(ar2)?;
        let mut out = Vec::new();
        for &x in &a {
            if !b.iter().any(|y| x.0 == y.0 && x.1 == y.1) {
                out.push(x);
            }
        }
        for &y in &b {
            if !a.iter().any(|x| x.0 == y.0 && x.1 == y.1) {
                out.push(y);
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        return complex_array(out, dtype);
    }
    let a = sorted_unique_f64(ar1)?;
    let b = sorted_unique_f64(ar2)?;
    let mut out = Vec::new();
    for &x in &a {
        if !b.iter().any(|y| x == *y) {
            out.push(x);
        }
    }
    for &y in &b {
        if !a.iter().any(|x| *x == y) {
            out.push(y);
        }
    }
    out.sort_by(|a, b| a.total_cmp(b));
    numeric_array(out, dtype)
}

/// `jnp.isin`: returns a boolean array of the same shape as `element` indicating membership in `test_elements`.
pub fn isin(
    element: &CoreIrValue,
    test_elements: &CoreIrValue,
    invert: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let el = host_array_from_value(element)?;
    let shape = el.shape().to_vec();
    let is_complex = matches!(el.dtype(), DType::Complex64 | DType::Complex128)
        || matches!(
            host_array_from_value(test_elements)?.dtype(),
            DType::Complex64 | DType::Complex128
        );
    let flags: Vec<bool> = if is_complex {
        let el_vals: Vec<(f64, f64)> = storage_to_nums(el.storage())
            .into_iter()
            .map(|n| match n {
                Num::C(re, im) => (re, im),
                other => (crate::_src::host_array::num_to_f64(other), 0.0),
            })
            .collect();
        let test_vals = sorted_unique_c64(test_elements)?;
        el_vals
            .into_iter()
            .map(|x| {
                let found = test_vals.iter().any(|y| x.0 == y.0 && x.1 == y.1);
                if invert { !found } else { found }
            })
            .collect()
    } else {
        let el_vals: Vec<f64> = storage_to_nums(el.storage())
            .into_iter()
            .map(crate::_src::host_array::num_to_f64)
            .collect();
        let test_vals = sorted_unique_f64(test_elements)?;
        el_vals
            .into_iter()
            .map(|x| {
                let found = test_vals.iter().any(|y| x == *y);
                if invert { !found } else { found }
            })
            .collect()
    };
    let out = HostArray::from_storage(shape, HostStorage::Bool(flags))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(Arc::new(out) as CoreIrValue)
}
