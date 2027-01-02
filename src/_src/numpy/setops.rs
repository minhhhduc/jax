//! Port of `jax/_src/numpy/setops.py`: `unique` plus the `jnp` set operations.
//!
//! Everything is composed from translated lax primitives (`sort`/`lexsort`,
//! `gather`, `scatter`, `slice`, reductions), so results lower through
//! StableHLO/PJRT: `_unique_sorted_mask`/`_unique` are mirrored line for line,
//! and `isin`/`setdiff1d`/`union1d`/`intersect1d`/`setxor1d` follow `_in1d`,
//! `_intersect1d_sorted_mask` and the `flag[1:] & flag[:-1]` selection. The only
//! host reads are the ones the source itself concretizes: the length of a
//! boolean mask, taken from `nonzero` exactly where Python calls
//! `core.concrete_or_error`.
//!
//! Complex scalars are never handed to the backend comparator: sort keys and
//! equality tests split into (imaginary, real) pairs, which is the
//! (real, imaginary) total order NumPy and XLA use.

use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::{DType, DTypeKind};
use crate::_src::lax::lax;
use crate::_src::lax::other::scalar_of_dtype;

use super::array_creation::{empty, full, ones, zeros};
use super::indexing::{diff, nonzero};
use super::lax_numpy::{
    append, astype, binary, canonicalize_axis, concatenate, is_dynamic_tracer, moveaxis,
    promote_binary_args, ravel, reshape, scalar_i32_val, scalar_i64, shape, unary, value_dtype,
    where_,
};
use super::reductions::{all, any, cumsum, sum};
use super::sorting::{lexsort, sort};
use super::ufuncs::isnan;

/// Source `setops.UNIQUE_SIZE_HINT`.
const UNIQUE_SIZE_HINT: &str = "To make jnp.unique() compatible with JIT and other transforms, \
you can specify a concrete value for the size argument, which will determine the output size.";

fn is_complex(dtype: DType) -> bool {
    dtype.kind() == DTypeKind::ComplexFloating
}

/// `lax._const(value, dtype)`.
fn const_scalar(value: f64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    scalar_of_dtype(value, dtype)
}

fn default_int_dtype() -> DType {
    crate::_src::dtypes::default_int_dtype(&crate::_src::abstract_arrays::dtype_config())
}

fn int_scalar(value: i64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    match dtype {
        DType::Int64 => scalar_i64(value),
        DType::Int32 => scalar_i32_val(value as i32),
        _ => const_scalar(value as f64, dtype),
    }
}

fn first_index(mut indexes: Vec<CoreIrValue>) -> Result<CoreIrValue, CoreIrError> {
    if indexes.is_empty() {
        return Err(value_error("nonzero returned no index arrays"));
    }
    Ok(indexes.remove(0))
}

/// `x.at[indices].get(mode="fill", fill_value=fill)` along axis 0: like fancy
/// indexing, except that out-of-bounds (and negative) indices read `fill`.
fn gather_rows(
    rows: &CoreIrValue,
    indices: &CoreIrValue,
    fill: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let rows_shape = shape(rows)?;
    let row_count = rows_shape[0];
    let index_count = shape(indices)?[0];
    let mut out_shape = vec![index_count];
    out_shape.extend_from_slice(&rows_shape[1..]);
    if row_count == 0 {
        return lax::broadcast_in_dim(fill, &out_shape, &[]);
    }
    let idx_dtype = value_dtype(indices)?;
    let zero = int_scalar(0, idx_dtype)?;
    let in_bounds = lax::bitwise_and(
        &lax::ge(indices, &zero)?,
        &lax::lt(indices, &int_scalar(row_count as i64, idx_dtype)?)?,
    )?;
    let clipped = lax::clamp(&zero, indices, &int_scalar(row_count as i64 - 1, idx_dtype)?)?;
    let mut slice_sizes = vec![1usize];
    slice_sizes.extend_from_slice(&rows_shape[1..]);
    let gathered = lax::gather(
        rows,
        &reshape(&clipped, &[index_count as isize, 1])?,
        lax::GatherDimensionNumbers {
            offset_dims: (1..rows_shape.len()).collect(),
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
        },
        &slice_sizes,
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let mask = lax::broadcast_in_dim(&in_bounds, &out_shape, &[0])?;
    where_(
        &mask,
        &gathered,
        &lax::broadcast_in_dim(fill, &out_shape, &[])?,
    )
}

/// `x[start:stop]` along axis 0, keeping the trailing axes intact.
fn slice_rows(x: &CoreIrValue, start: usize, stop: usize) -> Result<CoreIrValue, CoreIrError> {
    let mut limit = shape(x)?;
    limit[0] = stop;
    let mut begin = vec![0usize; limit.len()];
    begin[0] = start;
    lax::slice(x, &begin, &limit, None)
}

/// `x[mask]` for a 1-D `x`: boolean indexing, whose result length the source
/// concretizes as well.
fn mask_select(x: &CoreIrValue, mask: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let indices = first_index(nonzero(mask, None, None)?)?;
    gather_rows(x, &indices, &const_scalar(0.0, value_dtype(x)?)?)
}

/// `isnan`, decomposed for complex operands: the backend comparator only orders
/// real scalars.
fn nan_mask(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !is_complex(value_dtype(x)?) {
        return isnan(x);
    }
    let real_nan = isnan(&unary(lax::real_p(), x)?)?;
    let imag_nan = isnan(&unary(lax::imag_p(), x)?)?;
    binary(lax::or_p(), &real_nan, &imag_nan)
}

/// `lax.ne` for any dtype; complex operands compare both components.
fn values_ne(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !is_complex(value_dtype(x)?) {
        return binary(lax::ne_p(), x, y);
    }
    let real = binary(
        lax::ne_p(),
        &unary(lax::real_p(), x)?,
        &unary(lax::real_p(), y)?,
    )?;
    let imag = binary(
        lax::ne_p(),
        &unary(lax::imag_p(), x)?,
        &unary(lax::imag_p(), y)?,
    )?;
    binary(lax::or_p(), &real, &imag)
}

/// `lax.eq` for any dtype; complex operands compare both components.
fn values_eq(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !is_complex(value_dtype(x)?) {
        return binary(lax::eq_p(), x, y);
    }
    let real = binary(
        lax::eq_p(),
        &unary(lax::real_p(), x)?,
        &unary(lax::real_p(), y)?,
    )?;
    let imag = binary(
        lax::eq_p(),
        &unary(lax::imag_p(), x)?,
        &unary(lax::imag_p(), y)?,
    )?;
    binary(lax::and_p(), &real, &imag)
}

/// Sort keys for one slice column, least significant first. Complex values
/// split into (imaginary, real), i.e. NumPy's ordering, since the backend
/// comparator cannot order complex scalars.
fn column_keys(column: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if !is_complex(value_dtype(column)?) {
        return Ok(vec![CoreIrValue::clone(column)]);
    }
    Ok(vec![
        unary(lax::imag_p(), column)?,
        unary(lax::real_p(), column)?,
    ])
}

/// `lax.sort(x, axis=-1, is_stable=True)` for a 1-D array; complex operands are
/// reordered by the (real, imaginary) key pair.
fn sort_last_axis(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !is_complex(value_dtype(x)?) {
        return sort(x, Some(-1), true, false);
    }
    let n = shape(x)?[0];
    if n == 0 {
        return Ok(CoreIrValue::clone(x));
    }
    let perm = lexsort(&[unary(lax::imag_p(), x)?, unary(lax::real_p(), x)?], -1, 16)?;
    gather_rows(x, &perm, &const_scalar(0.0, value_dtype(x)?)?)
}

/// `_unique_sorted_mask` result: values sorted along axis 0, the "new value"
/// mask, and the sort permutation.
struct SortedMask {
    aux: CoreIrValue,
    mask: CoreIrValue,
    perm: CoreIrValue,
}

/// `_unique_sorted_mask`: lexicographically sort axis-0 slices, then mark where
/// a slice differs from its predecessor.
fn unique_sorted_mask(
    ar: &CoreIrValue,
    axis: usize,
    equal_nan: bool,
) -> Result<SortedMask, CoreIrError> {
    let dtype = value_dtype(ar)?;
    let mut aux = moveaxis(ar, axis as isize, 0)?;
    if is_complex(dtype) {
        // Work around the source's complex-NaN sorting issue: any NaN becomes
        // `nan + 0j` before sorting.
        let nan = const_scalar(f64::NAN, dtype)?;
        aux = where_(&nan_mask(&aux)?, &nan, &aux)?;
    }
    let aux_shape = shape(&aux)?;
    let size = aux_shape[0];
    let rest: usize = aux_shape[1..].iter().product();
    let perm = if rest == 0 {
        // Upstream: empty slices are vacuously equal as in numpy, so keep at most one.
        zeros(&[size.min(1)], default_int_dtype())?
    } else {
        let flat = reshape(&aux, &[size as isize, rest as isize])?;
        let mut keys = Vec::with_capacity(rest);
        // `lexsort(flat.T[::-1])`: the last key is the primary one, so columns are
        // pushed from the least significant to the most significant.
        for column in (0..rest).rev() {
            let values = lax::slice(&flat, &[0, column], &[size, column + 1], None)?;
            keys.extend(column_keys(&reshape(&values, &[size as isize])?)?);
        }
        lexsort(&keys, -1, 16)?
    };
    let aux = gather_rows(&aux, &perm, &const_scalar(0.0, dtype)?)?;
    let aux_shape = shape(&aux)?;
    let slices = aux_shape[0];
    let total: usize = aux_shape.iter().product();
    let mask = if total == 0 {
        zeros(&[slices], DType::Bool)?
    } else {
        let tail = slice_rows(&aux, 1, slices)?;
        let head = slice_rows(&aux, 0, slices - 1)?;
        let mut differs = values_ne(&tail, &head)?;
        let inexact = matches!(
            dtype.kind(),
            DTypeKind::RealFloating | DTypeKind::ComplexFloating
        );
        if equal_nan && inexact {
            // `neq(x, y) = lax.ne(x, y) & ~(isnan(x) & isnan(y))`.
            let both_nan = binary(lax::and_p(), &nan_mask(&tail)?, &nan_mask(&head)?)?;
            differs = binary(lax::and_p(), &differs, &lax::not(&both_nan)?)?;
        }
        // `any(neq(...), tuple(range(1, aux.ndim)))`, folded into `ones(size)[0] = True`.
        let axes: Vec<isize> = (1..aux_shape.len() as isize).collect();
        concatenate(
            &[ones(&[1], DType::Bool)?, any(&differs, Some(&axes), false)?],
            0,
        )?
    };
    Ok(SortedMask { aux, mask, perm })
}

/// `jnp.unique` result components; `None` marks an unrequested optional output.
pub struct UniqueResult {
    pub values: CoreIrValue,
    pub indices: Option<CoreIrValue>,
    pub inverse: Option<CoreIrValue>,
    pub counts: Option<CoreIrValue>,
}

/// `_unique`: values, first indices, inverse indices and counts along `axis`.
#[allow(clippy::too_many_arguments)]
fn unique_axis(
    ar: &CoreIrValue,
    axis: usize,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    equal_nan: bool,
    size: Option<usize>,
    fill_value: Option<&CoreIrValue>,
) -> Result<UniqueResult, CoreIrError> {
    let ar_shape = shape(ar)?;
    let dtype = value_dtype(ar)?;
    let int_dtype = default_int_dtype();
    if ar_shape[axis] == 0 && size.unwrap_or(0) != 0 && fill_value.is_none() {
        return Err(value_error(
            "jnp.unique: for zero-sized input with nonzero size argument, fill_value must be specified",
        ));
    }
    let SortedMask { aux, mask, perm } = unique_sorted_mask(ar, axis, equal_nan)?;
    let aux_shape = shape(&aux)?;
    let aux_size: usize = aux_shape.iter().product();
    let slices = shape(&mask)?[0];
    let ind = match size {
        Some(size) => first_index(nonzero(&mask, Some(size), None)?)?,
        None => {
            // Source `core.concrete_or_error(None, mask, ...)`: the output length
            // must be static, so the mask count is read back here.
            if is_dynamic_tracer(&mask) {
                return Err(value_error(format!(
                    "The error arose in jnp.unique(). {UNIQUE_SIZE_HINT}"
                )));
            }
            first_index(nonzero(&mask, None, None)?)?
        }
    };
    let mut result = if aux_size == 0 {
        aux
    } else {
        gather_rows(&aux, &ind, &const_scalar(0.0, dtype)?)?
    };
    if let (Some(size), Some(fill_value)) = (size, fill_value) {
        let fill = astype(fill_value, value_dtype(&result)?)?;
        let result_shape = shape(&result)?;
        if result_shape[0] == 0 {
            let mut target = vec![size];
            target.extend_from_slice(&result_shape[1..]);
            result = lax::broadcast_in_dim(&fill, &target, &[])?;
        } else {
            // `where(arange(size) < mask.sum(), result, fill_value)` along axis 0.
            let in_range = lax::lt(
                &lax::iota(int_dtype, &[size], 0)?,
                &astype(&sum(&mask, None, false)?, int_dtype)?,
            )?;
            let mut valid_shape = vec![size];
            valid_shape.extend(std::iter::repeat_n(1usize, result_shape.len() - 1));
            result = where_(
                &lax::broadcast_in_dim(&in_range, &valid_shape, &[0])?,
                &result,
                &fill,
            )?;
        }
    }
    result = moveaxis(&result, 0, axis as isize)?;

    let indices = if return_index {
        Some(if aux_size == 0 {
            CoreIrValue::clone(&perm)
        } else {
            gather_rows(&perm, &ind, &int_scalar(0, value_dtype(&perm)?)?)?
        })
    } else {
        None
    };
    let inverse = if return_inverse {
        Some(if aux_size == 0 {
            zeros(&[ar_shape[axis]], int_dtype)?
        } else {
            // `zeros(mask.shape, dtype=int).at[perm].set(cumsum(mask) - 1)`.
            let group = lax::sub(
                &cumsum(&mask, Some(-1), Some(int_dtype))?,
                &int_scalar(1, int_dtype)?,
            )?;
            lax::scatter(
                &zeros(&[slices], int_dtype)?,
                &reshape(&perm, &[slices as isize, 1])?,
                &group,
                &lax::ScatterDimensionNumbers {
                    update_window_dims: vec![],
                    inserted_window_dims: vec![0],
                    scatter_dims_to_operand_dims: vec![0],
                    operand_batching_dims: vec![],
                    scatter_indices_batching_dims: vec![],
                },
                lax::GatherScatterMode::PromiseInBounds,
            )?
        })
    } else {
        None
    };
    let counts = if return_counts {
        Some(if aux_size != 0 {
            let last = int_scalar(slices as i64, int_dtype)?;
            let boundaries = match size {
                None => append(&first_index(nonzero(&mask, None, None)?)?, &last, None)?,
                Some(size) => {
                    let found = first_index(nonzero(&mask, Some(size + 1), None)?)?;
                    // `.at[1:].set(where(idx[1:], idx[1:], mask.size))`.
                    let tail = slice_rows(&found, 1, size + 1)?;
                    let tail = where_(
                        &lax::ne(&tail, &int_scalar(0, int_dtype)?)?,
                        &tail,
                        &lax::broadcast_in_dim(&last, &[size], &[])?,
                    )?;
                    concatenate(&[slice_rows(&found, 0, 1)?, tail], 0)?
                }
            };
            diff(&boundaries, 1, -1, None, None)?
        } else if ar_shape[axis] != 0 {
            full(&[1], int_scalar(ar_shape[axis] as i64, int_dtype)?)?
        } else {
            empty(&[0], int_dtype)?
        })
    } else {
        None
    };
    Ok(UniqueResult {
        values: result,
        indices,
        inverse,
        counts,
    })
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
    let arr_shape = shape(ar)?;
    let flattened = axis.is_none();
    let (arr, axis) = match axis {
        None => (ravel(ar)?, 0usize),
        Some(axis) => (Arc::clone(ar), canonicalize_axis(axis, arr_shape.len())?),
    };
    let mut result = unique_axis(
        &arr,
        axis,
        return_index,
        return_inverse,
        return_counts,
        equal_nan,
        size,
        fill_value,
    )?;
    if flattened {
        if let Some(inverse) = result.inverse.take() {
            // Flattened input: the source reshapes the inverse back to `arr.shape`.
            let dims: Vec<isize> = arr_shape.iter().map(|&d| d as isize).collect();
            result.inverse = Some(reshape(&inverse, &dims)?);
        }
    }
    Ok(result)
}

/// `_in1d` restricted to its default `method='auto'`, i.e. compare-all.
fn in1d(arr1: &CoreIrValue, arr2: &CoreIrValue, invert: bool) -> Result<CoreIrValue, CoreIrError> {
    let (arr1, arr2) = promote_binary_args(arr1, arr2)?;
    let (arr1, arr2) = (ravel(&arr1)?, ravel(&arr2)?);
    let left_size = shape(&arr1)?[0];
    let right_size = shape(&arr2)?[0];
    if left_size == 0 || right_size == 0 {
        return if invert {
            ones(&[left_size], DType::Bool)
        } else {
            zeros(&[left_size], DType::Bool)
        };
    }
    // `(arr1[:, None] != arr2[None, :]).all(-1)` / `(arr1[:, None] == arr2[None, :]).any(-1)`.
    let left = lax::broadcast_in_dim(&arr1, &[left_size, right_size], &[0])?;
    let right = lax::broadcast_in_dim(&arr2, &[left_size, right_size], &[1])?;
    if invert {
        all(&values_ne(&left, &right)?, Some(&[-1]), false)
    } else {
        any(&values_eq(&left, &right)?, Some(&[-1]), false)
    }
}

/// `jnp.isin`: returns a boolean array of the same shape as `element` indicating membership in `test_elements`.
pub fn isin(
    element: &CoreIrValue,
    test_elements: &CoreIrValue,
    invert: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let element_shape = shape(element)?;
    let matched = in1d(element, test_elements, invert)?;
    let dims: Vec<isize> = element_shape.iter().map(|&d| d as isize).collect();
    reshape(&matched, &dims)
}

/// `jnp.union1d`: return the unique, sorted array of values that are in either input array.
pub fn union1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let joined = concatenate(&[ravel(ar1)?, ravel(ar2)?], 0)?;
    Ok(unique(&joined, false, false, false, None, true, None, None)?.values)
}

/// `jnp.intersect1d`: return the sorted, unique values that are in both input arrays.
pub fn intersect1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    // `_intersect1d_sorted_mask`: sort the concatenated uniques and keep the values
    // whose successor is equal, i.e. those present in both inputs.
    let (arr1, arr2) = promote_binary_args(ar1, ar2)?;
    let arr1 = unique(&ravel(&arr1)?, false, false, false, None, true, None, None)?.values;
    let arr2 = unique(&ravel(&arr2)?, false, false, false, None, true, None, None)?.values;
    let joined = concatenate(&[arr1, arr2], 0)?;
    let size = shape(&joined)?[0];
    if size == 0 {
        return zeros(&[0], value_dtype(&joined)?);
    }
    let aux = sort_last_axis(&joined)?;
    let heads = slice_rows(&aux, 0, size - 1)?;
    let tails = slice_rows(&aux, 1, size)?;
    let mask = values_eq(&tails, &heads)?;
    mask_select(&heads, &mask)
}

/// `jnp.setdiff1d`: return the unique values in `ar1` that are not in `ar2`.
pub fn setdiff1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let arr1 = ravel(ar1)?;
    let arr2 = ravel(ar2)?;
    let fill = const_scalar(0.0, value_dtype(&arr1)?)?;
    if shape(&arr1)?[0] == 0 {
        // `full_like(arr1, fill_value, shape=size or 0)`.
        return lax::broadcast_in_dim(&fill, &[0], &[]);
    }
    let arr1 = unique(&arr1, false, false, false, None, true, None, None)?.values;
    let mask = in1d(&arr1, &arr2, true)?;
    mask_select(&arr1, &mask)
}

/// `jnp.setxor1d`: return the sorted, unique values that are in only one of the input arrays.
pub fn setxor1d(ar1: &CoreIrValue, ar2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (arr1, arr2) = promote_binary_args(ar1, ar2)?;
    let arr1 = unique(&ravel(&arr1)?, false, false, false, None, true, None, None)?.values;
    let arr2 = unique(&ravel(&arr2)?, false, false, false, None, true, None, None)?.values;
    let aux = concatenate(&[arr1, arr2], 0)?;
    let size = shape(&aux)?[0];
    if size == 0 {
        return Ok(aux);
    }
    // `aux[flag[1:] & flag[:-1]]` with `flag = concatenate((True, aux[1:] != aux[:-1], True))`,
    // i.e. the entries that differ from both neighbours sort adjacent.
    let aux = sort_last_axis(&aux)?;
    let differs = values_ne(&slice_rows(&aux, 1, size)?, &slice_rows(&aux, 0, size - 1)?)?;
    let edge = ones(&[1], DType::Bool)?;
    let flag = concatenate(&[Arc::clone(&edge), differs, edge], 0)?;
    let keep = binary(
        lax::and_p(),
        &slice_rows(&flag, 1, size + 1)?,
        &slice_rows(&flag, 0, size)?,
    )?;
    mask_select(&aux, &keep)
}
