use super::*;
use crate::_src::numpy::{array_creation, indexing, ufuncs, util};

/// `jnp.nanargmax`: return the index of the maximum value in the flattened array ignoring NaNs (`-1` if all-NaN).
pub fn nanargmax(a: &CoreIrValue) -> Result<isize, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(a)?)?;
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.into_iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i, v));
        }
    }
    Ok(best.map(|(i, _)| i as isize).unwrap_or(-1))
}

/// `jnp.nanargmin`: return the index of the minimum value in the flattened array ignoring NaNs (`-1` if all-NaN).
pub fn nanargmin(a: &CoreIrValue) -> Result<isize, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(a)?)?;
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.into_iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v < bv) {
            best = Some((i, v));
        }
    }
    Ok(best.map(|(i, _)| i as isize).unwrap_or(-1))
}

/// `jnp.gradient`: return the gradient of a 1-D array using second-order accurate central differences
/// (upstream `jax/_src/numpy/lax_numpy.py:1777-1910`).
pub fn gradient(f: &CoreIrValue, spacing: f64) -> Result<CoreIrValue, CoreIrError> {
    let dt = super::array_ops::promote_with_weak_float("gradient", &[value_dtype(f)?])?;
    let n: usize = host_shape(f)?.iter().product();
    if n < 2 {
        return Err(shape_error(
            "Shape of array too small to calculate a numerical gradient, at least 2 elements are required.",
        ));
    }
    let fv = super::array_ops::cast_if_needed(&ravel(f)?, dt)?;
    let s = |v: f64, len: usize| -> Result<CoreIrValue, CoreIrError> {
        super::array_ops::scalar_const_bcast(dt, &[len], v)
    };
    let first = lax::div(
        &lax::sub(&lax::slice(&fv, &[1], &[2], None)?, &lax::slice(&fv, &[0], &[1], None)?)?,
        &s(spacing, 1)?,
    )?;
    let last = lax::div(
        &lax::sub(
            &lax::slice(&fv, &[n - 1], &[n], None)?,
            &lax::slice(&fv, &[n - 2], &[n - 1], None)?,
        )?,
        &s(spacing, 1)?,
    )?;
    if n == 2 {
        return lax::concatenate(&[first, last], 0);
    }
    let mid_diff = lax::sub(
        &lax::slice(&fv, &[2], &[n], None)?,
        &lax::slice(&fv, &[0], &[n - 2], None)?,
    )?;
    let mid = lax::div(&lax::mul(&mid_diff, &s(0.5, n - 2)?)?, &s(spacing, n - 2)?)?;
    lax::concatenate(&[first, mid, last], 0)
}

/// `jnp.cov`: estimate covariance matrix of 0-D, 1-D, or 2-D array `m` (each row is a variable)
/// (upstream `jax/_src/numpy/lax_numpy.py:9194-9362`).
pub fn cov(m: &CoreIrValue, ddof: f64) -> Result<CoreIrValue, CoreIrError> {
    let dt = super::array_ops::promote_inexact_dtype("cov", &[value_dtype(m)?])?;
    let shape = host_shape(m)?;
    let (rows, cols) = match shape.as_slice() {
        [] => (1, 1),
        [n] => (1, *n),
        [r, c] => (*r, *c),
        _ => return Err(shape_error("m has more than 2 dimensions")),
    };
    if rows == 0 {
        return super::array_ops::zeros_for_dtype(&[0, 0], dt);
    }
    let out_shape: Vec<isize> = if rows == 1 { vec![] } else { vec![rows as isize, rows as isize] };
    if cols == 0 {
        let nan_shape: &[usize] = if rows == 1 { &[] } else { &[rows, rows] };
        return super::array_ops::scalar_const_bcast(dt, nan_shape, f64::NAN);
    }
    let mf = reshape(
        &super::array_ops::cast_if_needed(m, dt)?,
        &[rows as isize, cols as isize],
    )?;
    let mu = super::array_ops::cast_if_needed(
        &crate::_src::numpy::reductions::mean(&mf, Some(&[1]), true)?,
        dt,
    )?;
    let mu_b = lax::broadcast_in_dim(&mu, &[rows, cols], &[0, 1])?;
    let centered = lax::sub(&mf, &mu_b)?;
    let ct = ufuncs::conj(&transpose(&centered, Some(&[1, 0]))?)?;
    let prod = lax::dot(&centered, &ct, None)?;
    let denom = super::array_ops::scalar_const_bcast(dt, &[rows, rows], (cols as f64) - ddof)?;
    let cov_mat = lax::div(&prod, &denom)?;
    reshape(&cov_mat, &out_shape)
}

/// `jnp.corrcoef`: return Pearson product-moment correlation coefficients.
pub fn corrcoef(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let c = cov(x, 1.0)?;
    let c_shape = host_shape(&c)?;
    if c_shape.is_empty() {
        return lax::div(&c, &c);
    }
    let n = c_shape[0];
    let idx = lax::iota(DType::Int32, &[n], 0)?;
    let diag_idx = lax::concatenate(
        &[reshape(&idx, &[n as isize, 1])?, reshape(&idx, &[n as isize, 1])?],
        1,
    )?;
    let dnums = lax::GatherDimensionNumbers {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0, 1],
        operand_batching_dims: vec![],
        start_indices_batching_dims: vec![],
        start_index_map: vec![0, 1],
    };
    let diag = lax::sqrt(&lax::gather(
        &c,
        &diag_idx,
        dnums,
        &[1, 1],
        lax::GatherScatterMode::PromiseInBounds,
    )?)?;
    let d_row = lax::broadcast_in_dim(&diag, &[n, n], &[0])?;
    let d_col = lax::broadcast_in_dim(&diag, &[n, n], &[1])?;
    lax::div(&c, &lax::mul(&d_row, &d_col)?)
}

/// `jnp.isscalar`: returns `true` if `element` has rank 0.
pub fn isscalar(element: &CoreIrValue) -> Result<bool, CoreIrError> {
    Ok(host_shape(element)?.is_empty())
}

/// `jnp.iscomplex`: returns a bool array where `imag(x) != 0`.
pub fn iscomplex(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let im = ufuncs::imag(x)?;
    let zero = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    ufuncs::not_equal(&im, &zero)
}

/// `jnp.isreal`: returns a bool array where `imag(x) == 0`.
pub fn isreal(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let im = ufuncs::imag(x)?;
    let zero = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    ufuncs::equal(&im, &zero)
}

/// `jnp.ediff1d`: differences between consecutive elements of the flattened array.
pub fn ediff1d(ary: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = value_dtype(ary)?;
    let n: usize = host_shape(ary)?.iter().product();
    if n < 2 {
        return array_creation::zeros(&[0], dtype);
    }
    let flat = ravel(ary)?;
    lax::sub(&lax::slice(&flat, &[1], &[n], None)?, &lax::slice(&flat, &[0], &[n - 1], None)?)
}

/// `jnp.flatnonzero`: return indices that are non-zero in the flattened version of `a`.
pub fn flatnonzero(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(a)?)?;
    let idx: Vec<i32> = vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| if v != 0.0 { Some(i as i32) } else { None })
        .collect();
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![idx.len()],
        crate::_src::ndarray_host::NdArrayStorage::I32(idx),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.indices`: return an array representing the indices of a grid.
pub fn indices(dimensions: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let ndim = dimensions.len();
    let total: usize = dimensions.iter().product();
    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dimensions[i + 1];
    }
    let mut out = Vec::with_capacity(ndim * total);
    for axis in 0..ndim {
        let dim = dimensions[axis];
        let stride = strides[axis];
        for flat in 0..total {
            out.push(((flat / stride) % dim) as i32);
        }
    }
    let mut shape = Vec::with_capacity(ndim + 1);
    shape.push(ndim);
    shape.extend_from_slice(dimensions);
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.diag_indices_from`: return the indices to access the main diagonal from an array.
pub fn diag_indices_from(arr: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() < 2 {
        return Err(shape_error("input array must be at least 2-d"));
    }
    let n = shape[0];
    if shape.iter().any(|&d| d != n) {
        return Err(shape_error("All dimensions of input must be of equal length"));
    }
    diag_indices(n, shape.len())
}

/// `jnp.triu_indices_from`: return the indices for the upper-triangle of `arr`.
pub fn triu_indices_from(arr: &CoreIrValue, k: isize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() != 2 {
        return Err(shape_error("Only 2-D inputs are accepted"));
    }
    triu_indices(shape[0], k, Some(shape[1]))
}

/// `jnp.tril_indices_from`: return the indices for the lower-triangle of `arr`.
pub fn tril_indices_from(arr: &CoreIrValue, k: isize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() != 2 {
        return Err(shape_error("Only 2-D inputs are accepted"));
    }
    tril_indices(shape[0], k, Some(shape[1]))
}

/// `jnp.trim_zeros`: trim leading and/or trailing zeros along every axis (`trim`: "f", "b", "fb").
pub fn trim_zeros(filt: &CoreIrValue, trim: &str) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{Num, row_major_strides, storage_to_nums};
    let arr = ndarray_host(filt)?;
    let shape = arr.shape().to_vec();
    let rank = shape.len();
    if rank == 0 {
        return Ok(filt.clone());
    }
    let vals = storage_to_nums(arr.storage());
    let strides = row_major_strides(&shape);
    let trim_f = trim.contains('f') || trim.contains('F');
    let trim_b = trim.contains('b') || trim.contains('B');
    let mut mins = vec![usize::MAX; rank];
    let mut maxs = vec![0usize; rank];
    let mut any_nonzero = false;
    for (flat, &v) in vals.iter().enumerate() {
        let nonzero = match v {
            Num::I(i) => i != 0,
            Num::U(u) => u != 0,
            Num::F(f) => f != 0.0,
            Num::C(r, i) => r != 0.0 || i != 0.0,
        };
        if !nonzero {
            continue;
        }
        any_nonzero = true;
        let mut rem = flat;
        for d in 0..rank {
            let coord = rem / strides[d];
            rem %= strides[d];
            mins[d] = mins[d].min(coord);
            maxs[d] = maxs[d].max(coord);
        }
    }
    if !any_nonzero {
        let mut starts = vec![0usize; rank];
        let mut limits = shape.clone();
        for d in 0..rank {
            if trim_f && trim_b {
                limits[d] = 0;
            } else if trim_f {
                starts[d] = shape[d];
            } else if trim_b {
                limits[d] = 0;
            }
        }
        return crate::_src::lax::lax::slice(filt, &starts, &limits, None);
    }
    let starts: Vec<usize> = (0..rank)
        .map(|d| if trim_f { mins[d] } else { 0 })
        .collect();
    let limits: Vec<usize> = (0..rank)
        .map(|d| if trim_b { maxs[d] + 1 } else { shape[d] })
        .collect();
    crate::_src::lax::lax::slice(filt, &starts, &limits, None)
}

/// `jnp.extract`: return the elements of an array that satisfy some condition.
pub fn extract(condition: &CoreIrValue, arr: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{Num, nums_to_storage, storage_to_nums};
    let cond = storage_to_f64_vec(ndarray_host(condition)?)?;
    let a_host = ndarray_host(arr)?;
    let dtype = a_host.dtype();
    let vals = storage_to_nums(a_host.storage());
    let out: Vec<Num> = vals
        .into_iter()
        .zip(cond)
        .filter_map(|(v, c)| if c != 0.0 { Some(v) } else { None })
        .collect();
    let res = NdArrayValue::from_storage(vec![out.len()], nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.compress`: return selected slices of an array along given axis (flattened when `axis` is `None`).
pub fn compress(condition: &CoreIrValue, a: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    let cond_host = ndarray_host(condition)?;
    if cond_host.shape().len() != 1 {
        return Err(shape_error("condition must be a 1D array"));
    }
    let a_shape = host_shape(a)?;
    let target_len = match axis {
        None => a_shape.iter().product(),
        Some(ax) => a_shape[canonicalize_axis(ax, a_shape.len())?],
    };
    let cond_nums = crate::_src::ndarray_host::storage_to_nums(cond_host.storage());
    let mut indices = Vec::new();
    for (i, &c) in cond_nums.iter().enumerate() {
        let truthy = match c {
            crate::_src::ndarray_host::Num::I(v) => v != 0,
            crate::_src::ndarray_host::Num::U(v) => v != 0,
            crate::_src::ndarray_host::Num::F(v) => v != 0.0,
            crate::_src::ndarray_host::Num::C(r, im) => r != 0.0 || im != 0.0,
        };
        if truthy {
            if i >= target_len {
                return Err(shape_error("condition contains entries that are out of bounds"));
            }
            indices.push(i as i64);
        }
    }
    match axis {
        None => indexing::take(&ravel(a)?, &indices, Some(0)),
        Some(ax) => indexing::take(a, &indices, Some(ax)),
    }
}

/// `jnp.histogram_bin_edges`: compute only the bin edges used by `histogram`.
pub fn histogram_bin_edges(
    a: &CoreIrValue,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, edges) = histogram(a, bins, range)?;
    Ok(edges)
}

/// `jnp.resize`: return a new array with the specified shape by cycling elements of `a`.
pub fn resize(a: &CoreIrValue, new_shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let dtype = value_dtype(a)?;
    let n: usize = host_shape(a)?.iter().product();
    let total: usize = new_shape.iter().product();
    if n == 0 || total == 0 {
        return array_creation::zeros(new_shape, dtype);
    }
    let flat = ravel(a)?;
    let n_v = lax::broadcast_in_dim(
        &(std::sync::Arc::new(
            NdArrayValue::from_storage(vec![], crate::_src::ndarray_host::NdArrayStorage::I32(vec![n as i32]))
                .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue),
        &[total],
        &[],
    )?;
    let idx = lax::rem(&lax::iota(DType::Int32, &[total], 0)?, &n_v)?;
    let dnums = lax::GatherDimensionNumbers {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        operand_batching_dims: vec![],
        start_indices_batching_dims: vec![],
        start_index_map: vec![0],
    };
    let gathered = lax::gather(
        &flat,
        &reshape(&idx, &[total as isize, 1])?,
        dnums,
        &[1],
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let dims: Vec<isize> = new_shape.iter().map(|&d| d as isize).collect();
    reshape(&gathered, &dims)
}

/// `jnp.vander`: generate a Vandermonde matrix over `lax` primitives
/// (upstream `jax/_src/numpy/lax_numpy.py:8208-8267`).
pub fn vander(x: &CoreIrValue, n: Option<usize>, increasing: bool) -> Result<CoreIrValue, CoreIrError> {
    let dt = super::array_ops::promote_numeric_dtype("vander", &[value_dtype(x)?])?;
    let shape = host_shape(x)?;
    if shape.len() != 1 {
        return Err(shape_error("x must be a one-dimensional array"));
    }
    let rows = shape[0];
    let cols = n.unwrap_or(rows);
    if rows == 0 || cols == 0 {
        return super::array_ops::zeros_for_dtype(&[rows, cols], dt);
    }
    let xv = super::array_ops::cast_if_needed(x, dt)?;
    let x_b = lax::broadcast_in_dim(&xv, &[rows, cols], &[0])?;
    let col_i = if super::array_ops::is_complex_dtype(dt) {
        let real_dt = match dt {
            DType::Complex128 => DType::Float64,
            _ => DType::Float32,
        };
        astype(&lax::iota(real_dt, &[cols], 0)?, dt)?
    } else {
        lax::iota(dt, &[cols], 0)?
    };
    let exp = if increasing {
        col_i
    } else {
        let max_c = super::array_ops::scalar_const_bcast(dt, &[cols], (cols - 1) as f64)?;
        lax::sub(&max_c, &col_i)?
    };
    let exp_b = lax::broadcast_in_dim(&exp, &[rows, cols], &[1])?;
    lax::pow(&x_b, &exp_b)
}

/// `jnp.packbits`: pack elements of a binary-valued array into bits in a uint8 array (flattened).
pub fn packbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bitorder, "big" | "little") {
        return Err(shape_error("'order' must be either 'little' or 'big'"));
    }
    let dt = value_dtype(a)?;
    if !matches!(
        dt.kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Expected an input array of integer or boolean data type",
        )));
    }
    let len: usize = host_shape(a)?.iter().product();
    let nbytes = len.div_ceil(8);
    if nbytes == 0 {
        return array_creation::zeros(&[0], DType::Uint8);
    }
    let bits_bool = astype(&ravel(a)?, DType::Bool)?;
    let bits_u8 = astype(&bits_bool, DType::Uint8)?;
    let pad_n = nbytes * 8 - len;
    let padded = if pad_n > 0 {
        let zero_u8 = std::sync::Arc::new(
            NdArrayValue::from_storage(vec![], crate::_src::ndarray_host::NdArrayStorage::U8(vec![0]))
                .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue;
        lax::pad(&bits_u8, &zero_u8, &[(0, pad_n as isize, 0)])?
    } else {
        bits_u8
    };
    let grouped = reshape(&padded, &[nbytes as isize, 8])?;
    let shifts: Vec<u8> = if bitorder == "big" {
        vec![7, 6, 5, 4, 3, 2, 1, 0]
    } else {
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    };
    let sh_arr = std::sync::Arc::new(
        NdArrayValue::from_storage(vec![8], crate::_src::ndarray_host::NdArrayStorage::U8(shifts))
            .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let sh_b = lax::broadcast_in_dim(&sh_arr, &[nbytes, 8], &[1])?;
    let shifted = lax::shift_left(&grouped, &sh_b)?;
    lax::reduce_or(&shifted, &[1])
}

/// `jnp.unpackbits`: unpack elements of a uint8 array into a binary-valued uint8 output array (flattened).
pub fn unpackbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bitorder, "big" | "little") {
        return Err(shape_error("'order' must be either 'little' or 'big'"));
    }
    if value_dtype(a)? != DType::Uint8 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Expected an input array of unsigned byte data type",
        )));
    }
    let nbytes: usize = host_shape(a)?.iter().product();
    if nbytes == 0 {
        return array_creation::zeros(&[0], DType::Uint8);
    }
    let flat = ravel(a)?;
    let bytes_b = lax::broadcast_in_dim(&flat, &[nbytes, 8], &[0])?;
    let shifts: Vec<u8> = if bitorder == "big" {
        vec![7, 6, 5, 4, 3, 2, 1, 0]
    } else {
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    };
    let sh_arr = std::sync::Arc::new(
        NdArrayValue::from_storage(vec![8], crate::_src::ndarray_host::NdArrayStorage::U8(shifts))
            .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let sh_b = lax::broadcast_in_dim(&sh_arr, &[nbytes, 8], &[1])?;
    let one_b = lax::broadcast_in_dim(
        &(std::sync::Arc::new(
            NdArrayValue::from_storage(vec![], crate::_src::ndarray_host::NdArrayStorage::U8(vec![1]))
                .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue),
        &[nbytes, 8],
        &[],
    )?;
    let bits = lax::bitwise_and(&lax::shift_right_logical(&bytes_b, &sh_b)?, &one_b)?;
    reshape(&bits, &[(nbytes * 8) as isize])
}

/// `jnp.delete`: return a new 1-D array with elements at `indices` removed.
pub fn delete(arr: &CoreIrValue, indices: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    let n: usize = host_shape(arr)?.iter().product();
    let mut drop_set = vec![false; n];
    for &idx in indices {
        let i = canonicalize_axis(idx, n)?;
        drop_set[i] = true;
    }
    let keep: Vec<i64> = (0..n).filter(|&i| !drop_set[i]).map(|i| i as i64).collect();
    indexing::take(&ravel(arr)?, &keep, Some(0))
}

/// `jnp.insert`: insert values before the given index in a flattened 1-D array.
pub fn insert(arr: &CoreIrValue, index: usize, values: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::ndarray_host::numpy_promote(value_dtype(arr)?, value_dtype(values)?)
        .map_err(|e| shape_error(e.to_string()))?;
    let a_flat = astype(&ravel(arr)?, dtype)?;
    let v_flat = astype(&ravel(values)?, dtype)?;
    let n: usize = host_shape(&a_flat)?[0];
    let pos = index.min(n);
    let head = lax::slice(&a_flat, &[0], &[pos], None)?;
    let tail = lax::slice(&a_flat, &[pos], &[n], None)?;
    lax::concatenate(&[head, v_flat, tail], 0)
}

/// `jnp.choose`: construct an array from an index array and a list of choice arrays.
pub fn choose(a: &CoreIrValue, choices: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if choices.is_empty() {
        return Err(shape_error("choices must be non-empty"));
    }
    let mut shapes = vec![host_shape(a)?];
    for c in choices {
        shapes.push(host_shape(c)?);
    }
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let out_shape = broadcast_shapes(&shape_refs)?;
    let mut dtype = value_dtype(&choices[0])?;
    for c in &choices[1..] {
        dtype = crate::_src::ndarray_host::numpy_promote(dtype, value_dtype(c)?)
            .map_err(|e| shape_error(e.to_string()))?;
    }
    let total: usize = out_shape.iter().product();
    if total == 0 {
        return array_creation::zeros(&out_shape, dtype);
    }
    let k = choices.len();
    let a_i32 = if value_dtype(a)? == DType::Int32 {
        std::sync::Arc::clone(a)
    } else {
        astype(a, DType::Int32)?
    };
    let a_b = if shapes[0] == out_shape {
        a_i32
    } else {
        let bdims: Vec<usize> = (out_shape.len() - shapes[0].len()..out_shape.len()).collect();
        lax::broadcast_in_dim(&a_i32, &out_shape, &bdims)?
    };
    let a_flat = ravel(&a_b)?;
    if is_dynamic_tracer(a) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ConcretizationTypeError,
            "The error occurred because jnp.choose was jit-compiled with mode='raise'. Use mode='wrap' or mode='clip' instead.",
        )));
    }
    let zero_i = array_creation::zeros(&[total], DType::Int32)?;
    let limit_s = lax::convert_element_type(
        &array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::I64(k as i64))?,
        DType::Int32,
    )?;
    let limit_i = lax::broadcast_in_dim(&limit_s, &[total], &[])?;
    let oob = lax::reduce_or(
        &lax::bitwise_or(&lax::lt(&a_flat, &zero_i)?, &lax::ge(&a_flat, &limit_i)?)?,
        &[0],
    )?;
    if let Ok(arr) = crate::_src::lax::eval::value_as_ndarray_host(&oob) {
        if matches!(
            arr.storage(),
            crate::_src::ndarray_host::NdArrayStorage::Bool(v) if v.first() == Some(&true)
        ) {
            return Err(shape_error("invalid entry in choice array"));
        }
    }
    let mut stacked_rows = Vec::with_capacity(k);
    for (c, s) in choices.iter().zip(shapes[1..].iter()) {
        let c_cast = if value_dtype(c)? == dtype {
            std::sync::Arc::clone(c)
        } else {
            astype(c, dtype)?
        };
        let c_b = if s == &out_shape {
            c_cast
        } else {
            let bdims: Vec<usize> = (out_shape.len() - s.len()..out_shape.len()).collect();
            lax::broadcast_in_dim(&c_cast, &out_shape, &bdims)?
        };
        stacked_rows.push(reshape(&c_b, &[1, total as isize])?);
    }
    let table = lax::concatenate(&stacked_rows, 0)?; // [k, total]
    let col_idx = lax::iota(DType::Int32, &[total], 0)?;
    let pair_idx = lax::concatenate(
        &[reshape(&a_flat, &[total as isize, 1])?, reshape(&col_idx, &[total as isize, 1])?],
        1,
    )?;
    let dnums = lax::GatherDimensionNumbers {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0, 1],
        operand_batching_dims: vec![],
        start_indices_batching_dims: vec![],
        start_index_map: vec![0, 1],
    };
    let gathered = lax::gather(
        &table,
        &pair_idx,
        dnums,
        &[1, 1],
        lax::GatherScatterMode::PromiseInBounds,
    )?;
    let dims: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
    reshape(&gathered, &dims)
}

/// `jnp.modf`: return the fractional and integral parts of an array, element-wise
/// (upstream `jax/_src/numpy/ufuncs.py:3666-3695`).
pub fn modf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let dt = super::array_ops::promote_inexact_dtype("modf", &[value_dtype(x)?])?;
    if super::array_ops::is_complex_dtype(dt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "ge does not accept dtype {dt} at position 0. Accepted dtypes at position 0 are subtypes of integer, floating, bool."
            ),
        )));
    }
    let xf = super::array_ops::cast_if_needed(x, dt)?;
    let shape = host_shape(&xf)?;
    let zero_b = super::array_ops::scalar_const_bcast(dt, &shape, 0.0)?;
    let neg_zero_b = super::array_ops::scalar_const_bcast(dt, &shape, -0.0)?;
    let inf_b = super::array_ops::scalar_const_bcast(dt, &shape, f64::INFINITY)?;
    let integ = lax::select(&lax::ge(&xf, &zero_b)?, &lax::floor(&xf)?, &lax::ceil(&xf)?)?;
    // `inf - inf` is NaN, but NumPy/JAX returns signed zero as the fractional part.
    let is_inf = lax::eq(&lax::abs(&xf)?, &inf_b)?;
    let signed_zero = lax::select(&signbit(&xf)?, &neg_zero_b, &zero_b)?;
    let frac = lax::select(&is_inf, &signed_zero, &lax::sub(&xf, &integ)?)?;
    Ok((frac, integ))
}

/// `jnp.frexp`: decompose elements into mantissa `m` and exponent `e` with `x = m * 2^e`
/// (upstream `jax/_src/numpy/ufuncs.py:3206-3330`).
pub fn frexp(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let dt = super::array_ops::promote_inexact_dtype("frexp", &[value_dtype(x)?])?;
    if super::array_ops::is_complex_dtype(dt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "frexp does not support complex-valued inputs",
        )));
    }
    let (uint_dt, exp_mask_v, mant_mask_v, sign_mask_v, nmant_v, bias_minus_1): (
        DType,
        u64,
        u64,
        u64,
        u64,
        i32,
    ) = match dt {
        DType::Float64 => (
            DType::Uint64,
            0x7FF,
            0x000F_FFFF_FFFF_FFFF,
            0x8000_0000_0000_0000,
            52,
            1022,
        ),
        DType::Float32 => (DType::Uint32, 0xFF, 0x007F_FFFF, 0x8000_0000, 23, 126),
        DType::Float16 => (DType::Uint16, 0x1F, 0x03FF, 0x8000, 10, 14),
        DType::Bfloat16 => (DType::Uint16, 0xFF, 0x007F, 0x8000, 7, 126),
        other => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("frexp does not support dtype {other}"),
            )));
        }
    };
    let xf = super::array_ops::cast_if_needed(x, dt)?;
    let shape = host_shape(&xf)?;
    let u_b = |v: u64| -> Result<CoreIrValue, CoreIrError> {
        super::array_ops::scalar_uint_bcast(uint_dt, &shape, v)
    };
    let i32_b = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        super::array_ops::scalar_const_bcast(DType::Int32, &shape, f64::from(v))
    };
    let bitcast = |v: &CoreIrValue, target: DType| -> Result<CoreIrValue, CoreIrError> {
        apply(
            lax::bitcast_convert_type_p(),
            std::slice::from_ref(v),
            lax::host_params(vec![("new_dtype", std::sync::Arc::new(target) as CoreIrValue)]),
        )
    };
    let u = bitcast(&xf, uint_dt)?;
    let exp_mask = u_b(exp_mask_v)?;
    let mant_mask = u_b(mant_mask_v)?;
    let sign_mask = u_b(sign_mask_v)?;
    let nmant = u_b(nmant_v)?;
    let sign = lax::bitwise_and(&u, &sign_mask)?;
    let exp = lax::bitwise_and(&lax::shift_right_logical(&u, &nmant)?, &exp_mask)?;
    let mant = lax::bitwise_and(&u, &mant_mask)?;
    let is_zero_or_sub = lax::eq(&exp, &u_b(0)?)?;
    let is_inf_or_nan = lax::eq(&exp, &exp_mask)?;
    let m_norm_bits = lax::bitwise_or(
        &lax::bitwise_or(&sign, &lax::shift_left(&u_b(bias_minus_1 as u64)?, &nmant)?)?,
        &mant,
    )?;
    let m_bits = lax::select(
        &is_inf_or_nan,
        &u,
        &lax::select(&is_zero_or_sub, &sign, &m_norm_bits)?,
    )?;
    let e = lax::select(
        &lax::bitwise_or(&is_inf_or_nan, &is_zero_or_sub)?,
        &i32_b(0)?,
        &lax::sub(&lax::convert_element_type(&exp, DType::Int32)?, &i32_b(bias_minus_1)?)?,
    )?;
    Ok((bitcast(&m_bits, dt)?, e))
}

/// `jnp.nextafter`: return the next floating-point value after `x1` towards `x2` (`chlo.next_after`)
/// (upstream `jax/_src/numpy/ufuncs.py:1863-1888`).
pub fn nextafter(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt = super::array_ops::promote_inexact_dtype(
        "nextafter",
        &[value_dtype(x1)?, value_dtype(x2)?],
    )?;
    let s1 = host_shape(x1)?;
    let s2 = host_shape(x2)?;
    let shape = broadcast_shapes(&[&s1, &s2])?;
    if super::array_ops::is_complex_dtype(dt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("nextafter does not accept dtype {dt} at position 0. Accepted dtypes at position 0 are subtypes of floating."),
        )));
    }
    let prep = |v: &CoreIrValue, s: &[usize]| -> Result<CoreIrValue, CoreIrError> {
        let vf = super::array_ops::cast_if_needed(v, dt)?;
        if s == shape {
            Ok(vf)
        } else {
            let dims: Vec<usize> = (shape.len() - s.len()..shape.len()).collect();
            lax::broadcast_in_dim(&vf, &shape, &dims)
        }
    };
    lax::nextafter(&prep(x1, &s1)?, &prep(x2, &s2)?)
}

/// `jnp.spacing`: return the distance between `x` and the nearest adjacent representable float
/// (upstream `jax/_src/numpy/ufuncs.py:1891-1934`).
pub fn spacing(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt = super::array_ops::promote_inexact_dtype("spacing", &[value_dtype(x)?])?;
    if super::array_ops::is_complex_dtype(dt) {
        return Err(shape_error("jnp.spacing is not defined for complex inputs."));
    }
    let xf = super::array_ops::cast_if_needed(x, dt)?;
    let shape = host_shape(&xf)?;
    let f_b = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        super::array_ops::scalar_const_bcast(dt, &shape, v)
    };
    if dt == DType::Float16 {
        return lax::sub(&lax::nextafter(&xf, &f_b(f64::INFINITY)?)?, &xf);
    }
    let smallest_subnormal = match dt {
        DType::Float64 => f64::from_bits(1),
        DType::Bfloat16 => 2.0_f64.powi(-133),
        _ => f64::from(f32::from_bits(1)),
    };
    let sign = signbit(&xf)?;
    let inf_signed = lax::select(&sign, &f_b(f64::NEG_INFINITY)?, &f_b(f64::INFINITY)?)?;
    let result = lax::sub(&lax::nextafter(&xf, &inf_signed)?, &xf)?;
    let sub_signed = lax::select(
        &sign,
        &f_b(-smallest_subnormal)?,
        &f_b(smallest_subnormal)?,
    )?;
    lax::select(&lax::eq(&result, &f_b(0.0)?)?, &sub_signed, &result)
}

/// `jnp.ix_`: construct an open mesh from multiple 1-D sequences.
pub fn ix_(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let n = args.len();
    let mut out = Vec::with_capacity(n);
    for (k, arg) in args.iter().enumerate() {
        let len = host_shape(arg)?.iter().product::<usize>() as isize;
        let mut shape = vec![1isize; n];
        shape[k] = len;
        out.push(reshape(arg, &shape)?);
    }
    Ok(out)
}

/// Ergonomic conversion into a JAX [`CoreIrValue`] array handle used by
/// [`asarray`] and [`asarray_with_shape`].
pub trait IntoArray {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError>;
}

impl IntoArray for CoreIrValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self)
    }
}

impl IntoArray for &CoreIrValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self.clone())
    }
}

impl IntoArray for NdArrayValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self) as CoreIrValue)
    }
}

impl IntoArray for &NdArrayValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.clone()) as CoreIrValue)
    }
}

impl IntoArray for crate::_src::array::Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.to_host()?) as CoreIrValue)
    }
}

impl IntoArray for &crate::_src::array::Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.to_host()?) as CoreIrValue)
    }
}

impl IntoArray for f32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_f32(self))
    }
}

impl IntoArray for f64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_f64(self))
    }
}

impl IntoArray for i32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_i32_val(self))
    }
}

impl IntoArray for i64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_i64(self))
    }
}

impl IntoArray for bool {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = NdArrayValue::from_storage(
            Vec::new(),
            crate::_src::ndarray_host::NdArrayStorage::Bool(vec![self]),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for Vec<f32> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self)) as CoreIrValue)
    }
}

impl IntoArray for &[f32] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl<const N: usize> IntoArray for [f32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl<const N: usize> IntoArray for &[f32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl IntoArray for Vec<f64> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::F64(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[f64] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [f64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[f64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl IntoArray for Vec<i32> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::I32(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[i32] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [i32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[i32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl IntoArray for Vec<i64> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::I64(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[i64] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [i64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[i64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl IntoArray for Vec<bool> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::Bool(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[bool] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [bool; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[bool; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

/// `jnp.asarray`: convert Rust scalars, slices, arrays, `Vec`s, `NdArrayValue`,
/// or `Array` handles into a [`CoreIrValue`].
pub fn asarray(value: impl IntoArray) -> Result<CoreIrValue, CoreIrError> {
    value.into_jax_array()
}

/// Convert `value` via [`asarray`] and reshape it to `shape`.
pub fn asarray_with_shape(
    value: impl IntoArray,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let arr = value.into_jax_array()?;
    let signed: Vec<isize> = shape
        .iter()
        .map(|&d| isize::try_from(d).map_err(|_| shape_error("shape dimension overflows isize")))
        .collect::<Result<_, _>>()?;
    reshape(&arr, &signed)
}

/// Construct a shaped `Float32` array from a flat slice.
pub fn array_from_f32(values: &[f32], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::F32(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a shaped `Float64` array from a flat slice.
pub fn array_from_f64(values: &[f64], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::F64(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a shaped `Int32` array from a flat slice.
pub fn array_from_i32(values: &[i32], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::I32(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a shaped `Int64` array from a flat slice.
pub fn array_from_i64(values: &[i64], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::I64(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a 0-D `Float32` scalar [`CoreIrValue`].
pub fn scalar_f32(value: f32) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::F32(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Float64` scalar [`CoreIrValue`].
pub fn scalar_f64(value: f64) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::F64(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Int32` scalar [`CoreIrValue`].
pub fn scalar_i32_val(value: i32) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::I32(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Int64` scalar [`CoreIrValue`].
pub fn scalar_i64(value: i64) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::I64(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}
