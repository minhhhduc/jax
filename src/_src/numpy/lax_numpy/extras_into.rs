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

/// `jnp.gradient`: return the gradient of a 1-D array using second-order accurate central differences.
pub fn gradient(f: &CoreIrValue, spacing: f64) -> Result<CoreIrValue, CoreIrError> {
    let v = storage_to_f64_vec(ndarray_host(f)?)?;
    let n = v.len();
    if n < 2 {
        return Err(shape_error(
            "Shape of array too small to calculate a numerical gradient, at least 2 elements are required.",
        ));
    }
    let mut out = vec![0.0_f32; n];
    out[0] = ((v[1] - v[0]) / spacing) as f32;
    out[n - 1] = ((v[n - 1] - v[n - 2]) / spacing) as f32;
    for i in 1..n - 1 {
        out[i] = ((v[i + 1] - v[i - 1]) / (2.0 * spacing)) as f32;
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![n],
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.cov`: estimate covariance matrix of 1-D or 2-D array `m` (each row is a variable).
pub fn cov(m: &CoreIrValue, ddof: f64) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(m)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let (rows, cols) = match shape.as_slice() {
        [n] => (1, *n),
        [r, c] => (*r, *c),
        _ => return Err(shape_error("m has more than 2 dimensions")),
    };
    let out = if cols == 0 {
        vec![f32::NAN; rows * rows]
    } else {
        let denom = (cols as f64) - ddof;
        let mut means = vec![0.0_f64; rows];
        for r in 0..rows {
            means[r] = (0..cols).map(|c| vals[r * cols + c]).sum::<f64>() / cols as f64;
        }
        let mut out = vec![0.0_f32; rows * rows];
        for i in 0..rows {
            for j in 0..rows {
                let s: f64 = (0..cols)
                    .map(|c| (vals[i * cols + c] - means[i]) * (vals[j * cols + c] - means[j]))
                    .sum();
                out[i * rows + j] = (s / denom) as f32;
            }
        }
        out
    };
    let out_shape = if rows == 1 { vec![] } else { vec![rows, rows] };
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        out_shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.corrcoef`: return Pearson product-moment correlation coefficients.
pub fn corrcoef(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let c = cov(x, 1.0)?;
    let c_arr = ndarray_host(&c)?;
    if c_arr.shape().is_empty() {
        let vals = storage_to_f64_vec(c_arr)?;
        let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![],
            crate::_src::ndarray_host::NdArrayStorage::F32(vec![(vals[0] / vals[0]) as f32]),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(res) as CoreIrValue);
    }
    let n = c_arr.shape()[0];
    let vals = storage_to_f64_vec(c_arr)?;
    let diag: Vec<f64> = (0..n).map(|i| vals[i * n + i].sqrt()).collect();
    let mut out = vec![0.0_f32; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (vals[i * n + j] / (diag[i] * diag[j])) as f32;
        }
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![n, n],
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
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
    use crate::_src::ndarray_host::{Num, nums_to_storage, storage_to_nums};
    let arr = ndarray_host(ary)?;
    let dtype = arr.dtype();
    let vals = storage_to_nums(arr.storage());
    if vals.len() < 2 {
        let out = NdArrayValue::zeros(vec![0], dtype).map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(out) as CoreIrValue);
    }
    let out: Vec<Num> = vals
        .windows(2)
        .map(|w| match (w[1], w[0]) {
            (Num::I(b), Num::I(a)) => Num::I(b - a),
            (Num::U(b), Num::U(a)) => Num::U(b.wrapping_sub(a)),
            (Num::F(b), Num::F(a)) => Num::F(b - a),
            (Num::C(br, bi), Num::C(ar, ai)) => Num::C(br - ar, bi - ai),
            (b, a) => Num::F(
                crate::_src::ndarray_host::num_to_f64(b) - crate::_src::ndarray_host::num_to_f64(a),
            ),
        })
        .collect();
    let out_arr = NdArrayValue::from_storage(vec![out.len()], nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(out_arr) as CoreIrValue)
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
    use crate::_src::ndarray_host::{nums_to_storage, storage_to_nums};
    let arr = ndarray_host(a)?;
    let dtype = arr.dtype();
    let vals = storage_to_nums(arr.storage());
    let total: usize = new_shape.iter().product();
    let res = if vals.is_empty() {
        NdArrayValue::zeros(new_shape.to_vec(), dtype)
    } else {
        let out: Vec<_> = (0..total).map(|i| vals[i % vals.len()]).collect();
        NdArrayValue::from_storage(new_shape.to_vec(), nums_to_storage(&out, dtype))
    }
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.vander`: generate a Vandermonde matrix.
pub fn vander(x: &CoreIrValue, n: Option<usize>, increasing: bool) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(x)?)?;
    let rows = vals.len();
    let cols = n.unwrap_or(rows);
    let mut out = Vec::with_capacity(rows * cols);
    for &v in &vals {
        for c in 0..cols {
            let exp = if increasing { c } else { cols - 1 - c };
            out.push(v.powi(exp as i32) as f32);
        }
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![rows, cols],
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.packbits`: pack elements of a binary-valued array into bits in a uint8 array (flattened).
pub fn packbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bitorder, "big" | "little") {
        return Err(shape_error("'order' must be either 'little' or 'big'"));
    }
    let arr = ndarray_host(a)?;
    if !matches!(
        arr.dtype().kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Expected an input array of integer or boolean data type",
        )));
    }
    let vals = crate::_src::ndarray_host::storage_to_nums(arr.storage());
    let big = bitorder == "big";
    let nbytes = vals.len().div_ceil(8);
    let mut out = vec![0u8; nbytes];
    for (i, &v) in vals.iter().enumerate() {
        let nonzero = match v {
            crate::_src::ndarray_host::Num::I(n) => n != 0,
            crate::_src::ndarray_host::Num::U(n) => n != 0,
            crate::_src::ndarray_host::Num::F(n) => n != 0.0,
            crate::_src::ndarray_host::Num::C(r, im) => r != 0.0 || im != 0.0,
        };
        if nonzero {
            let byte = i / 8;
            let bit = i % 8;
            let shift = if big { 7 - bit } else { bit };
            out[byte] |= 1u8 << shift;
        }
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![nbytes],
        crate::_src::ndarray_host::NdArrayStorage::U8(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.unpackbits`: unpack elements of a uint8 array into a binary-valued uint8 output array (flattened).
pub fn unpackbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bitorder, "big" | "little") {
        return Err(shape_error("'order' must be either 'little' or 'big'"));
    }
    let arr = ndarray_host(a)?;
    let crate::_src::ndarray_host::NdArrayStorage::U8(bytes) = arr.storage() else {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Expected an input array of unsigned byte data type",
        )));
    };
    let big = bitorder == "big";
    let mut out = Vec::with_capacity(bytes.len() * 8);
    for &byte in bytes {
        for bit in 0..8 {
            let shift = if big { 7 - bit } else { bit };
            out.push((byte >> shift) & 1);
        }
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![out.len()],
        crate::_src::ndarray_host::NdArrayStorage::U8(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.delete`: return a new 1-D array with elements at `indices` removed.
pub fn delete(arr: &CoreIrValue, indices: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{nums_to_storage, storage_to_nums};
    let a = ndarray_host(arr)?;
    let dtype = a.dtype();
    let vals = storage_to_nums(a.storage());
    let n = vals.len();
    let mut drop_set = vec![false; n];
    for &idx in indices {
        let i = canonicalize_axis(idx, n)?;
        drop_set[i] = true;
    }
    let out: Vec<_> = vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| if drop_set[i] { None } else { Some(v) })
        .collect();
    let res = NdArrayValue::from_storage(vec![out.len()], nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.insert`: insert values before the given index in a flattened 1-D array.
pub fn insert(arr: &CoreIrValue, index: usize, values: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{nums_to_storage, numpy_promote, storage_to_nums};
    let a = ndarray_host(arr)?;
    let v = ndarray_host(values)?;
    let dtype = numpy_promote(a.dtype(), v.dtype()).map_err(|e| shape_error(e.to_string()))?;
    let mut base = storage_to_nums(a.storage());
    let ins = storage_to_nums(v.storage());
    let pos = index.min(base.len());
    let tail = base.split_off(pos);
    base.extend(ins);
    base.extend(tail);
    let res = NdArrayValue::from_storage(vec![base.len()], nums_to_storage(&base, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.choose`: construct an array from an index array and a list of choice arrays.
pub fn choose(a: &CoreIrValue, choices: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{num_to_i128, nums_to_storage, numpy_promote, storage_to_nums};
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
        dtype = numpy_promote(dtype, value_dtype(c)?).map_err(|e| shape_error(e.to_string()))?;
    }
    let idx_b = ndarray_host(a)?
        .broadcast_to(&out_shape)
        .map_err(|e| shape_error(e.to_string()))?;
    let idx: Vec<i128> = storage_to_nums(idx_b.storage())
        .into_iter()
        .map(num_to_i128)
        .collect();
    let chs: Vec<Vec<crate::_src::ndarray_host::Num>> = choices
        .iter()
        .map(|c| {
            let b = ndarray_host(c)?
                .broadcast_to(&out_shape)
                .map_err(|e| shape_error(e.to_string()))?;
            Ok(storage_to_nums(b.storage()))
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let mut out = Vec::with_capacity(idx.len());
    for (i, &ci) in idx.iter().enumerate() {
        if ci < 0 || ci >= chs.len() as i128 {
            return Err(shape_error("invalid entry in choice array"));
        }
        out.push(chs[ci as usize][i]);
    }
    let res = NdArrayValue::from_storage(out_shape, nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.modf`: return the fractional and integral parts of an array, element-wise.
pub fn modf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let arr = ndarray_host(x)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let mut frac = Vec::with_capacity(vals.len());
    let mut integ = Vec::with_capacity(vals.len());
    for v in vals {
        let i = v.trunc();
        integ.push(i as f32);
        frac.push((v - i) as f32);
    }
    let f_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape.clone(),
        crate::_src::ndarray_host::NdArrayStorage::F32(frac),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let i_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(integ),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(f_arr) as CoreIrValue,
        std::sync::Arc::new(i_arr) as CoreIrValue,
    ))
}

/// `jnp.frexp`: decompose elements into mantissa `m` and exponent `e` with `x = m * 2^e`.
pub fn frexp(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let arr = ndarray_host(x)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let mut mant = Vec::with_capacity(vals.len());
    let mut exp = Vec::with_capacity(vals.len());
    for v in vals {
        if v == 0.0 || !v.is_finite() {
            mant.push(v as f32);
            exp.push(0i32);
        } else {
            let e = v.abs().log2().floor() as i32 + 1;
            let m = v / 2.0_f64.powi(e);
            mant.push(m as f32);
            exp.push(e);
        }
    }
    let m_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape.clone(),
        crate::_src::ndarray_host::NdArrayStorage::F32(mant),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let e_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(exp),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(m_arr) as CoreIrValue,
        std::sync::Arc::new(e_arr) as CoreIrValue,
    ))
}

/// `jnp.nextafter`: return the next floating-point value after `x1` towards `x2`.
pub fn nextafter(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = ndarray_host(x1)?;
    let b = ndarray_host(x2)?;
    let shape = broadcast_shapes(&[a.shape(), b.shape()])?;
    let a_b = a.broadcast_to(&shape).map_err(|e| shape_error(e.to_string()))?;
    let b_b = b.broadcast_to(&shape).map_err(|e| shape_error(e.to_string()))?;
    let v1 = storage_to_f64_vec(a_b)?;
    let v2 = storage_to_f64_vec(b_b)?;
    let out: Vec<f32> = v1
        .into_iter()
        .zip(v2)
        .map(|(x, y)| {
            let xf = x as f32;
            let yf = y as f32;
            if xf.is_nan() || yf.is_nan() {
                f32::NAN
            } else if xf == yf {
                yf
            } else if yf > xf {
                xf.next_up()
            } else {
                xf.next_down()
            }
        })
        .collect();
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.spacing`: return the distance between `x` and the nearest adjacent representable float.
pub fn spacing(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = ndarray_host(x)?;
    let shape = a.shape().to_vec();
    let vals = storage_to_f64_vec(a)?;
    let out: Vec<f32> = vals
        .into_iter()
        .map(|v| {
            let vf = v.abs() as f32;
            if !vf.is_finite() {
                f32::NAN
            } else {
                vf.next_up() - vf
            }
        })
        .collect();
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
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
