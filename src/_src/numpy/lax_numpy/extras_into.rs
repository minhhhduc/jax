use super::*;
use crate::_src::numpy::{array_creation, indexing, reductions, ufuncs, util};
use ndarray::{ArrayD, ArrayView1, ArrayViewD, IxDyn};
use num_complex::{Complex32, Complex64};

pub(super) fn promote_two_dtypes(left: DType, right: DType) -> Result<DType, CoreIrError> {
    if left == right {
        return Ok(left);
    }
    let cfg = crate::_src::abstract_arrays::dtype_config();
    crate::_src::dtypes::promote_types(
        &cfg,
        crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(left)),
        crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(right)),
    )
    .map_err(|e| CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, e.to_string())))
}

fn nanarg_extrema(a: &CoreIrValue, is_max: bool) -> Result<isize, CoreIrError> {
    let shape = host_shape(a)?;
    if shape.iter().product::<usize>() == 0 {
        return Ok(-1);
    }
    let dtype = value_dtype(a)?;
    let idx = if !crate::_src::dtypes::is_inexact(dtype) {
        let prepared = if dtype == DType::Bool {
            astype(a, DType::Int32)?
        } else {
            a.clone()
        };
        if is_max {
            argmax(&prepared, None, DType::Int32)?
        } else {
            argmin(&prepared, None, DType::Int32)?
        }
    } else {
        // Upstream `jax/_src/numpy/lax_numpy.py::_nanargmax` / `_nanargmin`.
        let nan_mask = ufuncs::isnan(a)?;
        let sentinel = if dtype == DType::Float64 {
            scalar_f64(if is_max {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            })?
        } else {
            let s = scalar_f32(if is_max {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            })?;
            if dtype == DType::Float32 {
                s
            } else {
                astype(&s, dtype)?
            }
        };
        let filled = where_(&nan_mask, &sentinel, a)?;
        let res = if is_max {
            argmax(&filled, None, DType::Int32)?
        } else {
            argmin(&filled, None, DType::Int32)?
        };
        let all_nan = reductions::all(&nan_mask, None, false)?;
        let minus_one = scalar_i32_val(-1)?;
        where_(&all_nan, &minus_one, &res)?
    };
    let host = device_to_ndarray::<i32>(&idx)?;
    host.iter()
        .next()
        .map(|&v| v as isize)
        .ok_or_else(|| shape_error("nanarg extrema returned empty result"))
}

/// `jnp.nanargmax`: return the index of the maximum value in the flattened array ignoring NaNs (`-1` if all-NaN).
pub fn nanargmax(a: &CoreIrValue) -> Result<isize, CoreIrError> {
    nanarg_extrema(a, true)
}

/// `jnp.nanargmin`: return the index of the minimum value in the flattened array ignoring NaNs (`-1` if all-NaN).
pub fn nanargmin(a: &CoreIrValue) -> Result<isize, CoreIrError> {
    nanarg_extrema(a, false)
}

/// `jnp.gradient`: return the gradient of a 1-D array using second-order accurate central differences.
pub fn gradient(f: &CoreIrValue, spacing: f64) -> Result<CoreIrValue, CoreIrError> {
    let n: usize = host_shape(f)?.iter().product();
    if n < 2 {
        return Err(shape_error(
            "Shape of array too small to calculate a numerical gradient, at least 2 elements are required.",
        ));
    }
    let fv = astype(&ravel(f)?, DType::Float32)?;
    let s = |v: f32, len: usize| -> Result<CoreIrValue, CoreIrError> {
        let sc = scalar_f32(v)?;
        lax::broadcast_in_dim(&sc, &[len], &[])
    };
    let first = lax::div(
        &lax::sub(&lax::slice(&fv, &[1], &[2], None)?, &lax::slice(&fv, &[0], &[1], None)?)?,
        &s(spacing as f32, 1)?,
    )?;
    let last = lax::div(
        &lax::sub(
            &lax::slice(&fv, &[n - 1], &[n], None)?,
            &lax::slice(&fv, &[n - 2], &[n - 1], None)?,
        )?,
        &s(spacing as f32, 1)?,
    )?;
    if n == 2 {
        return lax::concatenate(&[first, last], 0);
    }
    let mid = lax::div(
        &lax::sub(&lax::slice(&fv, &[2], &[n], None)?, &lax::slice(&fv, &[0], &[n - 2], None)?)?,
        &s((2.0 * spacing) as f32, n - 2)?,
    )?;
    lax::concatenate(&[first, mid, last], 0)
}

/// `jnp.cov`: estimate covariance matrix of 1-D or 2-D array `m` (each row is a variable).
pub fn cov(m: &CoreIrValue, ddof: f64) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(m)?;
    let (rows, cols) = match shape.as_slice() {
        [n] => (1, *n),
        [r, c] => (*r, *c),
        _ => return Err(shape_error("m has more than 2 dimensions")),
    };
    let out_shape: Vec<isize> = if rows == 1 { vec![] } else { vec![rows as isize, rows as isize] };
    if cols == 0 {
        let nan = scalar_f32(f32::NAN)?;
        return if rows == 1 {
            Ok(nan)
        } else {
            lax::broadcast_in_dim(&nan, &[rows, rows], &[])
        };
    }
    let mf = reshape(&astype(m, DType::Float32)?, &[rows as isize, cols as isize])?;
    let mu = reductions::mean(&mf, Some(&[1]), true)?;
    let mu_b = lax::broadcast_in_dim(&mu, &[rows, cols], &[0, 1])?;
    let centered = lax::sub(&mf, &mu_b)?;
    let ct = transpose(&centered, Some(&[1, 0]))?;
    let prod = lax::dot(&centered, &ct, None)?;
    let denom = scalar_f32(((cols as f64) - ddof) as f32)?;
    let cov_mat = lax::div(&prod, &lax::broadcast_in_dim(&denom, &[rows, rows], &[])?)?;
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
    let zero = scalar_f32(0.0)?;
    ufuncs::not_equal(&im, &zero)
}

/// `jnp.isreal`: returns a bool array where `imag(x) == 0`.
pub fn isreal(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let im = ufuncs::imag(x)?;
    let zero = scalar_f32(0.0)?;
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
    // Upstream `jax/_src/numpy/lax_numpy.py::flatnonzero`: `nonzero(ravel(a))[0]`.
    let mut cols = indexing::nonzero(&ravel(a)?, None, None)?;
    cols.pop()
        .ok_or_else(|| shape_error("flatnonzero expected one index array from nonzero"))
}

/// `jnp.indices`: return an array representing the indices of a grid.
pub fn indices(dimensions: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    // Upstream `jax/_src/numpy/lax_numpy.py::indices`: compose `lax.iota` + `broadcast_in_dim` + `stack`.
    if dimensions.is_empty() {
        return array_creation::zeros(&[0], DType::Int32);
    }
    let mut output = Vec::with_capacity(dimensions.len());
    for (axis, &dim) in dimensions.iter().enumerate() {
        let idx = lax::iota(DType::Int32, &[dim], 0)?;
        output.push(lax::broadcast_in_dim(&idx, dimensions, &[axis])?);
    }
    stack(&output, 0)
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
    // Upstream `jax/_src/numpy/lax_numpy.py::trim_zeros`: requires concrete input,
    // computes per-axis nonzero masks via `any`, finds bounds via `argmax(mask)`
    // and `shape[ax] - argmax(mask[::-1])`, then slices.
    if is_dynamic_tracer(filt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ConcretizationTypeError,
            "Error arose in the `filt` argument of trim_zeros()",
        )));
    }
    let shape = host_shape(filt)?;
    let rank = shape.len();
    let trim_f = trim.contains('f') || trim.contains('F');
    let trim_b = trim.contains('b') || trim.contains('B');
    if rank == 0 || (!trim_f && !trim_b) {
        return Ok(filt.clone());
    }
    let mut starts = vec![0usize; rank];
    let mut limits = shape.clone();
    for ax in 0..rank {
        let mask = if rank == 1 {
            if value_dtype(filt)? == DType::Bool {
                filt.clone()
            } else {
                astype(filt, DType::Bool)?
            }
        } else {
            let other_axes: Vec<isize> = (0..rank)
                .filter(|&i| i != ax)
                .map(|i| i as isize)
                .collect();
            reductions::any(filt, Some(&other_axes), false)?
        };
        let has_nz = reductions::any(&mask, None, false)?;
        let any_nonzero = device_to_ndarray::<bool>(&has_nz)?
            .iter()
            .next()
            .copied()
            .unwrap_or(false);
        if !any_nonzero {
            starts[ax] = 0;
            limits[ax] = 0;
            continue;
        }
        let mask_i32 = astype(&mask, DType::Int32)?;
        starts[ax] = if trim_f {
            let idx = argmax(&mask_i32, Some(0), DType::Int32)?;
            *device_to_ndarray::<i32>(&idx)?
                .iter()
                .next()
                .ok_or_else(|| shape_error("trim_zeros argmax returned empty result"))?
                as usize
        } else {
            0
        };
        limits[ax] = if trim_b {
            let rev = lax::rev(&mask_i32, &[0])?;
            let idx = argmax(&rev, Some(0), DType::Int32)?;
            let trailing = *device_to_ndarray::<i32>(&idx)?
                .iter()
                .next()
                .ok_or_else(|| shape_error("trim_zeros reverse argmax returned empty result"))?
                as usize;
            shape[ax] - trailing
        } else {
            shape[ax]
        };
    }
    lax::slice(filt, &starts, &limits, None)
}

/// `jnp.extract`: return the elements of an array that satisfy some condition.
pub fn extract(condition: &CoreIrValue, arr: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    // Upstream `jax/_src/numpy/lax_numpy.py::extract`: `compress(ravel(condition), ravel(arr))`.
    compress(&ravel(condition)?, &ravel(arr)?, None)
}

/// `jnp.compress`: return selected slices of an array along given axis (flattened when `axis` is `None`).
pub fn compress(condition: &CoreIrValue, a: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    let cond_shape = host_shape(condition)?;
    if cond_shape.len() != 1 {
        return Err(shape_error("condition must be a 1D array"));
    }
    let a_shape = host_shape(a)?;
    let target_len = match axis {
        None => a_shape.iter().product(),
        Some(ax) => a_shape[canonicalize_axis(ax, a_shape.len())?],
    };
    if is_dynamic_tracer(condition) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ConcretizationTypeError,
            "The size argument of jnp.compress must be specified in order to use jnp.compress within JAX transformations",
        )));
    }
    let cond_bool = if value_dtype(condition)? == DType::Bool {
        condition.clone()
    } else {
        astype(condition, DType::Bool)?
    };
    let mask = device_to_ndarray::<bool>(&cond_bool)?;
    let mut indices = Vec::new();
    for (i, &truthy) in mask.iter().enumerate() {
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
    let n_v = lax::broadcast_in_dim(&scalar_i32_val(n as i32)?, &[total], &[])?;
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

/// `jnp.vander`: generate a Vandermonde matrix over `lax` primitives.
pub fn vander(x: &CoreIrValue, n: Option<usize>, increasing: bool) -> Result<CoreIrValue, CoreIrError> {
    let rows: usize = host_shape(x)?.iter().product();
    let cols = n.unwrap_or(rows);
    if rows == 0 || cols == 0 {
        return array_creation::zeros(&[rows, cols], DType::Float32);
    }
    let xf = astype(&ravel(x)?, DType::Float32)?;
    let x_b = lax::broadcast_in_dim(&xf, &[rows, cols], &[0])?;
    let col_i = lax::iota(DType::Int32, &[cols], 0)?;
    let exp_i = if increasing {
        col_i
    } else {
        let max_c = lax::broadcast_in_dim(&scalar_i32_val((cols - 1) as i32)?, &[cols], &[])?;
        lax::sub(&max_c, &col_i)?
    };
    let exp_f = lax::broadcast_in_dim(
        &lax::convert_element_type(&exp_i, DType::Float32)?,
        &[rows, cols],
        &[1],
    )?;
    lax::pow(&x_b, &exp_f)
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
        let zero_u8 = array_creation::zeros(&[], DType::Uint8)?;
        lax::pad(&bits_u8, &zero_u8, &[(0, pad_n as isize, 0)])?
    } else {
        bits_u8
    };
    let grouped = reshape(&padded, &[nbytes as isize, 8])?;
    let base_shifts = lax::iota(DType::Uint8, &[8], 0)?;
    let sh_arr = if bitorder == "big" {
        lax::rev(&base_shifts, &[0])?
    } else {
        base_shifts
    };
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
    let base_shifts = lax::iota(DType::Uint8, &[8], 0)?;
    let sh_arr = if bitorder == "big" {
        lax::rev(&base_shifts, &[0])?
    } else {
        base_shifts
    };
    let sh_b = lax::broadcast_in_dim(&sh_arr, &[nbytes, 8], &[1])?;
    let one_b = array_creation::ones(&[nbytes, 8], DType::Uint8)?;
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
    let dtype = promote_two_dtypes(value_dtype(arr)?, value_dtype(values)?)?;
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
        dtype = promote_two_dtypes(dtype, value_dtype(c)?)?;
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
    let limit_s = scalar_i32_val(k as i32)?;
    let limit_i = lax::broadcast_in_dim(&limit_s, &[total], &[])?;
    let oob = lax::reduce_or(
        &lax::bitwise_or(&lax::lt(&a_flat, &zero_i)?, &lax::ge(&a_flat, &limit_i)?)?,
        &[0],
    )?;
    if device_to_ndarray::<bool>(&oob)?.iter().next() == Some(&true) {
        return Err(shape_error("invalid entry in choice array"));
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

/// `jnp.modf`: return the fractional and integral parts of an array, element-wise.
pub fn modf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let xf = astype(x, DType::Float32)?;
    let shape = host_shape(&xf)?;
    let zero = scalar_f32(0.0)?;
    let zero_b = if shape.is_empty() {
        zero
    } else {
        lax::broadcast_in_dim(&zero, &shape, &[])?
    };
    let integ = lax::select(&lax::ge(&xf, &zero_b)?, &lax::floor(&xf)?, &lax::ceil(&xf)?)?;
    let frac = lax::sub(&xf, &integ)?;
    Ok((frac, integ))
}

/// `jnp.frexp`: decompose elements into mantissa `m` and exponent `e` with `x = m * 2^e`
/// (`jax/_src/numpy/ufuncs.py:3206-3240`).
pub fn frexp(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let xf = astype(x, DType::Float32)?;
    let shape = host_shape(&xf)?;
    let u32_b = |v: u32| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_const(v, || {
            std::sync::Arc::new(TypedInt::new(BigInt::from(v), DType::Uint32)) as CoreIrValue
        })?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let i32_b = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_i32_val(v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let bitcast = |v: &CoreIrValue, dt: DType| -> Result<CoreIrValue, CoreIrError> {
        apply(
            lax::bitcast_convert_type_p(),
            std::slice::from_ref(v),
            lax::host_params(vec![("new_dtype", std::sync::Arc::new(dt) as CoreIrValue)]),
        )
    };
    let u = bitcast(&xf, DType::Uint32)?;
    let exp_mask = u32_b(0xFF)?;
    let mant_mask = u32_b(0x007F_FFFF)?;
    let sign_mask = u32_b(0x8000_0000)?;
    let nmant = u32_b(23)?;
    let sign = lax::bitwise_and(&u, &sign_mask)?;
    let exp = lax::bitwise_and(&lax::shift_right_logical(&u, &nmant)?, &exp_mask)?;
    let mant = lax::bitwise_and(&u, &mant_mask)?;
    let is_zero_or_sub = lax::eq(&exp, &u32_b(0)?)?;
    let is_inf_or_nan = lax::eq(&exp, &exp_mask)?;
    let m_norm_bits = lax::bitwise_or(
        &lax::bitwise_or(&sign, &lax::shift_left(&u32_b(126)?, &nmant)?)?,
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
        &lax::sub(&lax::convert_element_type(&exp, DType::Int32)?, &i32_b(126)?)?,
    )?;
    Ok((bitcast(&m_bits, DType::Float32)?, e))
}

/// `jnp.nextafter`: return the next floating-point value after `x1` towards `x2` (`chlo.next_after`).
pub fn nextafter(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let s1 = host_shape(x1)?;
    let s2 = host_shape(x2)?;
    let shape = broadcast_shapes(&[&s1, &s2])?;
    let prep = |v: &CoreIrValue, s: &[usize]| -> Result<CoreIrValue, CoreIrError> {
        let vf = astype(v, DType::Float32)?;
        if s == shape {
            Ok(vf)
        } else {
            let dims: Vec<usize> = (shape.len() - s.len()..shape.len()).collect();
            lax::broadcast_in_dim(&vf, &shape, &dims)
        }
    };
    lax::nextafter(&prep(x1, &s1)?, &prep(x2, &s2)?)
}

/// `jnp.spacing`: return the distance between `x` and the nearest adjacent representable float.
pub fn spacing(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let xf = astype(x, DType::Float32)?;
    let shape = host_shape(&xf)?;
    let f32_b = |v: f32| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_f32(v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let ax = lax::abs(&xf)?;
    let next = lax::nextafter(&ax, &f32_b(f32::INFINITY)?)?;
    let diff = lax::sub(&next, &ax)?;
    lax::select(&lax::is_finite(&ax)?, &diff, &f32_b(f32::NAN)?)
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

impl IntoArray for crate::_src::array::Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self) as CoreIrValue)
    }
}

impl IntoArray for &crate::_src::array::Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.clone()) as CoreIrValue)
    }
}

impl<T: PjrtElement> IntoArray for ArrayViewD<'_, T> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        device_put_core(self)
    }
}

impl<T: PjrtElement> IntoArray for ArrayD<T> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        device_put_core(self.view())
    }
}

impl<T: PjrtElement> IntoArray for &ArrayD<T> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        device_put_core(self.view())
    }
}

impl IntoArray for f32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_f32(self)
    }
}

impl IntoArray for f64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_f64(self)
    }
}

impl IntoArray for i32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_i32_val(self)
    }
}

impl IntoArray for i64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_i64(self)
    }
}

impl IntoArray for bool {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_const(self, || std::sync::Arc::new(self) as CoreIrValue)
    }
}

macro_rules! impl_into_array_int_scalars {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoArray for $ty {
                fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
                    scalar_const(self, || {
                        std::sync::Arc::new(TypedInt::new(
                            BigInt::from(self),
                            <$ty as PjrtElement>::DTYPE,
                        )) as CoreIrValue
                    })
                }
            }
        )*
    };
}

impl_into_array_int_scalars!(i8, i16, u8, u16, u32, u64);

impl IntoArray for Complex32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_const(self, || {
            std::sync::Arc::new(TypedComplex::new(
                f64::from(self.re),
                f64::from(self.im),
                DType::Complex64,
            )) as CoreIrValue
        })
    }
}

impl IntoArray for Complex64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        scalar_const(self, || {
            std::sync::Arc::new(TypedComplex::new(self.re, self.im, DType::Complex128))
                as CoreIrValue
        })
    }
}

macro_rules! impl_into_array_1d {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoArray for &[$ty] {
                fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
                    device_put_core(ArrayView1::from(self).into_dyn())
                }
            }

            impl IntoArray for Vec<$ty> {
                fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
                    self.as_slice().into_jax_array()
                }
            }

            impl<const N: usize> IntoArray for [$ty; N] {
                fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
                    self.as_slice().into_jax_array()
                }
            }

            impl<const N: usize> IntoArray for &[$ty; N] {
                fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
                    self.as_slice().into_jax_array()
                }
            }
        )*
    };
}

impl_into_array_1d!(f32, f64, i32, i64, bool);

/// `jnp.asarray`: convert Rust scalars, slices, arrays, `Vec`s, `ndarray` views/arrays,
/// or native `Array` handles into a [`CoreIrValue`].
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

/// Place a host view with an explicit shape, preserving the source
/// shape-size validation before the transfer boundary.
fn host_array<T: PjrtElement>(
    values: ArrayViewD<'_, T>,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let expected = util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let host = ArrayD::from_shape_vec(IxDyn(shape), values.iter().copied().collect())
        .map_err(|e| shape_error(e.to_string()))?;
    device_put_core(host.view())
}

/// Construct a shaped `Float32` array from a host view.
pub fn array_from_f32(
    values: ArrayViewD<'_, f32>,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    host_array(values, shape)
}

/// Construct a shaped `Float64` array from a host view.
pub fn array_from_f64(
    values: ArrayViewD<'_, f64>,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    host_array(values, shape)
}

/// Construct a shaped `Int32` array from a host view.
pub fn array_from_i32(
    values: ArrayViewD<'_, i32>,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    host_array(values, shape)
}

/// Construct a shaped `Int64` array from a host view.
pub fn array_from_i64(
    values: ArrayViewD<'_, i64>,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    host_array(values, shape)
}

/// Construct a 0-D `Float32` scalar [`CoreIrValue`].
pub fn scalar_f32(value: f32) -> Result<CoreIrValue, CoreIrError> {
    scalar_const(value, || {
        std::sync::Arc::new(TypedFloat::new(f64::from(value), DType::Float32)) as CoreIrValue
    })
}

/// Construct a 0-D `Float64` scalar [`CoreIrValue`].
pub fn scalar_f64(value: f64) -> Result<CoreIrValue, CoreIrError> {
    scalar_const(value, || {
        std::sync::Arc::new(TypedFloat::new(value, DType::Float64)) as CoreIrValue
    })
}

/// Construct a 0-D `Int32` scalar [`CoreIrValue`].
pub fn scalar_i32_val(value: i32) -> Result<CoreIrValue, CoreIrError> {
    scalar_const(value, || {
        std::sync::Arc::new(TypedInt::new(BigInt::from(value), DType::Int32)) as CoreIrValue
    })
}

/// Construct a 0-D `Int64` scalar [`CoreIrValue`].
pub fn scalar_i64(value: i64) -> Result<CoreIrValue, CoreIrError> {
    scalar_const(value, || {
        std::sync::Arc::new(TypedInt::new(BigInt::from(value), DType::Int64)) as CoreIrValue
    })
}
