use super::*;
use crate::_src::numpy::{array_creation, indexing, reductions, ufuncs};

/// `jnp.matrix_transpose`: transposes the last two axes of `x`.
pub fn matrix_transpose(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    if rank < 2 {
        return Err(shape_error("matrix_transpose requires at least a 2-D array"));
    }
    swapaxes(x, (rank - 1) as isize, (rank - 2) as isize)
}

/// `jnp.broadcast_shapes`: computes the NumPy-broadcasted output shape of `shapes`.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>, CoreIrError> {
    let max_rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; max_rank];
    for &shape in shapes {
        let offset = max_rank - shape.len();
        for (i, &dim) in shape.iter().enumerate() {
            let cur = out[offset + i];
            if cur == 1 {
                out[offset + i] = dim;
            } else if dim != 1 && dim != cur {
                return Err(shape_error(format!(
                    "Incompatible shapes for broadcasting: {cur} vs {dim}"
                )));
            }
        }
    }
    Ok(out)
}

/// `jnp.rollaxis`: roll the specified axis backwards until it lies in `start`.
pub fn rollaxis(a: &CoreIrValue, axis: isize, start: isize) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(a)?.len();
    let ax = canonicalize_axis(axis, rank)?;
    let st = if start < 0 {
        let s = rank as isize + start;
        if s < 0 {
            return Err(shape_error(format!(
                "start={start} must satisfy -{rank}<=start<={rank}"
            )));
        }
        s as usize
    } else {
        start as usize
    };
    if st > rank {
        return Err(shape_error(format!(
            "start={start} must satisfy -{rank}<=start<={rank}"
        )));
    }
    if st == ax {
        return Ok(a.clone());
    }
    let dest = if ax < st { st - 1 } else { st };
    moveaxis(a, ax as isize, dest as isize)
}

/// `jnp.ndim`: return the number of dimensions of an array.
pub fn ndim(a: &CoreIrValue) -> Result<usize, CoreIrError> {
    Ok(host_shape(a)?.len())
}

/// `jnp.shape`: return the shape of an array.
pub fn shape(a: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    host_shape(a)
}

/// `jnp.size`: return the number of elements along a given axis (or total if `None`).
pub fn size(a: &CoreIrValue, axis: Option<isize>) -> Result<usize, CoreIrError> {
    let s = host_shape(a)?;
    match axis {
        None => Ok(s.iter().product()),
        Some(ax) => Ok(s[canonicalize_axis(ax, s.len())?]),
    }
}

/// `jnp.average`: compute the (optionally weighted) average along the specified axis.
pub fn average(
    a: &CoreIrValue,
    axis: Option<&[isize]>,
    weights: Option<&CoreIrValue>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    match weights {
        None => reductions::mean(a, axis, keepdims),
        Some(w) => {
            let a_shape = host_shape(a)?;
            let w_shape = host_shape(w)?;
            let w_aligned = if w_shape == a_shape {
                w.clone()
            } else {
                match axis {
                    None => {
                        return Err(shape_error(
                            "Axis must be specified when shapes of a and weights differ.",
                        ));
                    }
                    Some([ax]) if w_shape.len() == 1 => {
                        let norm = canonicalize_axis(*ax, a_shape.len())?;
                        let mut target = vec![1isize; a_shape.len()];
                        target[norm] = w_shape[0] as isize;
                        reshape(w, &target)?
                    }
                    Some(_) => w.clone(),
                }
            };
            let num =
                reductions::sum(&ufuncs::multiply(a, &w_aligned)?, axis, keepdims)?;
            let den = reductions::sum(&w_aligned, axis, keepdims)?;
            ufuncs::true_divide(&num, &den)
        }
    }
}

/// `jnp.isclose`: returns a boolean array where `|a - b| <= atol + rtol * |b|`.
pub fn isclose(
    a: &CoreIrValue,
    b: &CoreIrValue,
    rtol: f32,
    atol: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let diff = ufuncs::abs(&ufuncs::subtract(a, b)?)?;
    let rtol_s = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(rtol))?;
    let atol_s = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(atol))?;
    let tol = ufuncs::add(&atol_s, &ufuncs::multiply(&rtol_s, &ufuncs::abs(b)?)?)?;
    let finite = ufuncs::logical_and(
        &ufuncs::isfinite(a)?,
        &ufuncs::isfinite(b)?,
    )?;
    let close = ufuncs::logical_and(&finite, &ufuncs::less_equal(&diff, &tol)?)?;
    ufuncs::logical_or(&ufuncs::equal(a, b)?, &close)
}

/// `jnp.allclose`: returns true if two arrays are element-wise equal within a tolerance.
pub fn allclose(
    a: &CoreIrValue,
    b: &CoreIrValue,
    rtol: f32,
    atol: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let close = isclose(a, b, rtol, atol)?;
    reductions::all(&close, None, false)
}

/// `jnp.signbit`: returns element-wise `True` where the IEEE sign bit is set (including `-0.0` and `-NaN`).
pub fn signbit(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        let zero = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
        return ufuncs::less(x, &zero);
    }
    use crate::_src::ndarray_host::NdArrayStorage;
    let arr = ndarray_host(x)?;
    let flags: Vec<bool> = match arr.storage() {
        NdArrayStorage::F32(v) => v.iter().map(|val| val.is_sign_negative()).collect(),
        NdArrayStorage::F64(v) => v.iter().map(|val| val.is_sign_negative()).collect(),
        NdArrayStorage::I8(v) => v.iter().map(|&val| val < 0).collect(),
        NdArrayStorage::I16(v) => v.iter().map(|&val| val < 0).collect(),
        NdArrayStorage::I32(v) => v.iter().map(|&val| val < 0).collect(),
        NdArrayStorage::I64(v) => v.iter().map(|&val| val < 0).collect(),
        _ => vec![false; arr.size()],
    };
    let out = NdArrayValue::from_storage(arr.shape().to_vec(), NdArrayStorage::Bool(flags))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(out) as CoreIrValue)
}

/// `jnp.sinc`: normalized sinc function `sin(pi * x) / (pi * x)` with `sinc(0) = 1`.
pub fn sinc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !is_dynamic_tracer(x) {
        let arr = ndarray_host(x)?;
        let shape = arr.shape().to_vec();
        let vals = storage_to_f64_vec(arr)?;
        let out: Vec<f32> = vals
            .into_iter()
            .map(|v| {
                if v == 0.0 {
                    1.0
                } else if v.is_finite() && v.fract() == 0.0 {
                    0.0
                } else {
                    let pv = std::f64::consts::PI * v;
                    (pv.sin() / pv) as f32
                }
            })
            .collect();
        let res = NdArrayValue::from_storage(shape, crate::_src::ndarray_host::NdArrayStorage::F32(out))
            .map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(res) as CoreIrValue);
    }
    let pi = array_creation::full(
        &[],
        crate::_src::ndarray_host::NdArrayScalar::F32(std::f32::consts::PI),
    )?;
    let one = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(1.0))?;
    let zero = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let is_zero = ufuncs::equal(x, &zero)?;
    let safe_x = where_(&is_zero, &one, x)?;
    let pix = ufuncs::multiply(&pi, &safe_x)?;
    let ratio = ufuncs::true_divide(&ufuncs::sin(&pix)?, &pix)?;
    where_(&is_zero, &one, &ratio)
}

/// `jnp.heaviside`: Heaviside step function `0` for `x1 < 0`, `x2` for `x1 == 0`, `1` for `x1 > 0`.
pub fn heaviside(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let one = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(1.0))?;
    let is_neg = ufuncs::less(x1, &zero)?;
    let is_zero = ufuncs::equal(x1, &zero)?;
    let non_neg = where_(&is_zero, x2, &one)?;
    let step = where_(&is_neg, &zero, &non_neg)?;
    where_(&ufuncs::isnan(x1)?, x1, &step)
}

/// `jnp.copysign`: change the sign of `x1` to that of `x2`, element-wise.
pub fn copysign(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let raw = crate::_src::ndarray_host::numpy_promote(value_dtype(x1)?, value_dtype(x2)?)
        .map_err(|e| shape_error(e.to_string()))?;
    let promoted = crate::_src::dtypes::canonicalize_dtype(
        &crate::_src::abstract_arrays::dtype_config(),
        raw,
    );
    let x1_p = astype(x1, promoted)?;
    let x2_p = astype(x2, promoted)?;
    let mag = ufuncs::abs(&x1_p)?;
    let neg_mag = ufuncs::negative(&mag)?;
    where_(&signbit(&x2_p)?, &neg_mag, &mag)
}

/// `jnp.fix` / `jnp.trunc`: round to nearest integer towards zero.
pub fn fix(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let is_non_neg = ufuncs::greater_equal(x, &zero)?;
    where_(&is_non_neg, &ufuncs::floor(x)?, &ufuncs::ceil(x)?)
}

pub fn trunc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fix(x)
}

/// `jnp.round` / `jnp.around`: evenly round to the given number of decimals.
pub fn round(a: &CoreIrValue, decimals: i32) -> Result<CoreIrValue, CoreIrError> {
    let dtype = value_dtype(a)?;
    if matches!(
        dtype.kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
    ) {
        if decimals < 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "integer np.round not implemented for decimals < 0",
            )));
        }
        return Ok(a.clone());
    }
    if decimals == 0 {
        return ufuncs::rint(a);
    }
    let scale = 10.0_f32.powi(decimals);
    let factor = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(scale))?;
    let scaled = ufuncs::multiply(a, &factor)?;
    let rounded = ufuncs::rint(&scaled)?;
    ufuncs::divide(&rounded, &factor)
}

pub fn around(a: &CoreIrValue, decimals: i32) -> Result<CoreIrValue, CoreIrError> {
    round(a, decimals)
}

/// `jnp.angle`: return the angle of the complex argument (for real arrays, 0 for >= 0 and pi for < 0).
pub fn angle(z: &CoreIrValue, deg: bool) -> Result<CoreIrValue, CoreIrError> {
    let re = ufuncs::real(z)?;
    let im = ufuncs::imag(z)?;
    let rad = ufuncs::arctan2(&im, &re)?;
    if deg {
        ufuncs::rad2deg(&rad)
    } else {
        Ok(rad)
    }
}

/// `jnp.broadcast_arrays`: broadcast any number of arrays against each other.
pub fn broadcast_arrays(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if args.is_empty() {
        return Ok(Vec::new());
    }
    let shapes: Vec<Vec<usize>> = args
        .iter()
        .map(host_shape)
        .collect::<Result<Vec<_>, _>>()?;
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let target = broadcast_shapes(&shape_refs)?;
    args.iter().map(|a| broadcast_to(a, &target)).collect()
}

/// `jnp.array_split`: split an array into multiple sub-arrays along `axis` (sizes may differ by at most 1).
pub fn array_split(
    ary: &CoreIrValue,
    sections: usize,
    axis: isize,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if sections == 0 {
        return Err(shape_error("number sections must be larger than 0"));
    }
    let shape = host_shape(ary)?;
    let ax = canonicalize_axis(axis, shape.len())?;
    let total = shape[ax];
    let neach = total / sections;
    let extras = total % sections;
    let mut out = Vec::with_capacity(sections);
    let mut cursor = 0usize;
    for i in 0..sections {
        let len = neach + usize::from(i < extras);
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        starts[ax] = cursor;
        limits[ax] = cursor + len;
        cursor += len;
        out.push(crate::_src::lax::lax::slice(ary, &starts, &limits, None)?);
    }
    Ok(out)
}

/// `jnp.unstack`: split an array into a sequence of arrays along `axis`, removing that axis.
pub fn unstack(x: &CoreIrValue, axis: isize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let shape = host_shape(x)?;
    let ax = canonicalize_axis(axis, shape.len())?;
    let n = shape[ax];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        starts[ax] = i;
        limits[ax] = i + 1;
        let sliced = crate::_src::lax::lax::slice(x, &starts, &limits, None)?;
        out.push(squeeze(&sliced, Some(&[ax as isize]))?);
    }
    Ok(out)
}

/// `jnp.trapezoid`: integrate 1-D array `y` using the composite trapezoidal rule.
pub fn trapezoid(
    y: &CoreIrValue,
    x: Option<&CoreIrValue>,
    dx: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(y)?;
    let len = *shape
        .last()
        .ok_or_else(|| shape_error("trapezoid requires at least 1-D input"))?;
    if len < 2 {
        return array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0));
    }
    let last_ax = shape.len() - 1;
    let mut s1 = vec![0usize; shape.len()];
    let l1 = shape.clone();
    s1[last_ax] = 1;
    let s0 = vec![0usize; shape.len()];
    let mut l0 = shape.clone();
    l0[last_ax] = len - 1;
    let y0 = crate::_src::lax::lax::slice(y, &s0, &l0, None)?;
    let y1 = crate::_src::lax::lax::slice(y, &s1, &l1, None)?;
    let half = array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.5))?;
    let avg = ufuncs::multiply(&half, &ufuncs::add(&y0, &y1)?)?;
    let d = match x {
        None => array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(dx))?,
        Some(xv) => {
            let xs = host_shape(xv)?;
            let xax = xs.len().saturating_sub(1);
            let mut xs1 = vec![0usize; xs.len()];
            let xl1 = xs.clone();
            xs1[xax] = 1;
            let xs0 = vec![0usize; xs.len()];
            let mut xl0 = xs.clone();
            xl0[xax] = xs[xax].saturating_sub(1);
            let x0 = crate::_src::lax::lax::slice(xv, &xs0, &xl0, None)?;
            let x1 = crate::_src::lax::lax::slice(xv, &xs1, &xl1, None)?;
            ufuncs::subtract(&x1, &x0)?
        }
    };
    let prod = ufuncs::multiply(&avg, &d)?;
    reductions::sum(&prod, Some(&[last_ax as isize]), false)
}

pub(super) fn storage_to_f64_vec(arr: impl std::borrow::Borrow<crate::_src::ndarray_host::NdArrayValue>) -> Result<Vec<f64>, CoreIrError> {
    use crate::_src::ndarray_host::NdArrayStorage;
    match arr.borrow().storage() {
        NdArrayStorage::F32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        NdArrayStorage::F64(v) => Ok(v.clone()),
        NdArrayStorage::I32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        NdArrayStorage::I64(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        NdArrayStorage::Bool(v) => Ok(v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect()),
        other => Err(shape_error(format!("unsupported storage for float conversion: {other:?}"))),
    }
}

/// `jnp.diag_indices`: return the indices to access the main diagonal of an array.
pub fn diag_indices(n: usize, ndim: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let idx: Vec<i32> = (0..n as i32).collect();
    let arr = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![n],
            crate::_src::ndarray_host::NdArrayStorage::I32(idx),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    Ok(vec![arr; ndim])
}

/// `jnp.triu_indices`: return the indices for the upper-triangle of an `(n, m)` array.
pub fn triu_indices(
    n: usize,
    k: isize,
    m: Option<usize>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let cols = m.unwrap_or(n);
    let mut rows = Vec::new();
    let mut cs = Vec::new();
    for i in 0..n {
        for j in 0..cols {
            if (j as isize) - (i as isize) >= k {
                rows.push(i as i32);
                cs.push(j as i32);
            }
        }
    }
    let len = rows.len();
    let r = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(rows),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let c = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(cs),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    Ok((r, c))
}

/// `jnp.tril_indices`: return the indices for the lower-triangle of an `(n, m)` array.
pub fn tril_indices(
    n: usize,
    k: isize,
    m: Option<usize>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let cols = m.unwrap_or(n);
    let mut rows = Vec::new();
    let mut cs = Vec::new();
    for i in 0..n {
        for j in 0..cols {
            if (j as isize) - (i as isize) <= k {
                rows.push(i as i32);
                cs.push(j as i32);
            }
        }
    }
    let len = rows.len();
    let r = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(rows),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let c = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(cs),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    Ok((r, c))
}

/// `jnp.digitize`: return the indices of the bins to which each value in `x` belongs.
pub fn digitize(
    x: &CoreIrValue,
    bins: &CoreIrValue,
    right: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let x_arr = ndarray_host(x)?;
    let b_arr = ndarray_host(bins)?;
    if b_arr.shape().len() != 1 {
        return Err(shape_error("bins must be a 1-dimensional array"));
    }
    let shape = x_arr.shape().to_vec();
    let xs = storage_to_f64_vec(x_arr)?;
    let bs = storage_to_f64_vec(b_arr)?;
    let decreasing = bs.len() > 1 && bs[0] > bs[bs.len() - 1];
    let mut out = Vec::with_capacity(xs.len());
    for val in xs {
        let mut idx = 0i32;
        for &b in &bs {
            let cond = if decreasing {
                if right { val <= b } else { val < b }
            } else if right {
                val > b
            } else {
                val >= b
            };
            if cond {
                idx += 1;
            }
        }
        out.push(idx);
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.interp`: one-dimensional linear interpolation.
pub fn interp(
    x: &CoreIrValue,
    xp: &CoreIrValue,
    fp: &CoreIrValue,
    left: Option<f64>,
    right: Option<f64>,
) -> Result<CoreIrValue, CoreIrError> {
    let x_arr = ndarray_host(x)?;
    let xp_arr = ndarray_host(xp)?;
    let fp_arr = ndarray_host(fp)?;
    if xp_arr.shape().len() != 1
        || fp_arr.shape().len() != 1
        || xp_arr.shape()[0] != fp_arr.shape()[0]
    {
        return Err(shape_error(
            "xp and fp must be one-dimensional arrays of equal size",
        ));
    }
    let shape = x_arr.shape().to_vec();
    let xs = storage_to_f64_vec(x_arr)?;
    let xps = storage_to_f64_vec(xp_arr)?;
    let fps = storage_to_f64_vec(fp_arr)?;
    if xps.is_empty() {
        return Err(shape_error("xp and fp must be non-empty and have the same length"));
    }
    let lval = left.unwrap_or(fps[0]);
    let rval = right.unwrap_or(fps[fps.len() - 1]);
    let mut out = Vec::with_capacity(xs.len());
    for v in xs {
        if v.is_nan() {
            out.push(f32::NAN);
        } else if v < xps[0] {
            out.push(lval as f32);
        } else if v > xps[xps.len() - 1] {
            out.push(rval as f32);
        } else if xps.len() == 1 {
            out.push(fps[0] as f32);
        } else {
            let mut pos = 0usize;
            while pos + 1 < xps.len() && xps[pos + 1] <= v {
                pos += 1;
            }
            if pos + 1 >= xps.len() {
                out.push(fps[fps.len() - 1] as f32);
            } else {
                let x0 = xps[pos];
                let x1 = xps[pos + 1];
                let f0 = fps[pos];
                let f1 = fps[pos + 1];
                if v == x0 {
                    out.push(f0 as f32);
                } else if v == x1 {
                    out.push(f1 as f32);
                } else {
                    let t = if x1 == x0 { 0.0 } else { (v - x0) / (x1 - x0) };
                    out.push(((1.0 - t) * f0 + t * f1) as f32);
                }
            }
        }
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unwrap`: unwrap a 1-D phase array by changing deltas between values to their `period` complement.
pub fn unwrap(p: &CoreIrValue, discont: Option<f64>, period: f64) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(p)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    if vals.is_empty() {
        return Ok(p.clone());
    }
    let d = discont.unwrap_or(period * 0.5);
    let mut out = Vec::with_capacity(vals.len());
    out.push(vals[0] as f32);
    let mut offset = 0.0_f64;
    for i in 1..vals.len() {
        let mut diff = vals[i] - vals[i - 1];
        if diff.abs() > d {
            let half = period * 0.5;
            let wrapped = (diff + half).rem_euclid(period) - half;
            let adj = if wrapped == -half && diff > 0.0 {
                half
            } else {
                wrapped
            };
            offset += adj - diff;
        }
        diff = vals[i] + offset;
        out.push(diff as f32);
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.convolve`: discrete, linear convolution of two 1-D sequences (`mode`: "full", "same", "valid").
pub fn convolve(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    let av = storage_to_f64_vec(ndarray_host(a)?)?;
    let vv = storage_to_f64_vec(ndarray_host(v)?)?;
    if av.is_empty() || vv.is_empty() {
        return Err(shape_error("convolve inputs cannot be empty"));
    }
    let full_len = av.len() + vv.len() - 1;
    let mut full = vec![0.0_f64; full_len];
    for (i, &x) in av.iter().enumerate() {
        for (j, &y) in vv.iter().enumerate() {
            full[i + j] += x * y;
        }
    }
    let slice: Vec<f32> = match mode {
        "full" => full.into_iter().map(|x| x as f32).collect(),
        "same" => {
            let out_len = av.len().max(vv.len());
            let start = (full_len - out_len) / 2;
            full[start..start + out_len].iter().map(|&x| x as f32).collect()
        }
        "valid" => {
            let out_len = av.len().max(vv.len()) - av.len().min(vv.len()) + 1;
            let start = av.len().min(vv.len()) - 1;
            full[start..start + out_len].iter().map(|&x| x as f32).collect()
        }
        other => return Err(shape_error(format!("unsupported convolve mode: {other}"))),
    };
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![slice.len()],
        crate::_src::ndarray_host::NdArrayStorage::F32(slice),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.correlate`: cross-correlation of two 1-D sequences (`mode`: "full", "same", "valid").
pub fn correlate(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    let v_rev = indexing::flip(v, None)?;
    convolve(a, &v_rev, mode)
}

/// `jnp.cross`: cross product of two 3-D vectors (broadcast across leading batch dimensions).
pub fn cross(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_arr = ndarray_host(a)?;
    let b_arr = ndarray_host(b)?;
    let a_shape = a_arr.shape();
    let b_shape = b_arr.shape();
    if a_shape.last() != Some(&3) || b_shape.last() != Some(&3) {
        return Err(shape_error("Dimension must be 3 for cross product"));
    }
    let batch = broadcast_shapes(&[&a_shape[..a_shape.len() - 1], &b_shape[..b_shape.len() - 1]])?;
    let mut target = batch;
    target.push(3);
    let dtype = crate::_src::ndarray_host::numpy_promote(a_arr.dtype(), b_arr.dtype())
        .map_err(|e| shape_error(e.to_string()))?;
    let a_b = a_arr
        .cast(dtype)
        .and_then(|x| x.broadcast_to(&target))
        .map_err(|e| shape_error(e.to_string()))?;
    let b_b = b_arr
        .cast(dtype)
        .and_then(|x| x.broadcast_to(&target))
        .map_err(|e| shape_error(e.to_string()))?;
    let av = crate::_src::ndarray_host::storage_to_nums(a_b.storage());
    let bv = crate::_src::ndarray_host::storage_to_nums(b_b.storage());
    let mut out = Vec::with_capacity(av.len());
    let is_int = matches!(
        dtype.kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
    );
    for chunk in (0..av.len()).step_by(3) {
        if is_int {
            let a0 = crate::_src::ndarray_host::num_to_i128(av[chunk]);
            let a1 = crate::_src::ndarray_host::num_to_i128(av[chunk + 1]);
            let a2 = crate::_src::ndarray_host::num_to_i128(av[chunk + 2]);
            let b0 = crate::_src::ndarray_host::num_to_i128(bv[chunk]);
            let b1 = crate::_src::ndarray_host::num_to_i128(bv[chunk + 1]);
            let b2 = crate::_src::ndarray_host::num_to_i128(bv[chunk + 2]);
            out.push(crate::_src::ndarray_host::Num::I(a1 * b2 - a2 * b1));
            out.push(crate::_src::ndarray_host::Num::I(a2 * b0 - a0 * b2));
            out.push(crate::_src::ndarray_host::Num::I(a0 * b1 - a1 * b0));
        } else {
            let a0 = crate::_src::ndarray_host::num_to_f64(av[chunk]);
            let a1 = crate::_src::ndarray_host::num_to_f64(av[chunk + 1]);
            let a2 = crate::_src::ndarray_host::num_to_f64(av[chunk + 2]);
            let b0 = crate::_src::ndarray_host::num_to_f64(bv[chunk]);
            let b1 = crate::_src::ndarray_host::num_to_f64(bv[chunk + 1]);
            let b2 = crate::_src::ndarray_host::num_to_f64(bv[chunk + 2]);
            out.push(crate::_src::ndarray_host::Num::F(a1 * b2 - a2 * b1));
            out.push(crate::_src::ndarray_host::Num::F(a2 * b0 - a0 * b2));
            out.push(crate::_src::ndarray_host::Num::F(a0 * b1 - a1 * b0));
        }
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        target,
        crate::_src::ndarray_host::nums_to_storage(&out, dtype),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.bincount`: count number of occurrences of each value in array of non-negative ints.
pub fn bincount(
    x: &CoreIrValue,
    weights: Option<&CoreIrValue>,
    minlength: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let x_arr = ndarray_host(x)?;
    if !matches!(
        x_arr.dtype().kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "x argument to bincount must have an integer type",
        )));
    }
    if x_arr.shape().len() != 1 {
        return Err(shape_error("only 1-dimensional input supported."));
    }
    let xv: Vec<i128> = crate::_src::ndarray_host::storage_to_nums(x_arr.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_i128)
        .collect();
    let max_val = xv.iter().map(|&v| v.max(0) as usize).max().unwrap_or(0);
    let len = if xv.is_empty() {
        minlength
    } else {
        (max_val + 1).max(minlength)
    };
    if let Some(w) = weights {
        let wv = storage_to_f64_vec(ndarray_host(w)?)?;
        if wv.len() != xv.len() {
            return Err(shape_error("weights and x must have the same length"));
        }
        let mut out = vec![0.0_f64; len];
        for (&bin, &weight) in xv.iter().zip(wv.iter()) {
            out[bin.max(0) as usize] += weight;
        }
        let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::F32(out.into_iter().map(|v| v as f32).collect()),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    } else {
        let mut out = vec![0i32; len];
        for &bin in &xv {
            out[bin.max(0) as usize] += 1;
        }
        let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(out),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

/// `jnp.histogram`: compute the histogram of a dataset.
pub fn histogram(
    a: &CoreIrValue,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    if bins == 0 {
        return Err(shape_error("bins must be positive"));
    }
    let av = storage_to_f64_vec(ndarray_host(a)?)?;
    let (lo, hi) = match range {
        Some((lo, hi)) => {
            if lo == hi {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            }
        }
        None => {
            let min_v = av.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = av.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !min_v.is_finite() || !max_v.is_finite() {
                (0.0, 1.0)
            } else if min_v == max_v {
                (min_v - 0.5, max_v + 0.5)
            } else {
                (min_v, max_v)
            }
        }
    };
    let width = (hi - lo) / bins as f64;
    let edges: Vec<f32> = (0..=bins).map(|i| (lo + i as f64 * width) as f32).collect();
    let mut counts = vec![0.0_f32; bins];
    for v in av {
        if v.is_nan() || v < lo || v > hi {
            continue;
        }
        let idx = if v == hi {
            bins - 1
        } else {
            ((v - lo) / width).floor() as usize
        };
        counts[idx.min(bins - 1)] += 1.0;
    }
    let c_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![bins],
        crate::_src::ndarray_host::NdArrayStorage::F32(counts),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let e_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![bins + 1],
        crate::_src::ndarray_host::NdArrayStorage::F32(edges),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(c_arr) as CoreIrValue,
        std::sync::Arc::new(e_arr) as CoreIrValue,
    ))
}

/// `jnp.ravel_multi_index`: converts a tuple of coordinate arrays into a flat index array.
pub fn ravel_multi_index(multi_index: &[CoreIrValue], dims: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    if multi_index.len() != dims.len() {
        return Err(shape_error("multi_index length must match dims length"));
    }
    if dims.is_empty() {
        return Ok(std::sync::Arc::new(
            crate::_src::ndarray_host::NdArrayValue::from_storage(
                vec![],
                crate::_src::ndarray_host::NdArrayStorage::I32(vec![0]),
            )
            .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue);
    }
    let mut total_u128 = 1u128;
    for &d in dims {
        total_u128 = total_u128.saturating_mul(d as u128);
    }
    if total_u128 > i32::MAX as u128 {
        return Err(shape_error("not large enough to hold flattened index"));
    }
    let shapes: Vec<Vec<usize>> = multi_index
        .iter()
        .map(host_shape)
        .collect::<Result<Vec<_>, _>>()?;
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let out_shape = broadcast_shapes(&shape_refs)?;
    let coords: Vec<Vec<i128>> = multi_index
        .iter()
        .map(|c| {
            let h = ndarray_host(c)?;
            let b = h
                .broadcast_to(&out_shape)
                .map_err(|e| shape_error(e.to_string()))?;
            Ok(crate::_src::ndarray_host::storage_to_nums(b.storage())
                .into_iter()
                .map(crate::_src::ndarray_host::num_to_i128)
                .collect())
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let n: usize = out_shape.iter().product();
    let mut out = vec![0i32; n];
    for i in 0..n {
        let mut flat = 0i128;
        for (axis, &dim) in dims.iter().enumerate() {
            let c = coords[axis][i];
            if c < 0 || c >= dim as i128 {
                return Err(shape_error("invalid entry in coordinates array"));
            }
            flat = flat * dim as i128 + c;
        }
        out[i] = flat as i32;
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        out_shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unravel_index`: converts flat indices into coordinate arrays for the given `shape`.
pub fn unravel_index(indices: &CoreIrValue, shape: &[usize]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let idx_arr = ndarray_host(indices)?;
    let out_shape = idx_arr.shape().to_vec();
    let idx: Vec<i128> = crate::_src::ndarray_host::storage_to_nums(idx_arr.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_i128)
        .collect();
    let rank = shape.len();
    let total: usize = shape.iter().product();
    let mut cols = vec![vec![0i32; idx.len()]; rank];
    for (pos, &flat_i) in idx.iter().enumerate() {
        let mut adjusted = flat_i;
        if adjusted < 0 {
            adjusted += total as i128;
        }
        let mut rem = adjusted.clamp(0, total.saturating_sub(1) as i128) as usize;
        for axis in (0..rank).rev() {
            let d = shape[axis];
            cols[axis][pos] = (rem % d) as i32;
            rem /= d;
        }
    }
    cols.into_iter()
        .map(|c| {
            let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
                out_shape.clone(),
                crate::_src::ndarray_host::NdArrayStorage::I32(c),
            )
            .map_err(|e| shape_error(e.to_string()))?;
            Ok(std::sync::Arc::new(arr) as CoreIrValue)
        })
        .collect()
}

/// `jnp.meshgrid`: return coordinate matrices from 1-D coordinate vectors (`indexing`: "xy" or "ij").
pub fn meshgrid(xi: &[CoreIrValue], indexing: &str) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if !matches!(indexing, "xy" | "ij") {
        return Err(shape_error("Valid values for indexing are 'xy' and 'ij'."));
    }
    if xi.is_empty() {
        return Ok(Vec::new());
    }
    for a in xi {
        if host_shape(a)?.len() > 1 {
            return Err(shape_error(
                "meshgrid inputs must be 0-D or 1-D arrays",
            ));
        }
    }
    let mut inputs = xi.to_vec();
    let mut lengths: Vec<usize> = inputs
        .iter()
        .map(|a| Ok(host_shape(a)?.iter().product()))
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    if indexing == "xy" && inputs.len() >= 2 {
        inputs.swap(0, 1);
        lengths.swap(0, 1);
    }
    let ndim = inputs.len();
    let mut outputs = Vec::with_capacity(ndim);
    for (i, inp) in inputs.iter().enumerate() {
        let mut shape = vec![1usize; ndim];
        shape[i] = lengths[i];
        let s_i: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
        let reshaped = reshape(inp, &s_i)?;
        outputs.push(broadcast_to(&reshaped, &lengths)?);
    }
    if indexing == "xy" && outputs.len() >= 2 {
        outputs.swap(0, 1);
    }
    Ok(outputs)
}

