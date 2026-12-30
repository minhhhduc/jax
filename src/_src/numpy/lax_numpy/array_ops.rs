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
    use crate::_src::lax::lax;
    let dt = value_dtype(x)?;
    let shape = host_shape(x)?;
    let bitcast_to = |target: DType| -> Result<CoreIrValue, CoreIrError> {
        apply(
            lax::bitcast_convert_type_p(),
            std::slice::from_ref(x),
            lax::host_params(vec![("new_dtype", std::sync::Arc::new(target) as CoreIrValue)]),
        )
    };
    let zero_of = |z_dt: DType| -> Result<CoreIrValue, CoreIrError> {
        let z = array_creation::zeros(&[], z_dt)?;
        if shape.is_empty() {
            Ok(z)
        } else {
            lax::broadcast_in_dim(&z, &shape, &[])
        }
    };
    match dt {
        DType::Float32 => lax::lt(&bitcast_to(DType::Int32)?, &zero_of(DType::Int32)?),
        DType::Float64 => lax::lt(&bitcast_to(DType::Int64)?, &zero_of(DType::Int64)?),
        DType::Float16 | DType::Bfloat16 => {
            lax::lt(&bitcast_to(DType::Int16)?, &zero_of(DType::Int16)?)
        }
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => lax::lt(x, &zero_of(dt)?),
        _ => array_creation::full(&shape, crate::_src::ndarray_host::NdArrayScalar::Bool(false)),
    }
}

/// `jnp.sinc`: normalized sinc function `sin(pi * x) / (pi * x)` with `sinc(0) = 1`
/// (upstream `jax/_src/numpy/ufuncs.py:4045-4223`: exact additive range reduction + Taylor series).
pub fn sinc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax::{self, RoundingMethod};
    let shape = host_shape(x)?;
    let orig_dt = value_dtype(x)?;
    let stop_grad = |v: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
        apply(
            crate::_src::ad_util::stop_gradient_prim(),
            std::slice::from_ref(v),
            JaxprParams::default(),
        )
    };
    if matches!(orig_dt, DType::Complex64 | DType::Complex128) {
        let real_dt = if orig_dt == DType::Complex128 {
            DType::Float64
        } else {
            DType::Float32
        };
        let real_c = |v: f64| -> Result<CoreIrValue, CoreIrError> {
            let s = if real_dt == DType::Float64 {
                array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F64(v))?
            } else {
                array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(v as f32))?
            };
            if shape.is_empty() {
                Ok(s)
            } else {
                lax::broadcast_in_dim(&s, &shape, &[])
            }
        };
        let cplx_c = |v: f64| -> Result<CoreIrValue, CoreIrError> {
            lax::complex(&real_c(v)?, &real_c(0.0)?)
        };
        let re = lax::real(x)?;
        let im = lax::imag(x)?;
        let eq_inf = lax::bitwise_and(
            &lax::eq(&lax::abs(&re)?, &real_c(f64::INFINITY)?)?,
            &lax::is_finite(&im)?,
        )?;
        let pi_x = lax::mul(&cplx_c(std::f64::consts::PI)?, x)?;
        let safe_pi_x = where_(&eq_inf, &cplx_c(1.0)?, &pi_x)?;
        let abs_u = lax::abs(&safe_pi_x)?;
        let use_series = lax::lt(&abs_u, &real_c(1.0)?)?;
        let u_series = where_(&use_series, &safe_pi_x, &cplx_c(0.0)?)?;
        let u_direct = where_(&use_series, &cplx_c(1.0)?, &safe_pi_x)?;
        let eps = if orig_dt == DType::Complex128 {
            f64::EPSILON
        } else {
            f64::from(f32::EPSILON)
        };
        let mut coeffs = Vec::new();
        let mut fact = 1.0_f64;
        for k in 0..100 {
            if k > 0 {
                fact *= ((2 * k) * (2 * k + 1)) as f64;
            }
            let mag = 1.0 / fact;
            coeffs.push(if k % 2 == 0 { mag } else { -mag });
            if mag <= eps {
                break;
            }
        }
        let u_sq = lax::mul(&u_series, &u_series)?;
        let mut series = cplx_c(*coeffs.last().unwrap())?;
        for &c in coeffs[..coeffs.len() - 1].iter().rev() {
            series = lax::add(&lax::mul(&series, &u_sq)?, &cplx_c(c)?)?;
        }
        let direct = lax::div(&lax::sin(&u_direct)?, &u_direct)?;
        let result = where_(&use_series, &series, &direct)?;
        return where_(&eq_inf, &cplx_c(0.0)?, &result);
    }

    let (promoted_dt, work_dt) = match orig_dt {
        DType::Float64 => (DType::Float64, DType::Float64),
        DType::Float32 => (DType::Float32, DType::Float32),
        DType::Float16 | DType::Bfloat16 => (orig_dt, DType::Float32),
        _ => (DType::Float32, DType::Float32),
    };
    let xf = if orig_dt == work_dt {
        std::sync::Arc::clone(x)
    } else {
        astype(x, work_dt)?
    };
    let f_b = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = if work_dt == DType::Float64 {
            array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F64(v))?
        } else {
            array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(v as f32))?
        };
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let zero = f_b(0.0)?;
    let one = f_b(1.0)?;
    let half = f_b(0.5)?;
    let two = f_b(2.0)?;
    let inf = f_b(f64::INFINITY)?;
    let n = stop_grad(&lax::round_with_method(&xf, RoundingMethod::ToNearestEven)?)?;
    let is_inf = lax::eq(&lax::abs(&xf)?, &inf)?;
    let r = where_(&is_inf, &zero, &lax::sub(&xf, &n)?)?;
    let t = lax::mul(&r, &r)?;
    // Taylor coefficients c_k = (-1)^k * pi^(2k) / (2k+1)! for k = 1..=K (K=11 f64, K=6 f32).
    let degree = if work_dt == DType::Float64 { 11 } else { 6 };
    let mut coeffs = Vec::with_capacity(degree);
    let mut fact = 1.0_f64;
    let pi2 = std::f64::consts::PI * std::f64::consts::PI;
    let mut pi_pow = 1.0_f64;
    for k in 1..=degree {
        fact *= ((2 * k) * (2 * k + 1)) as f64;
        pi_pow *= pi2;
        let sign = if k % 2 == 1 { -1.0 } else { 1.0 };
        coeffs.push(sign * pi_pow / fact);
    }
    let mut q = f_b(*coeffs.last().unwrap())?;
    for &c in coeffs[..coeffs.len() - 1].iter().rev() {
        q = lax::add(&lax::mul(&q, &t)?, &f_b(c)?)?;
    }
    let tq = lax::mul(&t, &q)?;
    let sinc_sin = lax::add(&one, &tq)?;
    let num = lax::add(&r, &lax::mul(&r, &tq)?)?;
    let half_n_rounded = lax::round_with_method(&lax::mul(&half, &n)?, RoundingMethod::ToNearestEven)?;
    let is_odd = lax::ne(&lax::mul(&two, &half_n_rounded)?, &n)?;
    let eq_n_zero = lax::eq(&n, &zero)?;
    let denom = where_(&is_odd, &lax::neg(&xf)?, &where_(&eq_n_zero, &one, &xf)?)?;
    let signed_scaled = lax::div(&num, &denom)?;
    let signed_scaled = where_(
        &lax::eq(&r, &zero)?,
        &lax::sub(&signed_scaled, &stop_grad(&signed_scaled)?)?,
        &signed_scaled,
    )?;
    let result = where_(&eq_n_zero, &sinc_sin, &signed_scaled)?;
    if promoted_dt != work_dt {
        astype(&result, promoted_dt)
    } else {
        Ok(result)
    }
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

/// `jnp.digitize`: return the indices of the bins to which each value in `x` belongs
/// (upstream `jax/_src/numpy/lax_numpy.py:9585-9602`).
pub fn digitize(
    x: &CoreIrValue,
    bins: &CoreIrValue,
    right: bool,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let b_shape = host_shape(bins)?;
    if b_shape.len() != 1 {
        return Err(shape_error("bins must be a 1-dimensional array"));
    }
    let x_shape = host_shape(x)?;
    let n_bins = b_shape[0];
    if n_bins == 0 {
        return array_creation::zeros(&x_shape, DType::Int32);
    }
    let side = if !right { "right" } else { "left" };
    let inc = crate::_src::numpy::sorting::searchsorted(bins, x, side, None)?;
    if n_bins == 1 {
        return Ok(inc);
    }
    let bins_rev = indexing::flip(bins, Some(&[0]))?;
    let dec_ss = crate::_src::numpy::sorting::searchsorted(&bins_rev, x, side, None)?;
    let n_s = lax::convert_element_type(
        &array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::I64(n_bins as i64))?,
        DType::Int32,
    )?;
    let n_b = if x_shape.is_empty() {
        n_s
    } else {
        lax::broadcast_in_dim(&n_s, &x_shape, &[])?
    };
    let dec = lax::sub(&n_b, &dec_ss)?;
    let b0 = reshape(&lax::slice(bins, &[0], &[1], None)?, &[])?;
    let blast = reshape(&lax::slice(bins, &[n_bins - 1], &[n_bins], None)?, &[])?;
    let is_inc = lax::ge(&blast, &b0)?;
    let is_inc_b = if x_shape.is_empty() {
        is_inc
    } else {
        lax::broadcast_in_dim(&is_inc, &x_shape, &[])?
    };
    where_(&is_inc_b, &inc, &dec)
}

pub(super) fn is_complex_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Complex32 | DType::Bcomplex32 | DType::Complex64 | DType::Complex128
    )
}

pub(super) fn promote_result_dtype(dts: &[DType]) -> Result<DType, CoreIrError> {
    let cfg = crate::_src::abstract_arrays::dtype_config();
    let inputs: Vec<crate::_src::dtypes::DTypeInput> = dts
        .iter()
        .map(|&dt| {
            crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(dt))
        })
        .collect();
    let (dt, _) = crate::_src::dtypes::lattice_builtin_result_type(&cfg, &inputs).map_err(|e| {
        CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, e.to_string()))
    })?;
    Ok(dt)
}

pub(super) fn promote_inexact_dtype(fun_name: &str, dts: &[DType]) -> Result<DType, CoreIrError> {
    super::super::util::check_no_float0s(fun_name, dts)?;
    Ok(crate::_src::dtypes::to_inexact_dtype(promote_result_dtype(dts)?))
}

pub(super) fn promote_with_weak_float(fun_name: &str, dts: &[DType]) -> Result<DType, CoreIrError> {
    super::super::util::check_no_float0s(fun_name, dts)?;
    let cfg = crate::_src::abstract_arrays::dtype_config();
    let mut inputs: Vec<crate::_src::dtypes::DTypeInput> = dts
        .iter()
        .map(|&dt| {
            crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(dt))
        })
        .collect();
    inputs.push(crate::_src::dtypes::DTypeInput::Weak(
        crate::_src::dtypes::WeakScalar::Float,
    ));
    let (dt, _) = crate::_src::dtypes::lattice_builtin_result_type(&cfg, &inputs).map_err(|e| {
        CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, e.to_string()))
    })?;
    Ok(dt)
}

pub(super) fn promote_inexact_with_weak_float(
    fun_name: &str,
    dts: &[DType],
) -> Result<DType, CoreIrError> {
    Ok(crate::_src::dtypes::to_inexact_dtype(
        promote_with_weak_float(fun_name, dts)?,
    ))
}

pub(super) fn promote_numeric_dtype(fun_name: &str, dts: &[DType]) -> Result<DType, CoreIrError> {
    super::super::util::check_no_float0s(fun_name, dts)?;
    Ok(crate::_src::dtypes::to_numeric_dtype(promote_result_dtype(dts)?))
}

pub(super) fn cast_if_needed(x: &CoreIrValue, target: DType) -> Result<CoreIrValue, CoreIrError> {
    if value_dtype(x)? == target {
        Ok(std::sync::Arc::clone(x))
    } else {
        astype(x, target)
    }
}

pub(super) fn scalar_const(dtype: DType, value: f64) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::NdArrayStorage;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        let real_dt = if dtype == DType::Complex128 {
            DType::Float64
        } else {
            DType::Float32
        };
        return crate::_src::lax::lax::complex(
            &scalar_const(real_dt, value)?,
            &scalar_const(real_dt, 0.0)?,
        );
    }
    let storage = match dtype {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        DType::Float32 => NdArrayStorage::F32(vec![value as f32]),
        DType::Int64 => NdArrayStorage::I64(vec![value as i64]),
        DType::Int32 => NdArrayStorage::I32(vec![value as i32]),
        DType::Int16 => NdArrayStorage::I16(vec![value as i16]),
        DType::Int8 => NdArrayStorage::I8(vec![value as i8]),
        DType::Uint64 => NdArrayStorage::U64(vec![if value >= 0.0 {
            value as u64
        } else {
            (value as i128).rem_euclid(1i128 << 64) as u64
        }]),
        DType::Uint32 => NdArrayStorage::U32(vec![(value as i128).rem_euclid(1i128 << 32) as u32]),
        DType::Uint16 => NdArrayStorage::U16(vec![(value as i128).rem_euclid(1i128 << 16) as u16]),
        DType::Uint8 => NdArrayStorage::U8(vec![(value as i128).rem_euclid(1i128 << 8) as u8]),
        DType::Bool => NdArrayStorage::Bool(vec![value != 0.0]),
        other => {
            let f32_s = std::sync::Arc::new(
                NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![value as f32]))
                    .map_err(|e| shape_error(e.to_string()))?,
            ) as CoreIrValue;
            return astype(&f32_s, other);
        }
    };
    let arr = NdArrayValue::from_storage(vec![], storage).map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

pub(super) fn scalar_const_bcast(
    dtype: DType,
    shape: &[usize],
    value: f64,
) -> Result<CoreIrValue, CoreIrError> {
    let s = scalar_const(dtype, value)?;
    if shape.is_empty() {
        Ok(s)
    } else {
        crate::_src::lax::lax::broadcast_in_dim(&s, shape, &[])
    }
}

pub(super) fn scalar_uint_bcast(
    dtype: DType,
    shape: &[usize],
    value: u64,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::NdArrayStorage;
    let storage = match dtype {
        DType::Uint64 => NdArrayStorage::U64(vec![value]),
        DType::Uint32 => NdArrayStorage::U32(vec![value as u32]),
        DType::Uint16 => NdArrayStorage::U16(vec![value as u16]),
        DType::Uint8 => NdArrayStorage::U8(vec![value as u8]),
        other => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("expected unsigned integer dtype, got {other}"),
            )));
        }
    };
    let s = std::sync::Arc::new(
        NdArrayValue::from_storage(vec![], storage).map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    if shape.is_empty() {
        Ok(s)
    } else {
        crate::_src::lax::lax::broadcast_in_dim(&s, shape, &[])
    }
}

pub(super) fn zeros_for_dtype(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    scalar_const_bcast(dtype, shape, 0.0)
}

/// `jnp.interp`: one-dimensional linear interpolation
/// (upstream `jax/_src/numpy/lax_numpy.py:2640-2745`).
pub fn interp(
    x: &CoreIrValue,
    xp: &CoreIrValue,
    fp: &CoreIrValue,
    left: Option<f64>,
    right: Option<f64>,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let xp_shape = host_shape(xp)?;
    let fp_shape = host_shape(fp)?;
    if xp_shape.len() != 1 || fp_shape.len() != 1 || xp_shape[0] != fp_shape[0] {
        return Err(shape_error(
            "xp and fp must be one-dimensional arrays of equal size",
        ));
    }
    let x_dt = promote_inexact_dtype("interp", &[value_dtype(x)?, value_dtype(xp)?])?;
    let fp_dt = promote_inexact_dtype("interp", &[value_dtype(fp)?])?;
    if is_complex_dtype(x_dt) {
        return Err(shape_error("jnp.interp: complex x values not supported."));
    }
    if is_complex_dtype(fp_dt) {
        let x_arr = cast_if_needed(x, x_dt)?;
        let xp_arr = cast_if_needed(xp, x_dt)?;
        let fp_arr = cast_if_needed(fp, fp_dt)?;
        let f_re = interp(&x_arr, &xp_arr, &lax::real(&fp_arr)?, left, right)?;
        let f_im = interp(
            &x_arr,
            &xp_arr,
            &lax::imag(&fp_arr)?,
            left.map(|_| 0.0),
            right.map(|_| 0.0),
        )?;
        let real_dt = value_dtype(&f_im)?;
        let x_shape = host_shape(&x_arr)?;
        let zero_im = scalar_const_bcast(real_dt, &x_shape, 0.0)?;
        let is_nan = lax::ne(&x_arr, &x_arr)?;
        return lax::complex(&f_re, &where_(&is_nan, &zero_im, &f_im)?);
    }
    let n_pts = xp_shape[0];
    if n_pts == 0 {
        return Err(shape_error(
            "xp and fp must be non-empty and have the same length",
        ));
    }
    let out_dt = promote_result_dtype(&[x_dt, fp_dt])?;
    let x_shape = host_shape(x)?;
    let n_x: usize = x_shape.iter().product();
    if n_x == 0 {
        return zeros_for_dtype(&x_shape, out_dt);
    }
    let x_flat = cast_if_needed(&ravel(x)?, x_dt)?;
    let xp_f = cast_if_needed(xp, x_dt)?;
    let fp_f = cast_if_needed(fp, fp_dt)?;
    let xp_first = lax::broadcast_in_dim(
        &reshape(&lax::slice(&xp_f, &[0], &[1], None)?, &[])?,
        &[n_x],
        &[],
    )?;
    let xp_last = lax::broadcast_in_dim(
        &reshape(&lax::slice(&xp_f, &[n_pts - 1], &[n_pts], None)?, &[])?,
        &[n_x],
        &[],
    )?;
    let fp_first = cast_if_needed(
        &lax::broadcast_in_dim(
            &reshape(&lax::slice(&fp_f, &[0], &[1], None)?, &[])?,
            &[n_x],
            &[],
        )?,
        out_dt,
    )?;
    let fp_last = cast_if_needed(
        &lax::broadcast_in_dim(
            &reshape(&lax::slice(&fp_f, &[n_pts - 1], &[n_pts], None)?, &[])?,
            &[n_x],
            &[],
        )?,
        out_dt,
    )?;
    let lval = match left {
        Some(v) => scalar_const_bcast(out_dt, &[n_x], v)?,
        None => std::sync::Arc::clone(&fp_first),
    };
    let rval = match right {
        Some(v) => scalar_const_bcast(out_dt, &[n_x], v)?,
        None => std::sync::Arc::clone(&fp_last),
    };
    let x_is_nan = lax::ne(&x_flat, &x_flat)?;
    let nan_out = scalar_const_bcast(out_dt, &[n_x], f64::NAN)?;
    let body = if n_pts == 1 {
        where_(&x_is_nan, &nan_out, &fp_first)?
    } else {
        let i32_n = |v: i32| -> Result<CoreIrValue, CoreIrError> {
            scalar_const_bcast(DType::Int32, &[n_x], f64::from(v))
        };
        let pos_raw = crate::_src::numpy::sorting::searchsorted(&xp_f, &x_flat, "right", None)?;
        let pos1 = lax::clamp(&i32_n(1)?, &pos_raw, &i32_n((n_pts - 1) as i32)?)?;
        let pos0 = lax::sub(&pos1, &i32_n(1)?)?;
        let dnums = lax::GatherDimensionNumbers {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
        };
        let gather1d = |arr: &CoreIrValue, idx: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
            let col = reshape(idx, &[n_x as isize, 1])?;
            lax::gather(arr, &col, dnums.clone(), &[1], lax::GatherScatterMode::Clip)
        };
        let x0 = gather1d(&xp_f, &pos0)?;
        let x1 = gather1d(&xp_f, &pos1)?;
        let f0 = gather1d(&fp_f, &pos0)?;
        let f1 = gather1d(&fp_f, &pos1)?;
        let dx = lax::sub(&x1, &x0)?;
        let df = lax::sub(&f1, &f0)?;
        let x_clamped = where_(
            &lax::lt(&x_flat, &xp_first)?,
            &xp_first,
            &where_(&lax::gt(&x_flat, &xp_last)?, &xp_last, &x_flat)?,
        )?;
        let x_zero = scalar_const_bcast(x_dt, &[n_x], 0.0)?;
        let x_one = scalar_const_bcast(x_dt, &[n_x], 1.0)?;
        let fp_zero = scalar_const_bcast(fp_dt, &[n_x], 0.0)?;
        let dx0 = lax::eq(&dx, &x_zero)?;
        let dx_safe = where_(&dx0, &x_one, &dx)?;
        let df_safe = where_(&dx0, &fp_zero, &df)?;
        let tiny = match x_dt {
            DType::Float64 => f64::MIN_POSITIVE,
            DType::Float16 => 2.0_f64.powi(-14),
            DType::Bfloat16 => 2.0_f64.powi(-126),
            _ => f64::from(f32::MIN_POSITIVE),
        };
        let subnormal_dx = lax::lt(&lax::abs(&dx_safe)?, &scalar_const_bcast(x_dt, &[n_x], tiny)?)?;
        let stop_grad = |v: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
            apply(
                crate::_src::ad_util::stop_gradient_prim(),
                std::slice::from_ref(v),
                JaxprParams::default(),
            )
        };
        let interp_from = |x_ref: &CoreIrValue, fp_ref: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
            let delta_ref = lax::sub(&x_clamped, x_ref)?;
            let dx_denom = where_(
                &lax::bitwise_and(&subnormal_dx, &lax::eq(&delta_ref, &x_zero)?)?,
                &stop_grad(&dx_safe)?,
                &dx_safe,
            )?;
            let t_raw = lax::div(&delta_ref, &dx_denom)?;
            let t = where_(
                &lax::bitwise_and(&subnormal_dx, &lax::eq(&df_safe, &fp_zero)?)?,
                &stop_grad(&t_raw)?,
                &t_raw,
            )?;
            let t_out = cast_if_needed(&t, out_dt)?;
            let fp_ref_out = cast_if_needed(fp_ref, out_dt)?;
            let df_out = cast_if_needed(&df_safe, out_dt)?;
            lax::add(&fp_ref_out, &lax::mul(&t_out, &df_out)?)
        };
        let f0_out = cast_if_needed(&f0, out_dt)?;
        let f1_out = cast_if_needed(&f1, out_dt)?;
        let f = where_(
            &dx0,
            &where_(
                &x_is_nan,
                &nan_out,
                &where_(&lax::ge(&x_flat, &x1)?, &f1_out, &f0_out)?,
            )?,
            &interp_from(&x0, &f0)?,
        )?;
        let other = interp_from(&x1, &f1)?;
        let other = where_(
            &lax::bitwise_and(&lax::ne(&other, &other)?, &lax::eq(&f0_out, &f1_out)?)?,
            &f0_out,
            &other,
        )?;
        let f_alt = where_(
            &lax::eq(&x_flat, &x1)?,
            &f1_out,
            &where_(&lax::eq(&x_flat, &x0)?, &f0_out, &other)?,
        )?;
        let replace_nan = lax::bitwise_and(
            &lax::bitwise_and(&lax::ne(&f, &f)?, &lax::not(&x_is_nan)?)?,
            &lax::not(&dx0)?,
        )?;
        where_(&replace_nan, &f_alt, &f)?
    };
    let res = where_(
        &lax::lt(&x_flat, &xp_first)?,
        &lval,
        &where_(&lax::gt(&x_flat, &xp_last)?, &rval, &body)?,
    )?;
    let out_dims: Vec<isize> = x_shape.iter().map(|&d| d as isize).collect();
    reshape(&res, &out_dims)
}

/// `jnp.unwrap`: unwrap a phase array by changing deltas between values to their `period` complement
/// (upstream `jax/_src/numpy/lax_numpy.py:3860-3945`).
pub fn unwrap(p: &CoreIrValue, discont: Option<f64>, period: f64) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let dt = promote_with_weak_float("unwrap", &[value_dtype(p)?])?;
    if is_complex_dtype(dt) {
        return Err(shape_error("jnp.unwrap does not support complex inputs."));
    }
    let shape = host_shape(p)?;
    let n: usize = shape.iter().product();
    if n == 0 {
        return cast_if_needed(p, dt);
    }
    let flat = cast_if_needed(&ravel(p)?, dt)?;
    if n == 1 {
        let out_dims: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
        return reshape(&flat, &out_dims);
    }
    let d = discont.unwrap_or(period * 0.5);
    let half = period * 0.5;
    let m = n - 1;
    let val_m = |v: f64| -> Result<CoreIrValue, CoreIrError> { scalar_const_bcast(dt, &[m], v) };
    let head = lax::slice(&flat, &[0], &[1], None)?;
    let tail = lax::slice(&flat, &[1], &[n], None)?;
    let prev = lax::slice(&flat, &[0], &[m], None)?;
    let dd = lax::sub(&tail, &prev)?;
    let half_v = val_m(half)?;
    let neg_half_v = val_m(-half)?;
    let period_v = val_m(period)?;
    let zero_v = val_m(0.0)?;
    // `ufuncs.mod(dd + interval, period) - interval` directly in `dt` to avoid Float32 truncation.
    let trunc_mod = lax::rem(&lax::add(&dd, &half_v)?, &period_v)?;
    let do_plus = lax::bitwise_and(
        &lax::ne(&lax::lt(&trunc_mod, &zero_v)?, &lax::lt(&period_v, &zero_v)?)?,
        &lax::ne(&trunc_mod, &zero_v)?,
    )?;
    let modded = lax::select(&do_plus, &lax::add(&trunc_mod, &period_v)?, &trunc_mod)?;
    let wrapped = lax::sub(&modded, &half_v)?;
    let is_neg_half_pos =
        lax::bitwise_and(&lax::eq(&wrapped, &neg_half_v)?, &lax::gt(&dd, &zero_v)?)?;
    let adj = where_(&is_neg_half_pos, &half_v, &wrapped)?;
    let correction = where_(
        &lax::lt(&lax::abs(&dd)?, &val_m(d)?)?,
        &zero_v,
        &lax::sub(&adj, &dd)?,
    )?;
    let cum_corr = reductions::cumsum(&correction, Some(0), None)?;
    let unwrapped_tail = lax::add(&tail, &cum_corr)?;
    let out = lax::concatenate(&[head, unwrapped_tail], 0)?;
    let out_dims: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
    reshape(&out, &out_dims)
}

fn conv_1d(
    a: &CoreIrValue,
    v: &CoreIrValue,
    mode: &str,
    op: &str,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::convolution;
    let a_shape = host_shape(a)?;
    let v_shape = host_shape(v)?;
    if a_shape.len() != 1 || v_shape.len() != 1 {
        return Err(shape_error(format!("{op}() only support 1-dimensional inputs.")));
    }
    let dt = promote_inexact_dtype(op, &[value_dtype(a)?, value_dtype(v)?])?;
    let n = a_shape[0];
    let m = v_shape[0];
    if n == 0 || m == 0 {
        return Err(shape_error(format!(
            "{op}: inputs cannot be empty, got shapes ({n},) and ({m},)."
        )));
    }
    let mut x = cast_if_needed(a, dt)?;
    let mut y = cast_if_needed(v, dt)?;
    let mut reverse_out = false;
    if op == "correlate" {
        y = ufuncs::conj(&y)?;
        if n < m {
            std::mem::swap(&mut x, &mut y);
            reverse_out = true;
        }
    } else {
        if n < m {
            std::mem::swap(&mut x, &mut y);
        }
        y = indexing::flip(&y, None)?;
    }
    let x_len = host_shape(&x)?[0];
    let y_len = host_shape(&y)?[0];
    let pad = match mode {
        "valid" => (0isize, 0isize),
        "same" => {
            let half = y_len / 2;
            (half as isize, (y_len - half - 1) as isize)
        }
        "full" => ((y_len - 1) as isize, (y_len - 1) as isize),
        _ => return Err(shape_error("mode must be one of ['full', 'same', 'valid']")),
    };
    let lhs = reshape(&x, &[1, 1, x_len as isize])?;
    let rhs = reshape(&y, &[1, 1, y_len as isize])?;
    let conv = convolution::conv_general_dilated(
        &lhs,
        &rhs,
        &[1],
        &convolution::PaddingSpec::Explicit(&[pad]),
        None,
        None,
        None,
        1,
        1,
        None,
    )?;
    let out_len = host_shape(&conv)?[2];
    let out = reshape(&conv, &[out_len as isize])?;
    if reverse_out {
        indexing::flip(&out, None)
    } else {
        Ok(out)
    }
}

/// `jnp.convolve`: discrete, linear convolution of two 1-D sequences (`mode`: "full", "same", "valid")
/// (upstream `jax/_src/numpy/lax_numpy.py:553-670`).
pub fn convolve(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    conv_1d(a, v, mode, "convolve")
}

/// `jnp.correlate`: cross-correlation of two 1-D sequences (`mode`: "full", "same", "valid")
/// (upstream `jax/_src/numpy/lax_numpy.py:553-746`).
pub fn correlate(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    conv_1d(a, v, mode, "correlate")
}

/// `jnp.cross`: cross product of two 3-D vectors (broadcast across leading batch dimensions).
pub fn cross(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
    if a_shape.last() != Some(&3) || b_shape.last() != Some(&3) {
        return Err(shape_error("Dimension must be 3 for cross product"));
    }
    let batch = broadcast_shapes(&[&a_shape[..a_shape.len() - 1], &b_shape[..b_shape.len() - 1]])?;
    let mut target = batch;
    target.push(3);
    let dtype = crate::_src::ndarray_host::numpy_promote(value_dtype(a)?, value_dtype(b)?)
        .map_err(|e| shape_error(e.to_string()))?;
    let a_b = broadcast_to(&astype(a, dtype)?, &target)?;
    let b_b = broadcast_to(&astype(b, dtype)?, &target)?;
    let last_ax = target.len() - 1;
    let comp = |arr: &CoreIrValue, i: usize| -> Result<CoreIrValue, CoreIrError> {
        let mut starts = vec![0usize; target.len()];
        let mut limits = target.clone();
        starts[last_ax] = i;
        limits[last_ax] = i + 1;
        lax::slice(arr, &starts, &limits, None)
    };
    let (a0, a1, a2) = (comp(&a_b, 0)?, comp(&a_b, 1)?, comp(&a_b, 2)?);
    let (b0, b1, b2) = (comp(&b_b, 0)?, comp(&b_b, 1)?, comp(&b_b, 2)?);
    let c0 = lax::sub(&lax::mul(&a1, &b2)?, &lax::mul(&a2, &b1)?)?;
    let c1 = lax::sub(&lax::mul(&a2, &b0)?, &lax::mul(&a0, &b2)?)?;
    let c2 = lax::sub(&lax::mul(&a0, &b1)?, &lax::mul(&a1, &b0)?)?;
    lax::concatenate(&[c0, c1, c2], last_ax)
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

/// `jnp.histogram`: compute the histogram of a dataset
/// (upstream `jax/_src/numpy/lax_numpy.py:813-922`).
pub fn histogram(
    a: &CoreIrValue,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::lax::lax;
    if bins == 0 {
        return Err(shape_error("bins must be positive"));
    }
    let dt = promote_inexact_dtype("histogram", &[value_dtype(a)?])?;
    if is_complex_dtype(dt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "histogram does not support complex inputs",
        )));
    }
    let flat = cast_if_needed(&ravel(a)?, dt)?;
    let n = host_shape(&flat)?[0];
    let s_dt = |v: f64| -> Result<CoreIrValue, CoreIrError> { scalar_const(dt, v) };
    let (lo, hi) = match range {
        Some((lo_v, hi_v)) => {
            let lo_s = s_dt(lo_v)?;
            let hi_s = s_dt(hi_v)?;
            let same = lax::eq(&lo_s, &hi_s)?;
            let half = s_dt(0.5)?;
            (
                where_(&same, &lax::sub(&lo_s, &half)?, &lo_s)?,
                where_(&same, &lax::add(&hi_s, &half)?, &hi_s)?,
            )
        }
        None if n == 0 => (s_dt(0.0)?, s_dt(1.0)?),
        None => {
            let min_v = reductions::nanmin(&flat, None, false)?;
            let max_v = reductions::nanmax(&flat, None, false)?;
            let both_fin = lax::bitwise_and(&lax::is_finite(&min_v)?, &lax::is_finite(&max_v)?)?;
            let same = lax::eq(&min_v, &max_v)?;
            let half = s_dt(0.5)?;
            let lo_s = where_(
                &both_fin,
                &where_(&same, &lax::sub(&min_v, &half)?, &min_v)?,
                &s_dt(0.0)?,
            )?;
            let hi_s = where_(
                &both_fin,
                &where_(&same, &lax::add(&max_v, &half)?, &max_v)?,
                &s_dt(1.0)?,
            )?;
            (lo_s, hi_s)
        }
    };
    let width = lax::div(&lax::sub(&hi, &lo)?, &s_dt(bins as f64)?)?;
    let lo_e = lax::broadcast_in_dim(&lo, &[bins + 1], &[])?;
    let hi_e = lax::broadcast_in_dim(&hi, &[bins + 1], &[])?;
    let width_e = lax::broadcast_in_dim(&width, &[bins + 1], &[])?;
    let raw_edges = lax::add(&lo_e, &lax::mul(&lax::iota(dt, &[bins + 1], 0)?, &width_e)?)?;
    let is_last = lax::eq(
        &lax::iota(DType::Int32, &[bins + 1], 0)?,
        &scalar_const_bcast(DType::Int32, &[bins + 1], bins as f64)?,
    )?;
    let edges = where_(&is_last, &hi_e, &raw_edges)?;
    if n == 0 {
        return Ok((zeros_for_dtype(&[bins], dt)?, edges));
    }
    let bin_idx_raw = crate::_src::numpy::sorting::searchsorted(&edges, &flat, "right", None)?;
    let last_edge = lax::broadcast_in_dim(
        &reshape(&lax::slice(&edges, &[bins], &[bins + 1], None)?, &[])?,
        &[n],
        &[],
    )?;
    let bin_idx = where_(
        &lax::eq(&flat, &last_edge)?,
        &scalar_const_bcast(DType::Int32, &[n], bins as f64)?,
        &bin_idx_raw,
    )?;
    let ones_n = scalar_const_bcast(dt, &[n], 1.0)?;
    let counts_full = lax::scatter_add(
        &zeros_for_dtype(&[bins + 1], dt)?,
        &reshape(&bin_idx, &[n as isize, 1])?,
        &ones_n,
        &lax::ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            operand_batching_dims: vec![],
            scatter_indices_batching_dims: vec![],
        },
        lax::GatherScatterMode::Drop,
    )?;
    let counts = lax::slice(&counts_full, &[1], &[bins + 1], None)?;
    Ok((counts, edges))
}

/// `jnp.ravel_multi_index`: converts a tuple of coordinate arrays into a flat index array.
pub fn ravel_multi_index(multi_index: &[CoreIrValue], dims: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    if multi_index.len() != dims.len() {
        return Err(shape_error("multi_index length must match dims length"));
    }
    if dims.is_empty() {
        return array_creation::zeros(&[], DType::Int32);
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
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return array_creation::zeros(&out_shape, DType::Int32);
    }
    let i32_out = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = std::sync::Arc::new(
            NdArrayValue::from_storage(
                vec![],
                crate::_src::ndarray_host::NdArrayStorage::I32(vec![v]),
            )
            .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue;
        if out_shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &out_shape, &[])
        }
    };
    if multi_index.iter().any(is_dynamic_tracer) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ConcretizationTypeError,
            "The error occurred because ravel_multi_index was jit-compiled with mode='raise'. Use mode='wrap' or mode='clip' instead.",
        )));
    }
    let zero = i32_out(0)?;
    let mut flat = std::sync::Arc::clone(&zero);
    let mut any_oob = array_creation::full(&out_shape, crate::_src::ndarray_host::NdArrayScalar::Bool(false))?;
    for (coord, &dim) in multi_index.iter().zip(dims.iter()) {
        let c = astype(&broadcast_to(coord, &out_shape)?, DType::Int32)?;
        let d_v = i32_out(dim as i32)?;
        let oob = lax::bitwise_or(&lax::lt(&c, &zero)?, &lax::ge(&c, &d_v)?)?;
        any_oob = lax::bitwise_or(&any_oob, &oob)?;
        flat = lax::add(&lax::mul(&flat, &d_v)?, &c)?;
    }
    let all_axes: Vec<usize> = (0..out_shape.len()).collect();
    let reduced = if all_axes.is_empty() {
        any_oob
    } else {
        lax::reduce_or(&any_oob, &all_axes)?
    };
    if let Ok(arr) = crate::_src::lax::eval::value_as_ndarray_host(&reduced) {
        if matches!(arr.storage(), crate::_src::ndarray_host::NdArrayStorage::Bool(v) if v.first() == Some(&true))
        {
            return Err(shape_error("invalid entry in coordinates array"));
        }
    }
    Ok(flat)
}

/// `jnp.unravel_index`: converts flat indices into coordinate arrays for the given `shape`.
pub fn unravel_index(indices: &CoreIrValue, shape: &[usize]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    use crate::_src::lax::lax;
    let out_shape = host_shape(indices)?;
    let rank = shape.len();
    if rank == 0 {
        return Ok(Vec::new());
    }
    let idx = astype(indices, DType::Int32)?;
    let i32_out = |v: i32| -> Result<CoreIrValue, CoreIrError> {
        let s = std::sync::Arc::new(
            NdArrayValue::from_storage(
                vec![],
                crate::_src::ndarray_host::NdArrayStorage::I32(vec![v]),
            )
            .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue;
        if out_shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &out_shape, &[])
        }
    };
    let total: usize = shape.iter().product();
    let zero = i32_out(0)?;
    let total_v = i32_out(total as i32)?;
    let max_v = i32_out(total.saturating_sub(1) as i32)?;
    let adj = where_(&lax::lt(&idx, &zero)?, &lax::add(&idx, &total_v)?, &idx)?;
    let mut rem = lax::clamp(&zero, &adj, &max_v)?;
    let mut cols: Vec<Option<CoreIrValue>> = vec![None; rank];
    for axis in (0..rank).rev() {
        let d = shape[axis] as i32;
        if d <= 1 {
            cols[axis] = Some(std::sync::Arc::clone(&zero));
        } else {
            let dv = i32_out(d)?;
            cols[axis] = Some(lax::rem(&rem, &dv)?);
            rem = lax::div(&rem, &dv)?;
        }
    }
    Ok(cols.into_iter().map(Option::unwrap).collect())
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

