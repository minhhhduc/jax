use super::*;

/// `random.gamma`.
pub fn gamma(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    gamma_samples(key, alpha, shape, dtype, false)
}

/// `random.loggamma`.
pub fn loggamma(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    gamma_samples(key, alpha, shape, dtype, true)
}

/// `random.chisquare` (`method="exact"`): `2 * exp(loggamma(df / 2))`.
pub fn chisquare(
    key: &CoreIrValue,
    df: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let two = scalar_of_dtype(2.0, dtype)?;
    let half = lax::div(&scalar_of_dtype(df, dtype)?, &two)?;
    lax::mul(&lax::exp(&loggamma(key, &half, shape, dtype)?)?, &two)
}

/// `random.t`: `normal * sqrt((df / 2) / gamma(df / 2))`.
pub fn t(
    key: &CoreIrValue,
    df: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("t", dtype)?;
    let keys = jnp::unstack(&fry::split(key, &[2])?, 0)?;
    let n = normal(&keys[0], shape, dtype)?;
    let half = lax::div(&scalar_of_dtype(df, dtype)?, &scalar_of_dtype(2.0, dtype)?)?;
    let g = gamma(&keys[1], &half, shape, dtype)?;
    lax::mul(&n, &lax::sqrt(&lax::div(&half, &g)?)?)
}

/// `random.beta`: normalize the exponentiated log-gamma draws.
pub fn beta(
    key: &CoreIrValue,
    a: f64,
    b: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("beta", dtype)?;
    let keys = jnp::unstack(&fry::split(key, &[2])?, 0)?;
    let a = loggamma(&keys[0], &scalar_of_dtype(a, dtype)?, shape, dtype)?;
    let b = loggamma(&keys[1], &scalar_of_dtype(b, dtype)?, shape, dtype)?;
    let max = lax::max(&a, &b)?;
    let a = lax::exp(&lax::sub(&a, &max)?)?;
    let b = lax::exp(&lax::sub(&b, &max)?)?;
    lax::div(&a, &lax::add(&a, &b)?)
}

/// `random.dirichlet`: softmax over the log-gamma draws of the trailing axis.
pub fn dirichlet(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("dirichlet", dtype)?;
    let dims = jnp::shape(alpha)?;
    let Some(&last) = dims.last() else {
        return Err(value_error("dirichlet requires alpha.ndim >= 1, got alpha.ndim == 0"));
    };
    let mut out_shape = shape.to_vec();
    out_shape.push(last);
    let samples = loggamma(key, alpha, &out_shape, dtype)?;
    crate::_src::nn::functions::softmax(&samples).map_err(CoreIrError::Source)
}

/// _gamma_from_keys maps _gamma_one over the flattened parameter array.
/// Each loop freezes accepted lanes while the remaining keys advance.
fn gamma_samples(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
    log_space: bool,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::{array_creation::zeros, reductions::any};
    use lax::{add, div, ge, le, log, mul, select, sub};
    let (width, _, _, _) = check_float("gamma", dtype)?;
    let n = shape.iter().product::<usize>();
    let f = |v| scalar_of_dtype(v, dtype);
    let fill = |v| jnp::broadcast_to(&f(v)?, &[n]);
    let draw = |keys: &CoreIrValue, lo| {
        uniform_from_bits(&fry::bits_each(keys, width)?, &f(lo)?, &f(1.0)?, dtype)
    };
    let retry = |s: &[CoreIrValue]| -> Result<_, CoreIrError> {
        let (x, v, u, d) = (&s[1], &s[2], &s[3], &s[4]);
        let squeeze = sub(&f(1.0)?, &mul(&f(0.0331)?, &mul(x, x)?)?)?;
        let term = add(&sub(&f(1.0)?, v)?, &log(v)?)?;
        let bound = add(&mul(x, &f(0.5)?)?, &mul(d, &term)?)?;
        lax::bitwise_and(&ge(u, &squeeze)?, &ge(&log(u)?, &bound)?)
    };
    jit(|args: &[CoreIrValue]| {
        let a = lax::convert_element_type(&args[1], dtype)?;
        let a = jnp::broadcast_to(&a, shape)?;
        if n == 0 {
            return Ok(vec![a]);
        }
        let a = jnp::reshape(&a, &[n as isize])?;
        let boosted = ge(&a, &f(1.0)?)?;
        let alpha = select(&boosted, &a, &add(&a, &f(1.0)?)?)?;
        let d = sub(&alpha, &f(1.0 / 3.0)?)?;
        let c = div(&f(1.0 / 3.0)?, &lax::sqrt(&d)?)?;
        let keys = fry::split_each(&fry::split(&args[0], &[n])?, 2)?;
        let result = sample_loop(
            &[keys[0].clone(), zeros(&[n], dtype)?, fill(1.0)?, fill(2.0)?, d.clone(), c],
            |s| Ok(vec![any(&retry(s)?, None, false)?]),
            |s| {
                let active = retry(s)?;
                let split = fry::split_each(&s[0], 3)?;
                let probe = sample_loop(
                    &[split[1].clone(), fill(0.0)?, fill(-1.0)?, s[5].clone()],
                    |p| Ok(vec![any(&le(&p[2], &f(0.0)?)?, None, false)?]),
                    |p| {
                        let pending = le(&p[2], &f(0.0)?)?;
                        let next = fry::split_each(&p[0], 2)?;
                        let lo = if width == 32 { (-1.0f32).next_up() as f64 } else { (-1.0f64).next_up() };
                        let u = draw(&next[1], lo)?;
                        let x = mul(&f(std::f64::consts::SQRT_2)?, &crate::scipy::special::erfinv(&u)?)?;
                        let v = add(&f(1.0)?, &mul(&x, &p[3])?)?;
                        Ok(vec![next[0].clone(), select(&pending, &x, &p[1])?,
                            select(&pending, &v, &p[2])?, p[3].clone()])
                    },
                )?;
                let x = mul(&probe[1], &probe[1])?;
                let v = mul(&mul(&probe[2], &probe[2])?, &probe[2])?;
                let u = draw(&split[2], 0.0)?;
                Ok(vec![split[0].clone(), select(&active, &x, &s[1])?,
                    select(&active, &v, &s[2])?, select(&active, &u, &s[3])?,
                    s[4].clone(), s[5].clone()])
            },
        )?;
        let v = &result[2];
        let u = draw(&keys[1], 0.0)?;
        let inv = div(&f(1.0)?, &a)?;
        let samples = if log_space {
            let log_samples = lax::log1p(&lax::neg(&u)?)?;
            let mask = lax::bitwise_or(&boosted, &lax::eq(&log_samples, &f(0.0)?)?)?;
            let boost = select(&mask, &fill(0.0)?, &mul(&log_samples, &inv)?)?;
            add(&add(&log(&d)?, &log(v)?)?, &boost)?
        } else {
            let samples = sub(&f(1.0)?, &u)?;
            let boost = select(&boosted, &fill(1.0)?, &lax::pow(&samples, &inv)?)?;
            mul(&mul(&d, v)?, &boost)?
        };
        let dims = shape.iter().map(|&d| d as isize).collect::<Vec<_>>();
        Ok(vec![jnp::reshape(&samples, &dims)?])
    }).call_values(&[key.clone(), alpha.clone()]).map(|mut out| out.remove(0))
}

/// Trace the carry of a random sampler through the native while primitive.
fn sample_loop(
    init: &[CoreIrValue],
    cond: impl FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
    body: impl FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    use crate::_src::{api::trace_to_jaxpr, core::ShapedArray};
    let avals = init.iter().map(|x| {
        let shape = jnp::shape(x)?.into_iter().map(Into::into).collect();
        Ok(ShapedArray::new(shape, jnp::value_dtype(x)?, false))
    }).collect::<Result<Vec<_>, CoreIrError>>()?;
    let (cond, cc) = trace_to_jaxpr(cond, &avals)?;
    let (body, bc) = trace_to_jaxpr(body, &avals)?;
    let cond = cond.with_consts(cc).map_err(|e| value_error(format!("{e:?}")))?;
    let body = body.with_consts(bc).map_err(|e| value_error(format!("{e:?}")))?;
    lax::while_loop(&cond, &body, 0, 0, init)
}

/// _poisson_one_key with a scalar rate.
pub fn poisson(
    key: &CoreIrValue,
    lam: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::{array_creation::{zeros, full}, reductions::any};
    use lax::{abs, add, bitwise_and as and, bitwise_or as or, div, ge, gt, le, log, lt, mul, not, select, sub};
    let Some((bits, true)) = dtype_bits(dtype) else {
        return Err(type_error(format!("random_poisson requires an integer dtype, got {dtype}")));
    };
    if shape.contains(&0) {
        return zeros(shape, dtype);
    }
    let max_iters = i64::MAX >> (64 - bits);
    let lam = lam as f32;
    let f = |x: f32| jnp::asarray(x);
    let draw = |key: &CoreIrValue| uniform(key, 0.0, 1.0, shape, DType::Float32);
    let pending = |i: &CoreIrValue, mask: &CoreIrValue| -> Result<_, CoreIrError> {
        Ok(vec![and(&any(mask, None, false)?, &lt(i, &jnp::asarray(max_iters)?)?)?])
    };
    let increment = |i: &CoreIrValue| add(i, &jnp::asarray(1_i64)?);
    jit(|args: &[CoreIrValue]| {
        let key = &args[0];
        let zero = zeros(shape, dtype)?;
        let small = lam < 10.0;
        let use_knuth = !lam.is_finite() || small;
        let rate = if small { lam } else { 0.0 };
        let one = || lax::convert_element_type(&jnp::asarray(1_i32)?, dtype);
        let knuth = sample_loop(
            &[jnp::asarray(0_i64)?, zero.clone(), key.clone(), zeros(shape, DType::Float32)?],
            |s| pending(&s[0], &gt(&s[3], &f(-rate)?)?),
            |s| {
                let keys = jnp::unstack(&fry::split(&s[2], &[2])?, 0)?;
                let k = select(&gt(&s[3], &f(-rate)?)?, &add(&s[1], &one()?)?, &s[1])?;
                let prod = add(&s[3], &log(&draw(&keys[1])?)?)?;
                Ok(vec![increment(&s[0])?, k, keys[0].clone(), prod])
            },
        )?;
        let rejection = sample_loop(
            &[jnp::asarray(0_i64)?, full(shape, -1.0_f32)?, zeros(shape, DType::Bool)?, key.clone()],
            |s| pending(&s[0], &not(&s[2])?),
            |s| {
                let lam = f(if use_knuth { 1e5 } else { lam })?;
                let b = add(&f(0.931)?, &mul(&f(2.53)?, &lax::sqrt(&lam)?)?)?;
                let a = add(&f(-0.059)?, &mul(&f(0.02483)?, &b)?)?;
                let inv_alpha = add(&f(1.1239)?, &div(&f(1.1328)?, &sub(&b, &f(3.4)?)?)?)?;
                let vr = sub(&f(0.9277)?, &div(&f(3.6224)?, &sub(&b, &f(2.0)?)?)?)?;
                let keys = jnp::unstack(&fry::split(&s[3], &[3])?, 0)?;
                let u = sub(&draw(&keys[1])?, &f(0.5)?)?;
                let v = draw(&keys[2])?;
                let us = sub(&f(0.5)?, &abs(&u)?)?;
                let scale = add(&div(&mul(&f(2.0)?, &a)?, &us)?, &b)?;
                let k = lax::floor(&add(&add(&mul(&scale, &u)?, &lam)?, &f(0.43)?)?)?;
                let den = add(&div(&a, &mul(&us, &us)?)?, &b)?;
                let lhs = log(&div(&mul(&v, &inv_alpha)?, &den)?)?;
                let gamma = crate::scipy::special::gammaln(&add(&k, &f(1.0)?)?)?;
                let rhs = sub(&add(&lax::neg(&lam)?, &mul(&k, &log(&lam)?)?)?, &gamma)?;
                let quick = and(&ge(&us, &f(0.07)?)?, &le(&v, &vr)?)?;
                let reject = or(&lt(&k, &f(0.0)?)?, &and(&lt(&us, &f(0.013)?)?, &gt(&v, &us)?)?)?;
                let accept = or(&quick, &and(&not(&reject)?, &le(&lhs, &rhs)?)?)?;
                let out = select(&and(&accept, &not(&s[2])?)?, &k, &s[1])?;
                Ok(vec![increment(&s[0])?, out, or(&s[2], &accept)?, keys[0].clone()])
            },
        )?;
        let result = select(&jnp::asarray(use_knuth)?, &sub(&knuth[1], &one()?)?,
            &lax::convert_element_type(&rejection[1], dtype)?)?;
        Ok(vec![select(&jnp::asarray(lam == 0.0)?, &zero, &result)?])
    }).call_values(std::slice::from_ref(key)).map(|mut out| out.remove(0))
}

/// `_shuffle`: repeated random-key stable sorts along `axis`, with
/// tjablin@'s round count.
pub fn shuffle(
    key: &CoreIrValue,
    x: &CoreIrValue,
    axis: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = jnp::shape(x)?;
    let size = shape.iter().product::<usize>();
    let rounds = (3.0 * (size.max(1) as f64).ln() / (u32::MAX as f64).ln()).ceil() as usize;
    let mut key = key.clone();
    let mut x = x.clone();
    for _ in 0..rounds {
        let keys = jnp::unstack(&fry::split(&key, &[2])?, 0)?;
        key = keys[0].clone();
        let bits = fry::random_bits(&keys[1], 32, &shape)?;
        x = lax::sort_key_val(&bits, &x, axis as isize, true)?.1;
    }
    Ok(x)
}

/// `random.permutation`.
pub fn permutation(
    key: &CoreIrValue,
    x: &CoreIrValue,
    axis: usize,
    independent: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = jnp::shape(x)?;
    let ndim = shape.len();
    if axis >= ndim {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        )));
    }
    if independent || ndim == 1 {
        return shuffle(key, x, axis);
    }
    let indices = lax::iota(DType::Int32, &[shape[axis]], 0)?;
    let shuffled = shuffle(key, &indices, 0)?;
    if shape[axis] == 0 {
        return Ok(x.clone());
    }
    take_indices(x, &shuffled, axis)
}

fn take_indices(x: &CoreIrValue, indices: &CoreIrValue, axis: usize) -> Result<CoreIrValue, CoreIrError> {
    let mut shape = jnp::shape(x)?;
    let ndim = shape.len();
    shape[axis] = 1;
    let indices = jnp::reshape(indices, &[-1, 1])?;
    lax::gather(
        x,
        &indices,
        lax::GatherDimensionNumbers {
            offset_dims: (0..ndim).filter(|&dim| dim != axis).collect(),
            collapsed_slice_dims: vec![axis],
            start_index_map: vec![axis],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
        },
        &shape,
        lax::GatherScatterMode::Clip,
    )
}

fn i32_data(array: &NdArrayValue) -> Vec<i64> {
    match array.storage() {
        NdArrayStorage::I32(values) => values.iter().map(|&value| value as i64).collect(),
        NdArrayStorage::I64(values) => values.clone(),
        other => panic!("expected integer storage, got {other:?}"),
    }
}

/// `random.choice` returning the drawn values (or indices when `population` is
/// `None`).
///
/// `population` is the array to sample from (`a` when it is an array);
/// `n_inputs` is its size along `axis` (or the integer `a`). `shape` is the
/// number of draws, `p` an optional probability vector.
pub fn choice(
    key: &CoreIrValue,
    population: Option<&CoreIrValue>,
    n_inputs: usize,
    shape: &[usize],
    replace: bool,
    p: Option<&[f64]>,
    mode: &str,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::{array_creation::zeros, reductions::cumsum, sorting::searchsorted};
    let dtype = DType::Int32;
    let n_draws: usize = shape.iter().product();
    let mut out_shape = shape.to_vec();
    let n_inputs = if let Some(a) = population {
        let dims = jnp::shape(a)?;
        if dims.is_empty() {
            return Err(value_error("choice expects an array population or an integer size"));
        }
        out_shape.extend_from_slice(&dims[1..]);
        dims[0]
    } else {
        n_inputs
    };
    if n_draws == 0 {
        return zeros(&out_shape, population.map(jnp::value_dtype).transpose()?.unwrap_or(dtype));
    }
    if n_inputs == 0 {
        return Err(value_error("a must be greater than 0 unless no samples are taken"));
    }
    if !replace && n_draws > n_inputs {
        return Err(value_error(format!(
            "Cannot take a larger sample (size {n_draws}) than population (size {n_inputs}) when 'replace=False'"
        )));
    }
    let out_shape: Vec<_> = out_shape.iter().map(|&d| d as isize).collect();
    let indices = if let Some(p) = p {
        if p.len() != n_inputs {
            return Err(value_error(format!(
                "p must be None or a 1D vector with the same size as a.shape[axis]. p has shape ({},) and a.shape[axis] is {n_inputs}.", p.len()
            )));
        }
        let weights = jnp::device_put_core(ndarray::ArrayView1::from(p).into_dyn())?;
        if replace {
            let cumulative = cumsum(&weights, None, None)?;
            let total = lax::slice(&cumulative, &[n_inputs - 1], &[n_inputs], None)?;
            let u = uniform(key, 0.0, 1.0, shape, DType::Float64)?;
            let r = lax::mul(&jnp::squeeze(&total, None)?, &lax::sub(&jnp::asarray(1.0_f64)?, &u)?)?;
            searchsorted(&cumulative, &r, "left", None)?
        } else {
            let g = gumbel(key, &[n_inputs], DType::Float64, mode)?;
            lax::top_k(&lax::add(&g, &lax::log(&weights)?)?, n_draws)?.1
        }
    } else if replace {
        randint(key, 0, n_inputs as i64, shape, dtype)?
    } else {
        let a = match population {
            Some(a) => a.clone(),
            None => lax::iota(dtype, &[n_inputs], 0)?,
        };
        let permuted = permutation(key, &a, 0, false)?;
        let mut limits = jnp::shape(&a)?;
        limits[0] = n_draws;
        let prefix = lax::slice(&permuted, &vec![0; limits.len()], &limits, None)?;
        return jnp::reshape(&prefix, &out_shape);
    };
    let result = match population {
        Some(a) => take_indices(a, &indices, 0)?,
        None => indices,
    };
    jnp::reshape(&result, &out_shape)
}

pub(super) fn f64_values_of(value: &CoreIrValue) -> Vec<f64> {
    match host(value).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => values.iter().map(|&value| value as f64).collect(),
        Ok(NdArrayStorage::F64(values)) => values,
        other => panic!("expected float storage, got {other:?}"),
    }
}

/// Flat index into an operand whose batch shape broadcasts against `batch`.
fn broadcast_index(flat: usize, batch: &[usize], operand: &[usize]) -> usize {
    if operand.is_empty() {
        return 0;
    }
    let mut remaining = flat;
    let mut indices = vec![0usize; batch.len()];
    for position in (0..batch.len()).rev() {
        let dim = batch[position];
        indices[position] = if dim == 0 { 0 } else { remaining % dim };
        remaining /= dim.max(1);
    }
    let mut operand_index = 0usize;
    let offset = batch.len() - operand.len();
    for (position, &dim) in operand.iter().enumerate() {
        let index = if dim == 1 {
            0
        } else {
            indices[offset + position]
        };
        operand_index = operand_index * dim.max(1) + index;
    }
    operand_index
}

/// `random.multivariate_normal` supporting `cholesky`, `svd`, and `eigh`.
pub fn multivariate_normal(
    key: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
    shape: Option<&[usize]>,
    dtype: DType,
    method: &str,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("multivariate_normal", dtype)?;
    if !matches!(method, "svd" | "eigh" | "cholesky") {
        return Err(value_error(
            "method must be one of {'svd', 'eigh', 'cholesky'}",
        ));
    }
    use crate::_src::numpy::{linalg, tensor_contractions::matmul};
    let mean_shape = jnp::shape(mean)?;
    let cov_shape = jnp::shape(cov)?;
    if mean_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "multivariate_normal requires mean.ndim >= 1, got mean.ndim == {}",
                mean_shape.len()
            ),
        )));
    }
    if cov_shape.len() < 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "multivariate_normal requires cov.ndim >= 2, got cov.ndim == {}",
                cov_shape.len()
            ),
        )));
    }
    let n = *mean_shape.last().expect("non-empty mean shape");
    if cov_shape[cov_shape.len() - 2..] != [n, n] {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "multivariate_normal requires cov.shape == (..., n, n) for n={n}, but got \
                 cov.shape == {}.", linalg::py_shape(&cov_shape)
            ),
        )));
    }
    let mean_batch = &mean_shape[..mean_shape.len() - 1];
    let cov_batch = &cov_shape[..cov_shape.len() - 2];
    let mut out_shape = if let Some(shape) = shape {
        let result = jnp::broadcast_shapes(&[shape, mean_batch, cov_batch])?;
        if result != shape {
            return Err(value_error(format!(
                "normal parameter shapes must be broadcast-compatible with shape argument, and the result of broadcasting the shapes must equal the shape argument, but got result {} for shape argument {}.",
                linalg::py_shape(&result), linalg::py_shape(shape)
            )));
        }
        result
    } else {
        jnp::broadcast_shapes(&[mean_batch, cov_batch])?
    };
    out_shape.push(n);
    let factor = match method {
        "svd" => {
            let (u, s, _) = linalg::svd(cov, true, true)?;
            lax::mul(&u.expect("compute_uv"), &lax::sqrt(&jnp::expand_dims(&s, -2)?)?)?
        }
        "eigh" => {
            let (w, v) = linalg::eigh(cov)?;
            let zero = scalar_of_dtype(0.0, jnp::value_dtype(&w)?)?;
            let w = lax::max(&jnp::expand_dims(&w, -2)?, &zero)?;
            lax::mul(&v.expect("eigenvectors"), &lax::sqrt(&w)?)?
        }
        _ => linalg::cholesky(cov)?,
    };
    let normals = normal(key, &out_shape, dtype)?;
    let samples = matmul(&factor, &jnp::expand_dims(&normals, -1)?)?;
    let mean = jnp::broadcast_to(mean, &out_shape)?;
    lax::add(&mean, &jnp::squeeze(&samples, Some(&[-1]))?)
}

fn int_or_float_array(values: Vec<f64>, dtype: DType, name: &str) -> Result<NdArrayValue, CoreIrError> {
    Ok(match dtype {
        DType::Float32 => NdArrayValue::from_vec_f32(values.into_iter().map(|v| v as f32).collect()),
        DType::Float64 => NdArrayValue::from_vec_f64(values),
        DType::Int8 => NdArrayValue::from_vec_i8(values.into_iter().map(|v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(values.into_iter().map(|v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(values.into_iter().map(|v| v as i32).collect()),
        DType::Int64 => NdArrayValue::from_vec_i64(values.into_iter().map(|v| v as i64).collect()),
        other => {
            return Err(value_error(format!(
                "dtype argument to `{name}` must be a float or signed int dtype, got {other}"
            )));
        }
    })
}

/// `random.categorical`: Gumbel-max sampling along `axis` of `logits`.
pub fn categorical(
    key: &CoreIrValue,
    logits: &CoreIrValue,
    axis: isize,
    shape: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let logits_host = host(logits)?;
    let logits_shape = logits_host.shape();
    let ndim = logits_shape.len();
    if ndim == 0 {
        return Err(value_error("categorical requires logits.ndim >= 1"));
    }
    let ax_signed = if axis < 0 { ndim as isize + axis } else { axis };
    if ax_signed < 0 || ax_signed >= ndim as isize {
        return Err(value_error(format!(
            "axis {axis} is out of bounds for logits of dimension {ndim}"
        )));
    }
    let ax = ax_signed as usize;
    let num_categories = logits_shape[ax];
    if num_categories == 0 {
        return Err(value_error(
            "categorical requires a non-empty category axis",
        ));
    }
    let mut batch_shape: Vec<usize> = logits_shape
        .iter()
        .enumerate()
        .filter(|&(dim, _)| dim != ax)
        .map(|(_, &size)| size)
        .collect();
    let out_shape = match shape {
        None => batch_shape.clone(),
        Some(requested) => {
            let combined = crate::_src::ndarray_host::broadcast_shapes(requested, &batch_shape)
                .map_err(|e| value_error(e.to_string()))?;
            if combined != requested {
                return Err(value_error(format!(
                    "categorical got logits batch shape {batch_shape:?}, which cannot broadcast to requested shape {requested:?}"
                )));
            }
            requested.to_vec()
        }
    };
    let mut perm: Vec<usize> = (0..ndim).filter(|&dim| dim != ax).collect();
    perm.push(ax);
    let moved = logits_host
        .transpose(Some(&perm))
        .map_err(|e| value_error(e.to_string()))?;
    let logits_vals: Vec<f64> = crate::_src::ndarray_host::storage_to_nums(moved.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_f64)
        .collect();
    let mut gumbel_shape = out_shape.clone();
    gumbel_shape.push(num_categories);
    let g = gumbel(key, &gumbel_shape, DType::Float64, "low")?;
    let g_vals = f64_values_of(&g);
    let out_size: usize = out_shape.iter().product();
    let mut indices = Vec::with_capacity(out_size);
    if batch_shape.is_empty() {
        batch_shape.push(1);
    }
    for flat in 0..out_size {
        let b_idx = if logits_shape.len() == 1 {
            0
        } else {
            broadcast_index(flat, &out_shape, &batch_shape)
        };
        let l_slice = &logits_vals[b_idx * num_categories..(b_idx + 1) * num_categories];
        let g_slice = &g_vals[flat * num_categories..(flat + 1) * num_categories];
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for c in 0..num_categories {
            let score = l_slice[c] + g_slice[c];
            if score > best_val {
                best_val = score;
                best_idx = c;
            }
        }
        indices.push(best_idx as i32);
    }
    reshape(NdArrayValue::from_vec_i32(indices), &out_shape)
}

/// `random.weibull_min`: `scale * (-ln(1 - U))^(1 / concentration)`.
pub fn weibull_min(
    key: &CoreIrValue,
    scale: f64,
    concentration: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("weibull_min", dtype)?;
    let inv_c = 1.0 / concentration;
    let values = uniform_values(key, 0.0, 1.0, shape, dtype)?
        .into_iter()
        .map(|u| scale * (-f64::ln_1p(-u)).powf(inv_c))
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.rayleigh`: `scale * sqrt(-2 * ln(1 - U))`.
pub fn rayleigh(
    key: &CoreIrValue,
    scale: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("rayleigh", dtype)?;
    let values = uniform_values(key, 0.0, 1.0, shape, dtype)?
        .into_iter()
        .map(|u| scale * (-2.0 * f64::ln_1p(-u)).sqrt())
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.lognormal`: `exp(sigma * normal(key, shape, dtype))`.
pub fn lognormal(
    key: &CoreIrValue,
    sigma: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("lognormal", dtype)?;
    let z = normal(key, shape, dtype)?;
    let values = f64_values_of(&z)
        .into_iter()
        .map(|v| (sigma * v).exp())
        .collect();
    reshape(float_array(values, dtype), shape)
}

/// `random.geometric`: 1-based geometric trials via inverse CDF `floor(ln(1 - U) / ln(1 - p)) + 1`.
pub fn geometric(
    key: &CoreIrValue,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let bits = dtype_bits(dtype).ok_or_else(|| {
        type_error(format!(
            "dtype argument to `geometric` must be an integer dtype, got {dtype}"
        ))
    })?;
    if !bits.1 {
        return Err(type_error(format!(
            "dtype argument to `geometric` must be a signed integer dtype, got {dtype}"
        )));
    }
    if !(p > 0.0 && p <= 1.0) {
        return Err(value_error(format!(
            "geometric requires 0 < p <= 1, got p={p}"
        )));
    }
    let size: usize = shape.iter().product();
    let samples: Vec<i64> = if p == 1.0 {
        let _ = single_key(key)?;
        vec![1i64; size]
    } else {
        let denom = f64::ln_1p(-p);
        uniform_values(key, 0.0, 1.0, shape, DType::Float64)?
            .into_iter()
            .map(|u| (f64::ln_1p(-u) / denom).floor() as i64 + 1)
            .collect()
    };
    let array = match dtype {
        DType::Int8 => NdArrayValue::from_vec_i8(samples.iter().map(|&v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(samples.iter().map(|&v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(samples.iter().map(|&v| v as i32).collect()),
        _ => NdArrayValue::from_vec_i64(samples),
    };
    reshape(array, shape)
}

/// Exact single Binomial(n, p) draw: BINV for `n * p < 10`, Hormann BTRS for `n * p >= 10`.
fn binomial_one(key: [u32; 2], n: f64, p: f64) -> f64 {
    let n = n.floor();
    if n <= 0.0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return n;
    }
    let flipped = p > 0.5;
    let p_eff = if flipped { 1.0 - p } else { p };
    let draw = if n * p_eff < 10.0 {
        let q = 1.0 - p_eff;
        let r = p_eff / q;
        let g = (n + 1.0) * r;
        let mut u = uniform_scalar(key, DType::Float64);
        let mut f = q.powf(n);
        let mut k = 0.0_f64;
        while u > f && k < n {
            u -= f;
            k += 1.0;
            f *= g / k - r;
            if f <= 0.0 {
                break;
            }
        }
        k
    } else {
        use statrs::function::gamma::ln_gamma;
        let spq = (n * p_eff * (1.0 - p_eff)).sqrt();
        let b = 1.15 + 2.53 * spq;
        let a = -0.0873 + 0.0248 * b + 0.01 * p_eff;
        let c = n * p_eff + 0.5;
        let v_r = 0.92 - 4.2 / b;
        let alpha = (2.83 + 5.1 / b) * spq;
        let lpq = (p_eff / (1.0 - p_eff)).ln();
        let m = ((n + 1.0) * p_eff).floor();
        let h = ln_gamma(m + 1.0) + ln_gamma(n - m + 1.0);
        let mut rng = key;
        loop {
            let (next_rng, k_u, k_v) = split_triple(rng);
            rng = next_rng;
            let u = uniform_scalar(k_u, DType::Float64) - 0.5;
            let v = uniform_scalar(k_v, DType::Float64);
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + c).floor();
            if k < 0.0 || k > n {
                continue;
            }
            if us >= 0.07 && v <= v_r {
                break k;
            }
            let lhs = (v * alpha / (a / (us * us) + b)).ln();
            let rhs = h - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0) + (k - m) * lpq;
            if lhs <= rhs {
                break k;
            }
        }
    };
    if flipped { n - draw } else { draw }
}

/// `random.binomial`: exact Binomial(n, p) sampler (BINV + Hormann BTRS).
pub fn binomial(
    key: &CoreIrValue,
    n: f64,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if !(0.0..=1.0).contains(&p) || n < 0.0 || !n.is_finite() {
        return Err(value_error(format!(
            "binomial requires finite n >= 0 and 0 <= p <= 1, got n={n}, p={p}"
        )));
    }
    let size: usize = shape.iter().product();
    let keys = crate::random::split(key, &[size])?;
    let key_values = fry::check_key(&keys)?;
    let mut samples = Vec::with_capacity(size);
    for index in 0..size {
        let sk = [key_values[2 * index], key_values[2 * index + 1]];
        samples.push(binomial_one(sk, n, p));
    }
    let array = int_or_float_array(samples, dtype, "binomial")?;
    reshape(array, shape)
}

/// `random.multinomial`: conditional binomial stick-breaking sampler.
/// `shape` specifies the optional batch shape; output shape is `batch_shape + [k]`.
pub fn multinomial(
    key: &CoreIrValue,
    n: i64,
    p: &CoreIrValue,
    shape: Option<&[usize]>,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if n < 0 {
        return Err(value_error(format!(
            "multinomial requires n >= 0, got n={n}"
        )));
    }
    let p_host = host(p)?;
    let p_shape = p_host.shape();
    if p_shape.is_empty() {
        return Err(value_error("multinomial requires p.ndim >= 1"));
    }
    let k = *p_shape.last().expect("non-empty p shape");
    if k == 0 {
        return Err(value_error(
            "multinomial requires a non-empty probability vector",
        ));
    }
    let p_batch = &p_shape[..p_shape.len() - 1];
    let batch_shape = match shape {
        None => p_batch.to_vec(),
        Some(requested) => {
            let combined = crate::_src::ndarray_host::broadcast_shapes(requested, p_batch)
                .map_err(|e| value_error(e.to_string()))?;
            if combined != requested {
                return Err(value_error(format!(
                    "multinomial got p batch shape {p_batch:?}, which cannot broadcast to requested shape {requested:?}"
                )));
            }
            requested.to_vec()
        }
    };
    let p_vals: Vec<f64> = crate::_src::ndarray_host::storage_to_nums(p_host.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_f64)
        .collect();
    let batch: usize = batch_shape.iter().product();
    let mut out_shape = batch_shape.clone();
    out_shape.push(k);
    let keys = crate::random::split(key, &[batch])?;
    let key_values = fry::check_key(&keys)?;
    let mut out = Vec::with_capacity(batch * k);
    for b in 0..batch {
        let p_idx = broadcast_index(b, &batch_shape, p_batch);
        let probs = &p_vals[p_idx * k..(p_idx + 1) * k];
        let mut rng = [key_values[2 * b], key_values[2 * b + 1]];
        let mut rem_n = n as f64;
        for j in 0..k - 1 {
            let rem_p: f64 = probs[j..].iter().sum();
            let count = if rem_n <= 0.0 || rem_p <= 0.0 {
                0.0
            } else {
                let (next_rng, sk) = split_pair(rng);
                rng = next_rng;
                let cond_p = (probs[j] / rem_p).clamp(0.0, 1.0);
                binomial_one(sk, rem_n, cond_p)
            };
            out.push(count);
            rem_n -= count;
        }
        out.push(rem_n.max(0.0));
    }
    let array = int_or_float_array(out, dtype, "multinomial")?;
    reshape(array, &out_shape)
}

/// `random.orthogonal`: Haar-uniform orthogonal matrices via Mezzadri (2007) QR sign correction.
pub fn orthogonal(
    key: &CoreIrValue,
    n: usize,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    orthogonal_matrix(key, n, n, shape, dtype)
}

pub(crate) fn orthogonal_matrix(
    key: &CoreIrValue,
    rows: usize,
    cols: usize,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("orthogonal", dtype)?;
    let mut dims = shape.to_vec();
    dims.extend([rows.max(cols), rows.min(cols)]);
    if dims.contains(&0) {
        fry::key_shape(key)?;
        dims[shape.len()..].copy_from_slice(&[rows, cols]);
        return crate::_src::numpy::array_creation::zeros(&dims, dtype);
    }
    let z = normal(key, &dims, dtype)?;
    let (q, r) = crate::_src::lax::linalg::qr(&z, false)?;
    let d = crate::_src::numpy::linalg::diagonal(&r, 0)?;
    let signs = jnp::expand_dims(&lax::sign(&d)?, -2)?;
    let out = lax::mul(&q, &signs)?;
    if rows < cols {
        jnp::matrix_transpose(&out)
    } else {
        Ok(out)
    }
}

/// `random.ball`: uniform samples in the `L_p` unit ball in `R^d` (Barthe et al. 2005).
pub fn ball(
    key: &CoreIrValue,
    d: usize,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("ball", dtype)?;
    if !(p > 0.0) {
        return Err(value_error(format!("ball requires p > 0, got p={p}")));
    }
    let mut out_shape = shape.to_vec();
    out_shape.push(d);
    let batch: usize = shape.iter().product();
    if batch == 0 || d == 0 {
        let _ = single_key(key)?;
        return reshape(float_array(Vec::new(), dtype), &out_shape);
    }
    if p.is_infinite() {
        return uniform(key, -1.0, 1.0, &out_shape, dtype);
    }
    let k_pair = single_key(key)?;
    let (key_g, key_r, key_s) = split_triple(k_pair);
    let radii: Vec<f64> = uniform_values(&key_value(key_r), 0.0, 1.0, shape, DType::Float64)?
        .into_iter()
        .map(|u| u.powf(1.0 / d as f64))
        .collect();
    let mut out = Vec::with_capacity(batch * d);
    if (p - 2.0).abs() <= f64::EPSILON {
        let g = normal(&key_value(key_g), &out_shape, DType::Float64)?;
        let g_vals = f64_values_of(&g);
        for b in 0..batch {
            let slice = &g_vals[b * d..(b + 1) * d];
            let norm: f64 = slice.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let scale = if norm == 0.0 { 0.0 } else { radii[b] / norm };
            for &v in slice {
                out.push(v * scale);
            }
        }
    } else {
        let inv_p = 1.0 / p;
        let alpha = Arc::new(float_array(vec![inv_p], DType::Float64)) as CoreIrValue;
        let g_gamma = gamma(&key_value(key_g), &alpha, &out_shape, DType::Float64)?;
        let g_vals = f64_values_of(&g_gamma);
        let signs_arr = rademacher(&key_value(key_s), &out_shape, DType::Int32)?;
        let signs = i32_data(host(&signs_arr)?);
        for b in 0..batch {
            let slice = &g_vals[b * d..(b + 1) * d];
            let sign_slice = &signs[b * d..(b + 1) * d];
            let norm_p = slice.iter().sum::<f64>().powf(inv_p);
            let scale = if norm_p == 0.0 { 0.0 } else { radii[b] / norm_p };
            for (&gv, &sv) in slice.iter().zip(sign_slice.iter()) {
                out.push((sv as f64) * gv.powf(inv_p) * scale);
            }
        }
    }
    reshape(float_array(out, dtype), &out_shape)
}

use super::super::prng::PrngKey;

pub(crate) fn key_array(key: PrngKey) -> crate::Array {
    crate::Array::from_host(ndarray::ArrayView1::from(&key.0[..]).into_dyn()).expect("PRNG key")
}

/// Generates `n` uniform `f64` samples in `[minval, maxval)`.
pub fn uniform_f64(key: PrngKey, n: usize, minval: f64, maxval: f64) -> Vec<f64> {
    crate::random::uniform(&key_array(key), minval, maxval, &[n], DType::Float64)
        .to_host::<f64>().expect("uniform samples").into_iter().collect()
}

/// Generates `n` Bernoulli booleans with probability `p`.
pub fn bernoulli_f64(key: PrngKey, n: usize, p: f64) -> Vec<bool> {
    crate::random::bernoulli(&key_array(key), p, &[n], DType::Float64)
        .to_host::<bool>().expect("bernoulli samples").into_iter().collect()
}
