use super::*;

/// _check_shape requires broadcasting to preserve the requested result shape.
fn check_shape(name: &str, shape: &[usize], params: &[&[usize]]) -> Result<(), CoreIrError> {
    use crate::_src::util::python_tuple;
    let shapes = std::iter::once(shape)
        .chain(params.iter().copied())
        .collect::<Vec<_>>();
    let result = jnp::broadcast_shapes(&shapes).map_err(|_| {
        let list = shapes
            .iter()
            .map(|s| python_tuple(s))
            .collect::<Vec<_>>()
            .join(", ");
        value_error(format!(
            "Incompatible shapes for broadcasting: shapes=[{list}]"
        ))
    })?;
    if result != shape {
        return Err(value_error(format!(
            "{name} parameter shapes must be broadcast-compatible with shape argument, and the result of broadcasting the shapes must equal the shape argument, but got result {} for shape argument {}.",
            python_tuple(&result),
            python_tuple(shape)
        )));
    }
    Ok(())
}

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
        return Err(value_error(
            "dirichlet requires alpha.ndim >= 1, got alpha.ndim == 0",
        ));
    };
    let mut out_shape = shape.to_vec();
    check_shape("dirichlet", shape, &[&dims[..dims.len() - 1]])?;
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
    check_shape("gamma", shape, &[&jnp::shape(alpha)?])?;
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
            &[
                keys[0].clone(),
                zeros(&[n], dtype)?,
                fill(1.0)?,
                fill(2.0)?,
                d.clone(),
                c,
            ],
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
                        let lo = if width == 32 {
                            (-1.0f32).next_up() as f64
                        } else {
                            (-1.0f64).next_up()
                        };
                        let u = draw(&next[1], lo)?;
                        let x = mul(
                            &f(std::f64::consts::SQRT_2)?,
                            &crate::scipy::special::erfinv(&u)?,
                        )?;
                        let v = add(&f(1.0)?, &mul(&x, &p[3])?)?;
                        Ok(vec![
                            next[0].clone(),
                            select(&pending, &x, &p[1])?,
                            select(&pending, &v, &p[2])?,
                            p[3].clone(),
                        ])
                    },
                )?;
                let x = mul(&probe[1], &probe[1])?;
                let v = mul(&mul(&probe[2], &probe[2])?, &probe[2])?;
                let u = draw(&split[2], 0.0)?;
                Ok(vec![
                    split[0].clone(),
                    select(&active, &x, &s[1])?,
                    select(&active, &v, &s[2])?,
                    select(&active, &u, &s[3])?,
                    s[4].clone(),
                    s[5].clone(),
                ])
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
    })
    .call_values(&[key.clone(), alpha.clone()])
    .map(|mut out| out.remove(0))
}

/// Trace the carry of a random sampler through the native while primitive.
fn sample_loop(
    init: &[CoreIrValue],
    cond: impl FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
    body: impl FnOnce(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    use crate::_src::{api::trace_to_jaxpr, core::ShapedArray};
    let avals = init
        .iter()
        .map(|x| {
            let shape = jnp::shape(x)?.into_iter().map(Into::into).collect();
            Ok(ShapedArray::new(shape, jnp::value_dtype(x)?, false))
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let (cond, cc) = trace_to_jaxpr(cond, &avals)?;
    let (body, bc) = trace_to_jaxpr(body, &avals)?;
    let cond = cond
        .with_consts(cc)
        .map_err(|e| value_error(format!("{e:?}")))?;
    let body = body
        .with_consts(bc)
        .map_err(|e| value_error(format!("{e:?}")))?;
    lax::while_loop(&cond, &body, 0, 0, init)
}

/// _poisson_one_key with a scalar rate.
pub fn poisson(
    key: &CoreIrValue,
    lam: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::{
        array_creation::{full, zeros},
        reductions::any,
    };
    use lax::{
        abs, add, bitwise_and as and, bitwise_or as or, div, ge, gt, le, log, lt, mul, not, select,
        sub,
    };
    let Some((bits, true)) = dtype_bits(dtype) else {
        return Err(type_error(format!(
            "random_poisson requires an integer dtype, got {dtype}"
        )));
    };
    if shape.contains(&0) {
        return zeros(shape, dtype);
    }
    let max_iters = i64::MAX >> (64 - bits);
    let lam = lam as f32;
    let f = |x: f32| jnp::asarray(x);
    let draw = |key: &CoreIrValue| uniform(key, 0.0, 1.0, shape, DType::Float32);
    let pending = |i: &CoreIrValue, mask: &CoreIrValue| -> Result<_, CoreIrError> {
        Ok(vec![and(
            &any(mask, None, false)?,
            &lt(i, &jnp::asarray(max_iters)?)?,
        )?])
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
            &[
                jnp::asarray(0_i64)?,
                zero.clone(),
                key.clone(),
                zeros(shape, DType::Float32)?,
            ],
            |s| pending(&s[0], &gt(&s[3], &f(-rate)?)?),
            |s| {
                let keys = jnp::unstack(&fry::split(&s[2], &[2])?, 0)?;
                let k = select(&gt(&s[3], &f(-rate)?)?, &add(&s[1], &one()?)?, &s[1])?;
                let prod = add(&s[3], &log(&draw(&keys[1])?)?)?;
                Ok(vec![increment(&s[0])?, k, keys[0].clone(), prod])
            },
        )?;
        let rejection = sample_loop(
            &[
                jnp::asarray(0_i64)?,
                full(shape, -1.0_f32)?,
                zeros(shape, DType::Bool)?,
                key.clone(),
            ],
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
                let reject = or(
                    &lt(&k, &f(0.0)?)?,
                    &and(&lt(&us, &f(0.013)?)?, &gt(&v, &us)?)?,
                )?;
                let accept = or(&quick, &and(&not(&reject)?, &le(&lhs, &rhs)?)?)?;
                let out = select(&and(&accept, &not(&s[2])?)?, &k, &s[1])?;
                Ok(vec![
                    increment(&s[0])?,
                    out,
                    or(&s[2], &accept)?,
                    keys[0].clone(),
                ])
            },
        )?;
        let result = select(
            &jnp::asarray(use_knuth)?,
            &sub(&knuth[1], &one()?)?,
            &lax::convert_element_type(&rejection[1], dtype)?,
        )?;
        Ok(vec![select(&jnp::asarray(lam == 0.0)?, &zero, &result)?])
    })
    .call_values(std::slice::from_ref(key))
    .map(|mut out| out.remove(0))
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

fn take_indices(
    x: &CoreIrValue,
    indices: &CoreIrValue,
    axis: usize,
) -> Result<CoreIrValue, CoreIrError> {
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
            return Err(value_error(
                "choice expects an array population or an integer size",
            ));
        }
        out_shape.extend_from_slice(&dims[1..]);
        dims[0]
    } else {
        n_inputs
    };
    if n_draws == 0 {
        return zeros(
            &out_shape,
            population
                .map(jnp::value_dtype)
                .transpose()?
                .unwrap_or(dtype),
        );
    }
    if n_inputs == 0 {
        return Err(value_error(
            "a must be greater than 0 unless no samples are taken",
        ));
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
                "p must be None or a 1D vector with the same size as a.shape[axis]. p has shape ({},) and a.shape[axis] is {n_inputs}.",
                p.len()
            )));
        }
        let weights = jnp::device_put_core(ndarray::ArrayView1::from(p).into_dyn())?;
        if replace {
            let cumulative = cumsum(&weights, None, None)?;
            let total = lax::slice(&cumulative, &[n_inputs - 1], &[n_inputs], None)?;
            let u = uniform(key, 0.0, 1.0, shape, DType::Float64)?;
            let r = lax::mul(
                &jnp::squeeze(&total, None)?,
                &lax::sub(&jnp::asarray(1.0_f64)?, &u)?,
            )?;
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
                 cov.shape == {}.",
                crate::_src::util::python_tuple(&cov_shape)
            ),
        )));
    }
    let mean_batch = &mean_shape[..mean_shape.len() - 1];
    let cov_batch = &cov_shape[..cov_shape.len() - 2];
    let mut out_shape = if let Some(shape) = shape {
        check_shape("normal", shape, &[mean_batch, cov_batch])?;
        shape.to_vec()
    } else {
        jnp::broadcast_shapes(&[mean_batch, cov_batch])?
    };
    out_shape.push(n);
    let factor = match method {
        "svd" => {
            let (u, s, _) = linalg::svd(cov, true, true)?;
            lax::mul(
                &u.expect("compute_uv"),
                &lax::sqrt(&jnp::expand_dims(&s, -2)?)?,
            )?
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

/// `random.categorical`: Gumbel-max sampling along `axis` of `logits`.
pub fn categorical(
    key: &CoreIrValue,
    logits: &CoreIrValue,
    axis: isize,
    shape: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError> {
    let logits_shape = jnp::shape(logits)?;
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
    let mut batch = logits_shape;
    batch.remove(ax);
    let shape = shape.unwrap_or(&batch);
    check_shape("categorical", shape, &[&batch])?;
    let axis = shape.len() - batch.len() + ax;
    let mut dims = shape.to_vec();
    dims.insert(axis, num_categories);
    let g = gumbel(key, &dims, jnp::value_dtype(logits)?, "low")?;
    let scores = lax::add(&g, &jnp::broadcast_to(logits, &dims)?)?;
    jnp::argmax(&scores, Some(axis as isize), DType::Int32)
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
    let inv_c = lax::div(
        &scalar_of_dtype(1.0, dtype)?,
        &scalar_of_dtype(concentration, dtype)?,
    )?;
    let e = exponential(key, shape, dtype)?;
    lax::mul(&lax::pow(&e, &inv_c)?, &scalar_of_dtype(scale, dtype)?)
}

/// `random.rayleigh`: `scale * sqrt(-2 * ln(U))`.
pub fn rayleigh(
    key: &CoreIrValue,
    scale: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("rayleigh", dtype)?;
    let u = uniform(key, 0.0, 1.0, shape, dtype)?;
    let x = lax::mul(&lax::log(&u)?, &scalar_of_dtype(-2.0, dtype)?)?;
    lax::mul(&scalar_of_dtype(scale, dtype)?, &lax::sqrt(&x)?)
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
    lax::exp(&lax::mul(&z, &scalar_of_dtype(sigma, dtype)?)?)
}

/// `random.geometric`: 1-based geometric trials via inverse CDF `floor(ln(U) / ln(1 - p)) + 1`.
pub fn geometric(
    key: &CoreIrValue,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if dtype_bits(dtype).is_none() {
        return Err(value_error(format!(
            "dtype argument to `geometric` must be an int dtype, got {dtype}"
        )));
    }
    let u = uniform(key, 0.0, 1.0, shape, DType::Float64)?;
    let one = jnp::asarray(1.0_f64)?;
    let u = lax::select(
        &lax::eq(&u, &jnp::asarray(0.0_f64)?)?,
        &jnp::broadcast_to(&one, shape)?,
        &u,
    )?;
    let ratio = lax::div(&lax::log(&u)?, &lax::log1p(&jnp::asarray(-p)?)?)?;
    lax::convert_element_type(&lax::add(&lax::floor(&ratio)?, &one)?, dtype)
}

fn stirling_approx_tail(
    table: &CoreIrValue,
    k: &CoreIrValue,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    use lax::{add, div, mul, sub};
    let f = |v| scalar_of_dtype(v, dtype);
    let small = lax::le(k, &f(9.0)?)?;
    let k = lax::clamp(&f(0.0)?, k, &f(9.0)?)?;
    let next = add(&k, &f(1.0)?)?;
    let sq = mul(&next, &next)?;
    let term = sub(&f(1.0 / 360.0)?, &div(&f(1.0 / 1260.0)?, &sq)?)?;
    let approx = div(&sub(&f(1.0 / 12.0)?, &div(&term, &sq)?)?, &next)?;
    let indices = lax::convert_element_type(&lax::floor(&k)?, DType::Int32)?;
    let values = take_indices(table, &indices, 0)?;
    let shape = jnp::shape(&k)?
        .into_iter()
        .map(|d| d as isize)
        .collect::<Vec<_>>();
    lax::select(&small, &jnp::reshape(&values, &shape)?, &approx)
}

/// _binomial_inversion and _btrs both consume the original key.
fn binomial_draws(
    key: &CoreIrValue,
    count: &CoreIrValue,
    prob: &CoreIrValue,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::reductions::any;
    use lax::{
        add, bitwise_and as and, bitwise_or as or, div, floor, ge, gt, le, log, lt, mul, not,
        select, sub,
    };
    let shape = jnp::shape(prob)?;
    let dt = jnp::value_dtype(prob)?;
    let f = |v| scalar_of_dtype(v, dt);
    let fill = |v| jnp::broadcast_to(&f(v)?, &shape);
    let draw = |k: &CoreIrValue| uniform(k, 0.0, 1.0, &shape, dt);
    let pending = |i: &CoreIrValue, mask: &CoreIrValue| -> Result<_, CoreIrError> {
        let limit = if dtype == DType::Float64 {
            f64::MAX
        } else {
            f32::MAX as f64
        };
        let within = lt(
            &lax::convert_element_type(i, dtype)?,
            &scalar_of_dtype(limit, dtype)?,
        )?;
        Ok(vec![and(&any(mask, None, false)?, &within)?])
    };
    let low = lt(prob, &f(0.5)?)?;
    let q = select(&low, prob, &sub(&f(1.0)?, prob)?)?;
    let bad_count = or(&not(&lax::eq(count, count)?)?, &lt(count, &f(0.0)?)?)?;
    let infinite = lax::eq(&lax::abs(count)?, &f(f64::INFINITY)?)?;
    let nan = not(&lax::eq(&q, &q)?)?;
    let bad_q = or(&nan, &lt(&q, &f(0.0)?)?)?;
    let q = select(&bad_q, &fill(0.01)?, &q)?;
    let inversion = or(&bad_count, &le(&mul(count, &q)?, &f(10.0)?)?)?;
    let count = floor(count)?;
    let count_inv = select(&inversion, &count, &fill(0.0)?)?;
    let inv = sample_loop(
        &[
            jnp::asarray(0_i32)?,
            fill(0.0)?,
            fill(0.0)?,
            key.clone(),
            count_inv,
            lax::log1p(&lax::neg(&q)?)?,
        ],
        |s| pending(&s[0], &le(&s[2], &s[4])?),
        |s| {
            let keys = jnp::unstack(&fry::split(&s[3], &[2])?, 0)?;
            let k = select(&le(&s[2], &s[4])?, &add(&s[1], &f(1.0)?)?, &s[1])?;
            let geom = lax::ceil(&div(&log(&draw(&keys[0])?)?, &s[5])?)?;
            Ok(vec![
                add(&s[0], &jnp::asarray(1_i32)?)?,
                k,
                add(&s[2], &geom)?,
                keys[1].clone(),
                s[4].clone(),
                s[5].clone(),
            ])
        },
    )?;
    let n = select(&inversion, &fill(1e4)?, &count)?;
    let p = select(&inversion, &fill(0.5)?, &q)?;
    let accepted = crate::_src::numpy::array_creation::zeros(&shape, DType::Bool)?;
    let btrs = sample_loop(
        &[
            jnp::asarray(0_i32)?,
            fill(-1.0)?,
            accepted,
            key.clone(),
            n,
            p,
        ],
        |s| pending(&s[0], &not(&s[2])?),
        |s| {
            let (n, p) = (&s[4], &s[5]);
            let coefficients = ndarray::array![
                0.0810614667953272_f64,
                0.0413406959554092,
                0.0276779256849983,
                0.02079067210376509,
                0.0166446911898211,
                0.0138761288230707,
                0.0118967099458917,
                0.0104112652619720,
                0.00925546218271273,
                0.00833056343336287,
            ]
            .into_dyn();
            let table = lax::convert_element_type(&jnp::asarray(coefficients)?, dt)?;
            let one = f(1.0)?;
            let half = f(0.5)?;
            let complement = sub(&one, p)?;
            let np = mul(n, p)?;
            let stddev = lax::sqrt(&mul(&np, &complement)?)?;
            let b = add(&f(1.15)?, &mul(&f(2.53)?, &stddev)?)?;
            let a = add(
                &add(&f(-0.0873)?, &mul(&f(0.0248)?, &b)?)?,
                &mul(&f(0.01)?, p)?,
            )?;
            let c = add(&np, &half)?;
            let vr = sub(&f(0.92)?, &div(&f(4.2)?, &b)?)?;
            let r = div(p, &complement)?;
            let alpha = mul(&add(&f(2.83)?, &div(&f(5.1)?, &b)?)?, &stddev)?;
            let m = floor(&mul(&add(n, &one)?, p)?)?;
            let keys = jnp::unstack(&fry::split(&s[3], &[3])?, 0)?;
            let u = sub(&draw(&keys[1])?, &half)?;
            let v = draw(&keys[2])?;
            let us = sub(&half, &lax::abs(&u)?)?;
            let quick = and(&ge(&us, &f(0.07)?)?, &le(&v, &vr)?)?;
            let scale = add(&div(&mul(&f(2.0)?, &a)?, &us)?, &b)?;
            let k = floor(&add(&mul(&scale, &u)?, &c)?)?;
            let reject = or(&lt(&k, &f(0.0)?)?, &gt(&k, n)?)?;
            let den = add(&div(&a, &mul(&us, &us)?)?, &b)?;
            let v = log(&div(&mul(&v, &alpha)?, &den)?)?;
            let nm = sub(n, &m)?;
            let nk = sub(n, &k)?;
            let nm1 = add(&nm, &one)?;
            let nk1 = add(&nk, &one)?;
            let first = div(&add(&m, &one)?, &mul(&r, &nm1)?)?;
            let third = div(&mul(&r, &nk1)?, &add(&k, &one)?)?;
            let ub = add(
                &mul(&add(&m, &half)?, &log(&first)?)?,
                &mul(&add(n, &one)?, &log(&div(&nm1, &nk1)?)?)?,
            )?;
            let ub = add(&ub, &mul(&add(&k, &half)?, &log(&third)?)?)?;
            let ub = add(
                &add(&ub, &stirling_approx_tail(&table, &m, dt)?)?,
                &stirling_approx_tail(&table, &nm, dt)?,
            )?;
            let ub = sub(
                &sub(&ub, &stirling_approx_tail(&table, &k, dt)?)?,
                &stirling_approx_tail(&table, &nk, dt)?,
            )?;
            let accept = or(&quick, &and(&not(&reject)?, &le(&v, &ub)?)?)?;
            Ok(vec![
                add(&s[0], &jnp::asarray(1_i32)?)?,
                select(&accept, &k, &s[1])?,
                or(&s[2], &accept)?,
                keys[0].clone(),
                n.clone(),
                p.clone(),
            ])
        },
    )?;
    let samples = select(&inversion, &sub(&inv[1], &f(1.0)?)?, &btrs[1])?;
    let invalid = or(&bad_q, &bad_count)?;
    let samples = select(&invalid, &fill(f64::NAN)?, &samples)?;
    let samples = select(
        &and(&infinite, &not(&invalid)?)?,
        &fill(f64::INFINITY)?,
        &samples,
    )?;
    let samples = lax::convert_element_type(&samples, dtype)?;
    let keep = or(&or(&low, &bad_count)?, &or(&nan, &infinite)?)?;
    select(
        &keep,
        &samples,
        &sub(&lax::convert_element_type(&count, dtype)?, &samples)?,
    )
}

pub fn binomial(
    key: &CoreIrValue,
    n: f64,
    p: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::array_creation::full;
    check_float("binomial", dtype)?;
    jit(|args: &[CoreIrValue]| {
        let count = full(shape, n)?;
        let prob = full(shape, p)?;
        Ok(vec![binomial_draws(&args[0], &count, &prob, dtype)?])
    })
    .call_values(std::slice::from_ref(key))
    .map(|mut out| out.remove(0))
}

pub fn multinomial(
    key: &CoreIrValue,
    n: i64,
    p: &CoreIrValue,
    shape: Option<&[usize]>,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::numpy::{indexing::flip, reductions::cumsum};
    let dims = jnp::shape(p)?;
    let (&categories, batch) = dims
        .split_last()
        .ok_or_else(|| value_error("multinomial requires p.ndim >= 1"))?;
    if let Some(shape) = shape {
        check_shape("multinomial", shape, &[&[], batch])?;
    }
    let shape = shape.unwrap_or(batch);
    let mut out_shape = shape.to_vec();
    out_shape.push(categories);
    let dt = match jnp::value_dtype(p)? {
        DType::Float32 => DType::Float32,
        _ => DType::Float64,
    };
    let f = |v| scalar_of_dtype(v, dt);
    let p = jnp::broadcast_to(&lax::convert_element_type(p, dt)?, &out_shape)?;
    if categories == 0 {
        return lax::convert_element_type(&p, dtype);
    }
    let reverse = |v: &CoreIrValue| flip(v, Some(&[-1]));
    let remaining = reverse(&cumsum(&reverse(&p)?, Some(-1), None)?)?;
    let den = lax::select(
        &lax::eq(&remaining, &f(0.0)?)?,
        &jnp::broadcast_to(&f(1.0)?, &out_shape)?,
        &remaining,
    )?;
    let ratios = jnp::unstack(&lax::div(&p, &den)?, -1)?;
    let keys = jnp::unstack(&fry::split(key, &[categories])?, 0)?;
    let mut remainder = jnp::broadcast_to(&f(n as f64)?, shape)?;
    let mut counts = Vec::with_capacity(categories);
    let draw = jit(|args: &[CoreIrValue]| {
        let ratio = lax::clamp(&f(0.0)?, &args[2], &f(1.0)?)?;
        let count = binomial_draws(&args[0], &args[1], &ratio, dt)?;
        Ok(vec![lax::sub(&args[1], &count)?, count])
    });
    for (key, ratio) in keys.into_iter().zip(ratios) {
        let mut out = draw.call_values(&[key, remainder, ratio])?;
        counts.push(out.pop().expect("count"));
        remainder = out.pop().expect("remainder");
    }
    lax::convert_element_type(&jnp::stack(&counts, shape.len() as isize)?, dtype)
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
    let mut out_shape = shape.to_vec();
    out_shape.push(d);
    let keys = jnp::unstack(&fry::split(key, &[2])?, 0)?;
    let parts = jnp::unstack(&fry::split(&keys[0], &[2])?, 0)?;
    let p = scalar_of_dtype(p, dtype)?;
    let inv = lax::div(&scalar_of_dtype(1.0, dtype)?, &p)?;
    let gamma = gamma(&parts[0], &inv, &out_shape, dtype)?;
    let signs = rademacher(&parts[1], &out_shape, dtype)?;
    let g = lax::mul(&signs, &lax::pow(&gamma, &inv)?)?;
    let e = exponential(&keys[1], shape, dtype)?;
    let powers = lax::pow(&lax::abs(&g)?, &p)?;
    let total = crate::_src::numpy::reductions::sum(&powers, Some(&[-1]), false)?;
    let denom = lax::pow(&lax::add(&total, &e)?, &inv)?;
    lax::div(&g, &jnp::expand_dims(&denom, -1)?)
}

use super::super::prng::PrngKey;

pub(crate) fn key_array(key: PrngKey) -> crate::Array {
    crate::Array::from_host(ndarray::ArrayView1::from(&key.0[..]).into_dyn()).expect("PRNG key")
}

/// Generates `n` uniform `f64` samples in `[minval, maxval)`.
pub fn uniform_f64(key: PrngKey, n: usize, minval: f64, maxval: f64) -> Vec<f64> {
    crate::random::uniform(&key_array(key), minval, maxval, &[n], DType::Float64)
        .to_host::<f64>()
        .expect("uniform samples")
        .into_iter()
        .collect()
}

/// Generates `n` Bernoulli booleans with probability `p`.
pub fn bernoulli_f64(key: PrngKey, n: usize, p: f64) -> Vec<bool> {
    crate::random::bernoulli(&key_array(key), p, &[n], DType::Float64)
        .to_host::<bool>()
        .expect("bernoulli samples")
        .into_iter()
        .collect()
}
