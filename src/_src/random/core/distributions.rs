use super::*;

/// `random.gamma`.
pub fn gamma(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let samples = gamma_samples(key, alpha, shape, dtype, false)?;
    reshape(float_array(samples, dtype), shape)
}

/// `random.loggamma`.
pub fn loggamma(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let samples = gamma_samples(key, alpha, shape, dtype, true)?;
    reshape(float_array(samples, dtype), shape)
}

/// `random.chisquare` (`method="exact"`): `2 * gamma(df / 2)`.
pub fn chisquare(
    key: &CoreIrValue,
    df: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let half = std::sync::Arc::new(float_array(vec![df / 2.0], dtype)) as CoreIrValue;
    let samples = gamma(key, &half, shape, dtype)?;
    let values = match host(&samples).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => values.iter().map(|&value| 2.0 * value as f64).collect(),
        Ok(NdArrayStorage::F64(values)) => values.iter().map(|&value| 2.0 * value).collect(),
        other => panic!("gamma returned unexpected storage {other:?}"),
    };
    reshape(float_array(values, dtype), shape)
}

/// `random.t`: `normal * sqrt((df / 2) / gamma(df / 2))`.
pub fn t(
    key: &CoreIrValue,
    df: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("t", dtype)?;
    let values = fry::check_key(key)?;
    let (key_n, key_g) = split_pair([values[0], values[1]]);
    let normals = normal(&key_value(key_n), shape, dtype)?;
    let half = std::sync::Arc::new(float_array(vec![df / 2.0], dtype)) as CoreIrValue;
    let gammas = gamma(&key_value(key_g), &half, shape, dtype)?;
    let normals = match host(&normals).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("normal returned unexpected storage {other:?}"),
    };
    let gammas = match host(&gammas).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("gamma returned unexpected storage {other:?}"),
    };
    let half_df = df / 2.0;
    let samples = normals
        .iter()
        .zip(gammas.iter())
        .map(|(&normal, &gamma)| normal * (half_df / gamma).sqrt())
        .collect();
    reshape(float_array(samples, dtype), shape)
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
    let values = fry::check_key(key)?;
    let (key_a, key_b) = split_pair([values[0], values[1]]);
    let a_array = std::sync::Arc::new(float_array(vec![a], dtype)) as CoreIrValue;
    let b_array = std::sync::Arc::new(float_array(vec![b], dtype)) as CoreIrValue;
    let log_a = loggamma(&key_value(key_a), &a_array, shape, dtype)?;
    let log_b = loggamma(&key_value(key_b), &b_array, shape, dtype)?;
    let log_a = match host(&log_a).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("loggamma returned unexpected storage {other:?}"),
    };
    let log_b = match host(&log_b).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("loggamma returned unexpected storage {other:?}"),
    };
    let samples = log_a
        .iter()
        .zip(log_b.iter())
        .map(|(&left, &right)| {
            let max = left.max(right);
            let scaled_left = (left - max).exp();
            let scaled_right = (right - max).exp();
            scaled_left / (scaled_left + scaled_right)
        })
        .collect();
    reshape(float_array(samples, dtype), shape)
}

/// `random.dirichlet`: softmax over the log-gamma draws of the trailing axis.
pub fn dirichlet(
    key: &CoreIrValue,
    alpha: &CoreIrValue,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    check_float("dirichlet", dtype)?;
    let alpha_shape = host(alpha)?.shape().to_vec();
    if alpha_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "dirichlet requires alpha.ndim >= 1",
        )));
    }
    let last = *alpha_shape.last().expect("non-empty alpha shape");
    let mut out_shape = shape.to_vec();
    out_shape.push(last);
    let samples = loggamma(key, alpha, &out_shape, dtype)?;
    let values = match host(&samples).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::F32(values)) => {
            values.iter().map(|&value| value as f64).collect::<Vec<_>>()
        }
        Ok(NdArrayStorage::F64(values)) => values.clone(),
        other => panic!("loggamma returned unexpected storage {other:?}"),
    };
    // Softmax along the last axis.
    let mut normalized = Vec::with_capacity(values.len());
    for chunk in values.chunks(last) {
        let max = chunk.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponentials: Vec<f64> = chunk.iter().map(|&value| (value - max).exp()).collect();
        let total: f64 = exponentials.iter().sum();
        normalized.extend(exponentials.into_iter().map(|value| value / total));
    }
    reshape(float_array(normalized, dtype), &out_shape)
}

fn lgamma_f32(value: f32) -> f64 {
    let array = NdArrayValue::from_vec_f32(vec![value]);
    let result = crate::_src::lax_reference::lgamma(&array).expect("lgamma");
    match result.storage() {
        NdArrayStorage::F32(values) => values[0] as f64,
        other => panic!("lgamma returned unexpected storage {other:?}"),
    }
}

/// `_poisson_knuth`: Knuth's product-of-uniforms algorithm.
fn poisson_knuth(key: [u32; 2], lam: f64, dtype: DType) -> i64 {
    let max_iters = match dtype {
        DType::Int32 => i32::MAX as i64,
        DType::Int64 => i64::MAX,
        DType::Int8 => i8::MAX as i64,
        DType::Int16 => i16::MAX as i64,
        _ => i32::MAX as i64,
    };
    let mut rng = key;
    let mut log_prod = 0.0f64;
    let mut k: i64 = 0;
    let mut iteration: i64 = 0;
    while log_prod > -lam && iteration < max_iters {
        let (next_rng, subkey) = split_pair(rng);
        rng = next_rng;
        if log_prod > -lam {
            k += 1;
        }
        let u = uniform_scalar(subkey, DType::Float32);
        log_prod += u.ln();
        iteration += 1;
    }
    k - 1
}

/// `_poisson_rejection`: Hormann's transformed rejection.
fn poisson_rejection(key: [u32; 2], lam: f64, dtype: DType) -> i64 {
    let log_lam = lam.ln();
    let b = 0.931 + 2.53 * lam.sqrt();
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    let max_iters = match dtype {
        DType::Int32 => i32::MAX as i64,
        DType::Int64 => i64::MAX,
        DType::Int8 => i8::MAX as i64,
        DType::Int16 => i16::MAX as i64,
        _ => i32::MAX as i64,
    };
    let mut key = key;
    let mut iteration = 0i64;
    loop {
        if iteration >= max_iters {
            return -1;
        }
        let (next_key, subkey_0, subkey_1) = split_triple(key);
        key = next_key;
        let u = uniform_scalar(subkey_0, DType::Float32) - 0.5;
        let v = uniform_scalar(subkey_1, DType::Float32);
        let u_shifted = 0.5 - u.abs();
        let k = ((2.0 * a / u_shifted + b) * u + lam + 0.43).floor();
        let s = (v * inv_alpha / (a / (u_shifted * u_shifted) + b)).ln();
        let t = -lam + k * log_lam - lgamma_f32((k + 1.0) as f32);
        let accept1 = u_shifted >= 0.07 && v <= v_r;
        let reject = k < 0.0 || (u_shifted < 0.013 && v > u_shifted);
        let accept = accept1 || (!reject && s <= t);
        iteration += 1;
        if accept {
            return k as i64;
        }
    }
}

/// `random.poisson` (`method="exact"`): Knuth for `lam < 10`, Hormann
/// rejection above it, and zero for `lam == 0`.
pub fn poisson(
    key: &CoreIrValue,
    lam: f64,
    shape: &[usize],
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let bits = dtype_bits(dtype).ok_or_else(|| {
        type_error(format!(
            "random_poisson requires an integer dtype, got {dtype}"
        ))
    })?;
    if !bits.1 {
        return Err(type_error(format!(
            "random_poisson requires an integer dtype, got {dtype}"
        )));
    }
    // `_poisson` converts `lam` to float32.
    let lam = lam as f32 as f64;
    let size: usize = shape.iter().product();
    let keys = crate::random::split(key, &[size])?;
    let key_values = fry::check_key(&keys)?;
    let mut samples = Vec::with_capacity(size);
    for index in 0..size {
        let sample_key = [key_values[2 * index], key_values[2 * index + 1]];
        let value = if lam == 0.0 {
            0
        } else if !lam.is_finite() || lam < 10.0 {
            poisson_knuth(sample_key, lam, dtype)
        } else {
            poisson_rejection(sample_key, lam, dtype)
        };
        samples.push(value);
    }
    let array = match dtype {
        DType::Int8 => NdArrayValue::from_vec_i8(samples.iter().map(|&v| v as i8).collect()),
        DType::Int16 => NdArrayValue::from_vec_i16(samples.iter().map(|&v| v as i16).collect()),
        DType::Int32 => NdArrayValue::from_vec_i32(samples.iter().map(|&v| v as i32).collect()),
        _ => NdArrayValue::from_vec_i64(samples),
    };
    reshape(array, shape)
}

/// `_shuffle`: repeated random-key stable sorts along `axis`, with
/// tjablin@'s round count.
pub fn shuffle(
    key: &CoreIrValue,
    x: &CoreIrValue,
    axis: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?.clone();
    let shape = array.shape().to_vec();
    let size = array.size();
    let axis_len = shape[axis];
    let rest: usize = size.checked_div(axis_len).unwrap_or(0);
    let keys = fry::check_key(key)?;
    let mut key = [keys[0], keys[1]];

    // Move `axis` to the front and collapse the remaining axes so each
    // "column" is an independent slice along `axis`.
    let mut order: Vec<usize> = vec![axis];
    order.extend((0..shape.len()).filter(|&dim| dim != axis));
    let mut inverse = vec![0usize; shape.len()];
    for (position, &dim) in order.iter().enumerate() {
        inverse[dim] = position;
    }
    let mut front = array
        .transpose(Some(&order))
        .map_err(|error| value_error(error.to_string()))?
        .reshape(&[axis_len as isize, rest as isize])
        .map_err(|error| value_error(error.to_string()))?;

    let exponent = 3.0;
    let uint32max = u32::MAX as f64;
    let num_rounds = ((exponent * (size.max(1) as f64).ln()) / uint32max.ln())
        .ceil()
        .max(0.0) as usize;
    for _ in 0..num_rounds {
        let (next_key, subkey) = split_pair(key);
        key = next_key;
        let bits = fry::random_bits(&key_value(subkey), 32, &[axis_len, rest])?;
        let sort_keys = match host(&bits).map(|host| host.storage().clone()) {
            Ok(NdArrayStorage::U32(values)) => values,
            other => panic!("random_bits returned unexpected storage {other:?}"),
        };
        let mut columns = Vec::with_capacity(rest);
        for column_index in 0..rest {
            let column = front
                .take(&[column_index as i64], 1)
                .map_err(|error| value_error(error.to_string()))?;
            let mut indices: Vec<usize> = (0..axis_len).collect();
            indices.sort_by_key(|&position| sort_keys[position * rest + column_index]);
            let indices: Vec<i64> = indices.into_iter().map(|index| index as i64).collect();
            columns.push(
                column
                    .take(&indices, 0)
                    .map_err(|error| value_error(error.to_string()))?,
            );
        }
        front =
            NdArrayValue::concatenate(&columns, 1).map_err(|error| value_error(error.to_string()))?;
    }

    let mut restored_shape = vec![axis_len];
    restored_shape.extend(
        shape
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != axis)
            .map(|(_, &dim)| dim),
    );
    let restored = front
        .reshape(
            &restored_shape
                .iter()
                .map(|&dim| dim as isize)
                .collect::<Vec<_>>(),
        )
        .map_err(|error| value_error(error.to_string()))?
        .transpose(Some(&inverse))
        .map_err(|error| value_error(error.to_string()))?;
    Ok(Arc::new(restored) as CoreIrValue)
}

/// `random.permutation`.
pub fn permutation(
    key: &CoreIrValue,
    x: &CoreIrValue,
    axis: usize,
    independent: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host(x)?;
    let ndim = array.shape().len();
    if axis >= ndim {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        )));
    }
    if independent || ndim == 1 {
        return shuffle(key, x, axis);
    }
    let length = array.shape()[axis];
    let arange: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(
        (0..length).map(|index| index as i32).collect(),
    ));
    let shuffled = shuffle(key, &arange, 0)?;
    let indices: Vec<i64> = match host(&shuffled).map(|host| host.storage().clone()) {
        Ok(NdArrayStorage::I32(values)) => values.iter().map(|&value| value as i64).collect(),
        other => panic!("arange shuffle returned unexpected storage {other:?}"),
    };
    let result = array
        .take(&indices, axis)
        .map_err(|error| value_error(error.to_string()))?;
    Ok(Arc::new(result) as CoreIrValue)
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
    let dtype = jax_numpy_int();
    let n_draws: usize = shape.iter().product();
    if n_draws == 0 {
        if let Some(pop) = population {
            let pop_h = host(pop)?;
            let mut out_shape = shape.to_vec();
            if !pop_h.shape().is_empty() {
                out_shape.extend_from_slice(&pop_h.shape()[1..]);
            }
            let empty_storage = crate::_src::ndarray_host::nums_to_storage(&[], pop_h.dtype());
            let arr = NdArrayValue::from_storage(out_shape, empty_storage)
                .map_err(|error| value_error(error.to_string()))?;
            return Ok(Arc::new(arr) as CoreIrValue);
        }
        return reshape(NdArrayValue::from_vec_i32(Vec::new()), shape);
    }
    if n_inputs == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "a must be greater than 0 unless no samples are taken",
        )));
    }
    if !replace && n_draws > n_inputs {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Cannot take a larger sample (size {n_draws}) than population (size {n_inputs}) \
                 when 'replace=False'"
            ),
        )));
    }

    let indices: Vec<i64> = match p {
        None => {
            if replace {
                let drawn = randint(key, 0, n_inputs as i64, shape, dtype)?;
                i32_data(host(&drawn)?)
            } else {
                let arange: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(
                    (0..n_inputs).map(|index| index as i32).collect(),
                ));
                let permuted = permutation(key, &arange, 0, false)?;
                i32_data(host(&permuted)?)[..n_draws].to_vec()
            }
        }
        Some(probabilities) => {
            if probabilities.len() != n_inputs {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "p must be None or a 1D vector with the same size as a.shape[axis]. \
                         p has shape ({},) and a.shape[axis] is {n_inputs}.",
                        probabilities.len()
                    ),
                )));
            }
            if replace {
                let mut cumulative = Vec::with_capacity(n_inputs);
                let mut total = 0.0;
                for &probability in probabilities {
                    total += probability;
                    cumulative.push(total);
                }
                let uniforms = uniform_values(key, 0.0, 1.0, shape, DType::Float64)?;
                uniforms
                    .into_iter()
                    .map(|value| {
                        let target = total * (1.0 - value);
                        // `jnp.searchsorted` default side is "left".
                        cumulative.partition_point(|&entry| entry < target) as i64
                    })
                    .collect()
            } else {
                let g = gumbel(key, &[n_inputs], DType::Float64, mode)?;
                let gumbel_values = f64_values_of(&g);
                let mut scores: Vec<(f64, usize)> = gumbel_values
                    .iter()
                    .zip(probabilities.iter())
                    .enumerate()
                    .map(|(index, (&gumbel, &probability))| (gumbel + probability.ln(), index))
                    .collect();
                scores.sort_by(|left, right| {
                    right
                        .0
                        .partial_cmp(&left.0)
                        .expect("gumbel scores are finite")
                });
                scores[..n_draws]
                    .iter()
                    .map(|&(_, index)| index as i64)
                    .collect()
            }
        }
    };

    match population {
        None => reshape(
            NdArrayValue::from_vec_i32(indices.iter().map(|&index| index as i32).collect()),
            shape,
        ),
        Some(population) => {
            let population_host = host(population)?;
            let mut out_shape = shape.to_vec();
            out_shape.extend_from_slice(&population_host.shape()[1..]);
            let taken = population_host
                .take(&indices, 0)
                .map_err(|error| value_error(error.to_string()))?;
            reshape(taken, &out_shape)
        }
    }
}

fn jax_numpy_int() -> DType {
    DType::Int32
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

fn cholesky(matrix: &[f64], n: usize) -> Vec<f64> {
    let mut lower = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..=row {
            let mut sum = matrix[row * n + column];
            for k in 0..column {
                sum -= lower[row * n + k] * lower[column * n + k];
            }
            if row == column {
                lower[row * n + column] = sum.max(0.0).sqrt();
            } else {
                let pivot = lower[column * n + column];
                lower[row * n + column] = if pivot == 0.0 { 0.0 } else { sum / pivot };
            }
        }
    }
    lower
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
    let mean_host = host(mean)?;
    let cov_host = host(cov)?;
    let mean_shape = mean_host.shape().to_vec();
    let cov_shape = cov_host.shape().to_vec();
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
                 cov.shape == {cov_shape:?}."
            ),
        )));
    }
    let mean_batch: Vec<usize> = mean_shape[..mean_shape.len() - 1].to_vec();
    let cov_batch: Vec<usize> = cov_shape[..cov_shape.len() - 2].to_vec();
    let batch_shape = match shape {
        Some(shape) => shape.to_vec(),
        None => crate::_src::ndarray_host::broadcast_shapes(&mean_batch, &cov_batch)
            .map_err(|error| value_error(error.to_string()))?,
    };
    // `_check_shape` requires the requested shape to broadcast with the
    // parameter batch shapes, not to equal them.
    let parameter_batch = crate::_src::ndarray_host::broadcast_shapes(&mean_batch, &cov_batch)
        .map_err(|error| value_error(error.to_string()))?;
    let combined = crate::_src::ndarray_host::broadcast_shapes(&batch_shape, &parameter_batch)
        .map_err(|error| value_error(error.to_string()))?;
    if combined != batch_shape {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "normal got parameter shape {parameter_batch:?}, but requested shape \
                 {batch_shape:?}"
            ),
        )));
    }

    let batch: usize = batch_shape.iter().product();
    let mean_values = f64_values_of(mean);
    let cov_values = f64_values_of(cov);
    let mean_count = mean_values.len() / n;
    let cov_count = cov_values.len() / (n * n);

    let mut out_shape = batch_shape.clone();
    out_shape.push(n);
    let normals = normal(key, &out_shape, dtype)?;
    let normal_values = f64_values_of(&normals);

    let _ = (mean_count, cov_count);
    let mut samples = Vec::with_capacity(batch * n);
    for index in 0..batch {
        let mean_index = broadcast_index(index, &batch_shape, &mean_batch);
        let cov_index = broadcast_index(index, &batch_shape, &cov_batch);
        let mu = &mean_values[mean_index * n..mean_index * n + n];
        let matrix = &cov_values[cov_index * n * n..cov_index * n * n + n * n];
        let factor = match method {
            "svd" => {
                let (u, s, _) = crate::_src::linalg_adapter::thin_svd(matrix, n, n)
                    .expect("faer thin_svd converges");
                let mut f = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        f[r * n + c] = u[r * n + c] * s[c].max(0.0).sqrt();
                    }
                }
                f
            }
            "eigh" => {
                let (w, v) = crate::_src::linalg_adapter::self_adjoint_eigen(matrix, n)
                    .expect("faer self_adjoint_eigen converges");
                let mut f = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        f[r * n + c] = v[r * n + c] * w[c].max(0.0).sqrt();
                    }
                }
                f
            }
            _ => cholesky(matrix, n),
        };
        let z = &normal_values[index * n..index * n + n];
        for row in 0..n {
            let mut value = mu[row];
            let cols = if method == "cholesky" { row + 1 } else { n };
            for column in 0..cols {
                value += factor[row * n + column] * z[column];
            }
            samples.push(value);
        }
    }
    reshape(float_array(samples, dtype), &out_shape)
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
    check_float("orthogonal", dtype)?;
    let mut out_shape = shape.to_vec();
    out_shape.push(n);
    out_shape.push(n);
    let batch: usize = shape.iter().product();
    if batch == 0 || n == 0 {
        let _ = single_key(key)?;
        return reshape(float_array(Vec::new(), dtype), &out_shape);
    }
    let z = normal(key, &out_shape, dtype)?;
    let z_vals = f64_values_of(&z);
    let mut out = Vec::with_capacity(batch * n * n);
    for b in 0..batch {
        let base = b * n * n;
        let (q, r_diag) =
            crate::_src::linalg_adapter::qr_q_and_r_diag(&z_vals[base..base + n * n], n);
        let signs: Vec<f64> = r_diag
            .iter()
            .map(|&d| if d >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        for row in 0..n {
            for col in 0..n {
                out.push(q[row * n + col] * signs[col]);
            }
        }
    }
    reshape(float_array(out, dtype), &out_shape)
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
use super::super::threefry2x32::threefry_2x32;

/// Generates `n` uniform `f64` samples in `[minval, maxval)`.
pub fn uniform_f64(key: PrngKey, n: usize, minval: f64, maxval: f64) -> Vec<f64> {
    let scale = (maxval - minval) / (u32::MAX as f64 + 1.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let pair = threefry_2x32(key.0, [0, (i / 2) as u32]);
        let bits = pair[i % 2];
        out.push(minval + (bits as f64) * scale);
    }
    out
}

/// Generates `n` Bernoulli booleans with probability `p`.
pub fn bernoulli_f64(key: PrngKey, n: usize, p: f64) -> Vec<bool> {
    uniform_f64(key, n, 0.0, 1.0)
        .into_iter()
        .map(|u| u < p)
        .collect()
}
