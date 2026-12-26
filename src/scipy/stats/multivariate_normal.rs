//! Port of `jax/_src/scipy/stats/multivariate_normal.py`.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    broadcast_shapes, num_to_f64, nums_to_storage, storage_to_nums, HostArray, HostScalar, Num,
};
use crate::_src::scipy::stats::promote_args_inexact;
use crate::numpy::lax_numpy as jnp;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn to_f64_vec(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn typed(value: f32, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let scalar = HostArray::scalar(HostScalar::F32(value))
        .map_err(|error| value_error(error.to_string()))?;
    jnp::astype(&(Arc::new(scalar) as CoreIrValue), dtype)
}

fn array_output(values: Vec<f64>, shape: &[usize], dtype: DType) -> CoreIrValue {
    let out_dtype = if matches!(dtype, DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    Arc::new(
        HostArray::from_storage(
            shape.to_vec(),
            nums_to_storage(
                &values.into_iter().map(Num::F).collect::<Vec<_>>(),
                out_dtype,
            ),
        )
        .expect("scalar shape matches buffer"),
    ) as CoreIrValue
}

super::wrap_stats_ops! {
    /// `jax.scipy.stats.multivariate_normal.logpdf`.
    logpdf => logpdf_core(x: X, mean: M, cov: C; allow_singular: bool),
    /// `jax.scipy.stats.multivariate_normal.pdf`.
    pdf => pdf_core(x: X, mean: M, cov: C),
}

fn logpdf_core(
    x: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
    allow_singular: bool,
) -> Result<CoreIrValue, CoreIrError> {
    if allow_singular {
        return Err(not_implemented(
            "allow_singular argument of multivariate_normal.logpdf",
        ));
    }
    let promoted = promote_args_inexact(&[x, mean, cov])?;
    let x = &promoted[0];
    let mean = &promoted[1];
    let cov = &promoted[2];
    let dtype = host(x)?.dtype();
    let half = typed(0.5, dtype)?;
    let log_two_pi = typed((2.0 * PI).ln() as f32, dtype)?;
    let mean_shape = host(mean)?.shape().to_vec();

    if mean_shape.is_empty() {
        let diff = crate::numpy::lax_numpy::subtract(x, mean)?;
        let quadratic =
            crate::numpy::lax_numpy::divide(&crate::numpy::lax_numpy::square(&diff)?, cov)?;
        let log_norm =
            crate::numpy::lax_numpy::add(&log_two_pi, &crate::numpy::lax_numpy::log(cov)?)?;
        return crate::numpy::lax_numpy::negative(&crate::numpy::lax_numpy::multiply(
            &half,
            &crate::numpy::lax_numpy::add(&quadratic, &log_norm)?,
        )?);
    }

    let n = *mean_shape.last().unwrap();
    let diff = crate::numpy::lax_numpy::subtract(x, mean)?;
    let diff_h = host(&diff)?;
    let diff_shape = diff_h.shape().to_vec();
    if diff_shape.last().copied() != Some(n) {
        return Err(value_error(
            "multivariate_normal.logpdf got incompatible shapes",
        ));
    }

    if host(cov)?.shape().is_empty() {
        let last_axis = [diff_shape.len() as isize - 1];
        let quadratic = crate::numpy::lax_numpy::divide(
            &crate::numpy::lax_numpy::sum(
                &crate::numpy::lax_numpy::square(&diff)?,
                Some(&last_axis),
                false,
            )?,
            cov,
        )?;
        let log_norm = crate::numpy::lax_numpy::multiply(
            &typed((n as f32) * 0.5, dtype)?,
            &crate::numpy::lax_numpy::add(&log_two_pi, &crate::numpy::lax_numpy::log(cov)?)?,
        )?;
        return crate::numpy::lax_numpy::negative(&crate::numpy::lax_numpy::add(
            &crate::numpy::lax_numpy::multiply(&half, &quadratic)?,
            &log_norm,
        )?);
    }

    let cov_h = host(cov)?;
    if cov_h.shape().len() < 2 || cov_h.shape()[cov_h.shape().len() - 2..] != [n, n] {
        return Err(value_error(
            "multivariate_normal.logpdf got incompatible shapes",
        ));
    }
    let diff_batch = &diff_shape[..diff_shape.len() - 1];
    let cov_batch = &cov_h.shape()[..cov_h.shape().len() - 2];
    let output_shape =
        broadcast_shapes(diff_batch, cov_batch).map_err(|error| value_error(error.to_string()))?;
    let mut diff_target = output_shape.clone();
    diff_target.push(n);
    let mut cov_target = output_shape.clone();
    cov_target.extend([n, n]);
    let diff_h = diff_h
        .broadcast_to(&diff_target)
        .map_err(|error| value_error(error.to_string()))?;
    let cov_h = cov_h
        .broadcast_to(&cov_target)
        .map_err(|error| value_error(error.to_string()))?;
    let diff_values = to_f64_vec(&diff_h);
    let cov_values = to_f64_vec(&cov_h);
    let batch_size = output_shape.iter().product::<usize>().max(1);
    let mut outputs = Vec::with_capacity(batch_size);
    use faer::linalg::solvers::Solve;
    for batch in 0..batch_size {
        let cov_mat = faer::Mat::from_fn(n, n, |row, column| {
            cov_values[batch * n * n + row * n + column]
        });
        let chol = cov_mat
            .llt(faer::Side::Lower)
            .map_err(|_| value_error("covariance matrix must be positive definite"))?;
        let l = chol.L();
        let rhs = faer::Mat::from_fn(n, 1, |row, _| diff_values[batch * n + row]);
        let solved = chol.solve(&rhs);
        let quadratic: f64 = (0..n)
            .map(|index| diff_values[batch * n + index] * solved[(index, 0)])
            .sum();
        let log_det_half: f64 = (0..n).map(|index| l[(index, index)].ln()).sum();
        outputs.push(-0.5 * quadratic - (n as f64) * 0.5 * (2.0 * PI).ln() - log_det_half);
    }
    Ok(array_output(outputs, &output_shape, dtype))
}

fn pdf_core(
    x: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, mean, cov, false)?)
}
