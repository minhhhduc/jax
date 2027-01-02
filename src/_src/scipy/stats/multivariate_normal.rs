//! Port of `jax/_src/scipy/stats/multivariate_normal.py`.

use std::f64::consts::TAU;
use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

crate::scipy::stats::wrap_stats_ops! {
    /// `jax.scipy.stats.multivariate_normal.logpdf`.
    logpdf => logpdf_core(x: X, mean: M, cov: C; allow_singular: impl Into<Option<bool>>),
    /// `jax.scipy.stats.multivariate_normal.pdf`.
    pdf => pdf_core(x: X, mean: M, cov: C),
}

fn logpdf_core(
    x: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
    allow_singular: impl Into<Option<bool>>,
) -> Result<CoreIrValue, CoreIrError> {
    if allow_singular.into().is_some() {
        return Err(not_implemented(
            "allow_singular argument of multivariate_normal.logpdf",
        ));
    }
    let promoted = promote_args_inexact(&[x, mean, cov])?;
    let x = &promoted[0];
    let mean = &promoted[1];
    let cov = &promoted[2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let half = typed_scalar(0.5, dtype)?;
    let log_two_pi = typed_scalar(TAU.ln(), dtype)?;
    let mean_shape = jnp::shape(mean)?;
    let cov_shape = jnp::shape(cov)?;

    if mean_shape.is_empty() {
        let diff = jnp::subtract(x, mean)?;
        let quadratic = jnp::divide(&jnp::square(&diff)?, cov)?;
        let log_norm = jnp::add(&log_two_pi, &jnp::log(cov)?)?;
        return jnp::negative(&jnp::multiply(&half, &jnp::add(&quadratic, &log_norm)?)?);
    }

    let n = *mean_shape.last().unwrap();
    if cov_shape.is_empty() {
        let diff = jnp::subtract(x, mean)?;
        let diff_shape = jnp::shape(&diff)?;
        if diff_shape.last().copied() != Some(n) {
            return Err(value_error(
                "multivariate_normal.logpdf got incompatible shapes",
            ));
        }
        let quadratic = jnp::divide(
            &jnp::sum(&jnp::square(&diff)?, Some(&[-1]), false)?,
            cov,
        )?;
        let log_norm = jnp::multiply(
            &typed_scalar((n as f64) * 0.5, dtype)?,
            &jnp::add(&log_two_pi, &jnp::log(cov)?)?,
        )?;
        return jnp::negative(&jnp::add(&jnp::multiply(&half, &quadratic)?, &log_norm)?);
    }

    if cov_shape.len() < 2 || cov_shape[cov_shape.len() - 2..] != [n, n] {
        return Err(value_error(
            "multivariate_normal.logpdf got incompatible shapes",
        ));
    }
    let diff = jnp::subtract(x, mean)?;
    let diff_shape = jnp::shape(&diff)?;
    if diff_shape.last().copied() != Some(n) {
        return Err(value_error(
            "multivariate_normal.logpdf got incompatible shapes",
        ));
    }

    // Source `jax/_src/scipy/stats/multivariate_normal.py:78-84`:
    // `L = lax.linalg.cholesky(cov)`
    // `y = solve(L, x - mean)` (`L y = diff`, equivalent to `y L^T = diff`)
    // `-0.5 * sum(y^2, -1) - (n/2) * log(2*pi) - sum(log(diag(L)), -1)`
    let l = crate::_src::lax::linalg::cholesky(cov, true)?;
    let diff_batch = &diff_shape[..diff_shape.len() - 1];
    let cov_batch = &cov_shape[..cov_shape.len() - 2];
    let batch_shape = jnp::broadcast_shapes(&[diff_batch, cov_batch])?;
    let mut l_target = batch_shape.clone();
    l_target.extend([n, n]);
    let mut diff_target = batch_shape;
    diff_target.push(n);
    let l_b = if cov_shape == l_target {
        Arc::clone(&l)
    } else {
        jnp::broadcast_to(&l, &l_target)?
    };
    let diff_b = if diff_shape == diff_target {
        diff
    } else {
        jnp::broadcast_to(&diff, &diff_target)?
    };
    let diff_col = jnp::expand_dims(&diff_b, -1)?;
    let y_col = crate::_src::lax::linalg::triangular_solve_full(
        &l_b, &diff_col, true, true, false, false, false,
    )?;
    let y_shape: Vec<isize> = diff_target.iter().map(|&d| d as isize).collect();
    let y = jnp::reshape(&y_col, &y_shape)?;
    let quadratic = jnp::sum(&jnp::square(&y)?, Some(&[-1]), false)?;
    let diag = crate::_src::numpy::linalg::diagonal(&l, 0)?;
    let log_det_half = jnp::sum(&jnp::log(&diag)?, Some(&[-1]), false)?;
    let const_term = jnp::multiply(&typed_scalar((n as f64) * 0.5, dtype)?, &log_two_pi)?;
    jnp::negative(&jnp::add(
        &jnp::add(&jnp::multiply(&half, &quadratic)?, &const_term)?,
        &log_det_half,
    )?)
}

fn pdf_core(
    x: &CoreIrValue,
    mean: &CoreIrValue,
    cov: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf_core(x, mean, cov, None)?)
}
