//! `jax._src.scipy.stats.dirichlet` (logpdf and pdf).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::scipy::stats::promote_args_inexact;
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

fn scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(
        Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(value)).map_err(|error| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                error.to_string(),
            ))
        })?) as CoreIrValue,
    )
}

fn typed(value: f32, dtype: crate::_src::dtypes::DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::numpy::lax_numpy::value_dtype(x)?)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `dirichlet.logpdf`.
    logpdf => logpdf_core(x: X, alpha: A),
    /// `dirichlet.pdf`.
    pdf => pdf_core(x: X, alpha: A),
}

fn logpdf_core(x: &CoreIrValue, alpha: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, alpha])?;
    let x = &promoted[0];
    let alpha = &promoted[1];
    let dtype = dtype_of(x)?;
    let one = typed(1.0, dtype)?;
    let x_shape = crate::_src::lax::eval::host_shape(x)?;
    let alpha_shape = crate::_src::lax::eval::host_shape(alpha)?;
    if x_shape.is_empty() || alpha_shape.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "dirichlet logpdf requires a category axis",
        )));
    }
    // The source allows omitting the final simplex component.
    let mut x = Arc::clone(x);
    if x_shape[0] + 1 == alpha_shape[0] {
        let remainder = jnp::subtract(&one, &jnp::sum(&x, Some(&[0]), true)?)?;
        x = jnp::concatenate(&[Arc::clone(&x), remainder], 0)?;
    }
    let x_sum = jnp::sum(&x, Some(&[0]), false)?;
    let normalize_term = jnp::subtract(
        &jnp::sum(&special::gammaln(alpha)?, None, false)?,
        &special::gammaln(&jnp::sum(alpha, None, false)?)?,
    )?;
    let alpha = if alpha_shape.len() == 1 && x_shape.len() > 1 {
        let mut target = alpha_shape.clone();
        target.extend(std::iter::repeat_n(1, x_shape.len() - 1));
        crate::_src::lax::lax::broadcast_in_dim(
            alpha,
            &target,
            &(0..alpha_shape.len()).collect::<Vec<_>>(),
        )?
    } else {
        Arc::clone(alpha)
    };
    let linear = jnp::sum(
        &special::xlogy(&jnp::subtract(&alpha, &one)?, &x)?,
        Some(&[0]),
        false,
    )?;
    let log_probs = jnp::subtract(&linear, &normalize_term)?;

    let positive = jnp::all(&jnp::greater(&x, &typed(0.0, dtype)?)?, Some(&[0]), false)?;
    let close_to_one = jnp::less(
        &jnp::abs(&jnp::subtract(&x_sum, &one)?)?,
        &typed(1e-6, dtype)?,
    )?;
    let simplex = jnp::logical_and(&positive, &close_to_one)?;
    jnp::where_(&simplex, &log_probs, &typed(f32::NEG_INFINITY, dtype)?)
}

fn pdf_core(x: &CoreIrValue, alpha: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, alpha)?)
}
