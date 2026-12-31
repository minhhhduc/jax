//! `jax._src.scipy.stats.wrapcauchy` (logpdf and pdf).

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    crate::_src::numpy::lax_numpy::value_dtype(x)
}

super::wrap_stats_ops! {
    /// `wrapcauchy.logpdf`.
    logpdf => logpdf_core(x: X, c: C),
    /// `wrapcauchy.pdf`.
    pdf => pdf_core(x: X, c: C),
}

fn logpdf_core(x: &CoreIrValue, c: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, c])?;
    let x = &promoted[0];
    let c = &promoted[1];
    let dtype = dtype_of(x)?;
    let zero = typed_scalar(0.0, dtype)?;
    let one = typed_scalar(1.0, dtype)?;
    let valid_c = jnp::logical_and(&jnp::greater(c, &zero)?, &jnp::less(c, &one)?)?;
    let valid_x = jnp::logical_and(
        &jnp::greater_equal(x, &zero)?,
        &jnp::less_equal(x, &typed_scalar(std::f64::consts::TAU, dtype)?)?,
    )?;
    let c_squared = jnp::multiply(c, c)?;
    let numerator = jnp::log(&jnp::subtract(&one, &c_squared)?)?;
    let denominator = jnp::log(&jnp::subtract(
        &jnp::add(&one, &c_squared)?,
        &jnp::multiply(&typed_scalar(2.0, dtype)?, &jnp::multiply(c, &jnp::cos(x)?)?)?,
    )?)?;
    let log_probs = jnp::subtract(
        &jnp::subtract(
            &numerator,
            &typed_scalar(std::f64::consts::TAU.ln(), dtype)?,
        )?,
        &denominator,
    )?;
    let in_domain = jnp::where_(&valid_x, &log_probs, &typed_scalar(f64::NEG_INFINITY, dtype)?)?;
    jnp::where_(&valid_c, &in_domain, &typed_scalar(f64::NAN, dtype)?)
}

fn pdf_core(x: &CoreIrValue, c: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, c)?)
}
