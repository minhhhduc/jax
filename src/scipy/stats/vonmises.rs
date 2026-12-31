//! `jax._src.scipy.stats.vonmises` (density).
//!
//! The source calls `lax.bessel_i0e`; at this layer the translated reference
//! kernel from `jax.scipy.special` is the same exponentially scaled Bessel
//! function.

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

super::wrap_stats_ops! {
    /// `vonmises.logpdf`.
    logpdf => logpdf_core(x: X, kappa: K),
    /// `vonmises.pdf`.
    pdf => pdf_core(x: X, kappa: K),
}

fn logpdf_core(x: &CoreIrValue, kappa: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, kappa])?;
    let x = &promoted[0];
    let kappa = &promoted[1];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let zero = typed_scalar(0.0, dtype)?;
    let valid = jnp::greater_equal(kappa, &zero)?;
    let linear = jnp::multiply(kappa, &jnp::subtract(&jnp::cos(x)?, &jnp::sign(kappa)?)?)?;
    let normalizer = jnp::add(
        &typed_scalar(std::f64::consts::TAU.ln(), dtype)?,
        &jnp::log(&special::bessel_i0e(kappa)?)?,
    )?;
    let log_probs = jnp::subtract(&linear, &normalizer)?;
    jnp::where_(&valid, &log_probs, &typed_scalar(f64::NAN, dtype)?)
}

fn pdf_core(x: &CoreIrValue, kappa: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, kappa)?)
}
