//! `jax._src.scipy.stats.poisson` (logpmf, pmf, cdf, entropy).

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

crate::scipy::stats::wrap_stats_ops! {
    /// `poisson.logpmf`.
    ///
    /// The source's integrality test uses `round(x) != x`; here `floor(x) == x`
    /// is the equivalent support predicate for the same values.
    logpmf => logpmf_core(k: K, mu: M, loc: L),
    /// `poisson.pmf`.
    pmf => pmf_core(k: K, mu: M, loc: L),
    /// `poisson.cdf`.
    cdf => cdf_core(k: K, mu: M, loc: L),
    /// `poisson.entropy`, with the source's small/medium/large regimes.
    entropy => entropy_core(mu: M, loc: L),
}

fn logpmf_core(
    k: &CoreIrValue,
    mu: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, mu, loc])?;
    let k = &promoted[0];
    let mu = &promoted[1];
    let loc = &promoted[2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(k)?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let x = jnp::subtract(k, loc)?;
    let log_probs = jnp::subtract(
        &jnp::subtract(
            &special::xlogy(&x, mu)?,
            &special::gammaln(&jnp::add(&x, &one)?)?,
        )?,
        mu,
    )?;
    let integral = jnp::equal(&jnp::floor(&x)?, &x)?;
    let in_support = jnp::logical_and(&jnp::greater_equal(&x, &zero)?, &integral)?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&in_support, &log_probs, &neg_inf)
}

fn pmf_core(
    k: &CoreIrValue,
    mu: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, mu, loc)?)
}

fn cdf_core(
    k: &CoreIrValue,
    mu: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[k, mu, loc])?;
    let k = &promoted[0];
    let mu = &promoted[1];
    let loc = &promoted[2];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(k)?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let x = jnp::subtract(k, loc)?;
    let shape = jnp::floor(&jnp::add(&one, &x)?)?;
    let p = special::gammaincc(&shape, mu)?;
    jnp::where_(&jnp::less(&x, &zero)?, &zero, &p)
}

fn entropy_sum(
    mu: &CoreIrValue,
    max_k: usize,
    upper: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(mu)?;
    let k = crate::_src::lax::lax::iota(crate::_src::dtypes::DType::Int32, &[max_k], 0)?;
    let k = jnp::astype(&jnp::reshape(&k, &[max_k as isize, 1])?, dtype)?;
    let log_probs = logpmf(&k, mu, &typed(0.0, dtype)?)?;
    let terms = jnp::negative(&jnp::multiply(&jnp::exp(&log_probs)?, &log_probs)?)?;
    let upper_shape = jnp::shape(upper)?;
    let upper_cols: isize = upper_shape.iter().product::<usize>() as isize;
    let upper_2d = jnp::reshape(upper, &[1, upper_cols])?;
    let mask = jnp::less(&k, &upper_2d)?;
    let zeros = jnp::broadcast_to(&typed(0.0, dtype)?, &jnp::shape(&terms)?)?;
    let terms = jnp::where_(&mask, &terms, &zeros)?;
    crate::_src::numpy::reductions::sum(&terms, Some(&[0]), false)
}

fn entropy_core(mu: &CoreIrValue, loc: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[mu, loc])?;
    let mu = &promoted[0];
    let loc = &promoted[1];
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(mu)?;
    let mu_shape = jnp::shape(mu)?;
    let loc_shape = jnp::shape(loc)?;
    let result_shape = jnp::broadcast_shapes(&[&mu_shape, &loc_shape])?;
    let mu_flat = jnp::ravel(mu)?;
    let flat_shape = jnp::shape(&mu_flat)?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let ten = typed(10.0, dtype)?;
    let hundred = typed(100.0, dtype)?;
    let twenty = typed(20.0, dtype)?;

    let zero_result = jnp::broadcast_to(&zero, &flat_shape)?;
    let is_zero = jnp::equal(&mu_flat, &zero)?;
    let small_mu = jnp::where_(
        &jnp::logical_or(&is_zero, &jnp::greater_equal(&mu_flat, &ten)?)?,
        &one,
        &mu_flat,
    )?;
    let medium_mu = jnp::where_(
        &jnp::logical_or(
            &jnp::less(&mu_flat, &ten)?,
            &jnp::greater_equal(&mu_flat, &hundred)?,
        )?,
        &ten,
        &mu_flat,
    )?;
    let large_mu = jnp::where_(&jnp::less(&mu_flat, &hundred)?, &hundred, &mu_flat)?;

    let small_upper = jnp::ceil(&jnp::add(&small_mu, &twenty)?)?;
    let small = entropy_sum(&small_mu, 35, &small_upper)?;
    let medium_upper = jnp::ceil(&jnp::add(
        &jnp::add(&medium_mu, &jnp::multiply(&ten, &jnp::sqrt(&medium_mu)?)?)?,
        &twenty,
    )?)?;
    let medium = entropy_sum(&medium_mu, 250, &medium_upper)?;
    let two_pi_e = typed(
        (2.0 * std::f64::consts::PI * std::f64::consts::E) as f32,
        dtype,
    )?;
    let large = jnp::subtract(
        &jnp::multiply(
            &typed(0.5, dtype)?,
            &jnp::log(&jnp::multiply(&two_pi_e, &large_mu)?)?,
        )?,
        &jnp::divide(&one, &jnp::multiply(&typed(12.0, dtype)?, &large_mu)?)?,
    )?;
    let result = jnp::where_(
        &is_zero,
        &zero_result,
        &jnp::where_(
            &jnp::less(&mu_flat, &ten)?,
            &small,
            &jnp::where_(&jnp::less(&mu_flat, &hundred)?, &medium, &large)?,
        )?,
    )?;
    let result = jnp::reshape(
        &result,
        &mu_shape.iter().map(|&dim| dim as isize).collect::<Vec<_>>(),
    )?;
    jnp::broadcast_to(&result, &result_shape)
}
