//! `jax._src.scipy.stats.bernoulli`.

use std::any::Any;
use std::sync::Arc;

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput, WeakScalar};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::lax::eval::value_as_ndarray_host;
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

fn source_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn promoted_dtype(values: &[&CoreIrValue]) -> Result<DType, CoreIrError> {
    let dtypes = values
        .iter()
        .map(|value| {
            if (&***value as &dyn Any).downcast_ref::<i64>().is_some() {
                Ok(DTypeInput::Weak(WeakScalar::Int))
            } else {
                Ok(DTypeInput::Array(ArrayDType::strong(
                    value_as_ndarray_host(value)?.dtype(),
                )))
            }
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let config = dtype_config();
    let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &dtypes)
        .map_err(|error| type_error(error.to_string()))?;
    Ok(dtypes::canonicalize_dtype(
        &config,
        dtypes::to_inexact_dtype(dtype),
    ))
}

fn promote_args_inexact(
    _name: &str,
    values: &[&CoreIrValue],
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let dtype = promoted_dtype(values)?;
    values
        .iter()
        .map(|value| {
            if let Some(integer) = (&***value as &dyn Any).downcast_ref::<i64>() {
                let array = NdArrayValue::scalar(NdArrayScalar::I64(*integer))
                    .map_err(|error| source_error(error.to_string()))?
                    .cast(dtype)
                    .map_err(|error| source_error(error.to_string()))?;
                Ok(Arc::new(array) as CoreIrValue)
            } else {
                jnp::astype(value, dtype)
            }
        })
        .collect()
}

fn scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(Arc::new(
        NdArrayValue::scalar(NdArrayScalar::F32(value))
            .map_err(|error| source_error(error.to_string()))?,
    ) as CoreIrValue)
}

fn typed(value: f32, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

super::wrap_stats_ops! {
    /// `bernoulli.logpmf`.
    logpmf => logpmf_core(k: K, p: P, loc: L),
    /// `bernoulli.pmf`.
    pmf => pmf_core(k: K, p: P, loc: L),
    /// `bernoulli.cdf`.
    cdf => cdf_core(k: K, p: P),
    /// `bernoulli.ppf`.
    ppf => ppf_core(q: Q, p: P),
}

fn logpmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact("bernoulli.logpmf", &[k, p, loc])?;
    let dtype = promoted_dtype(&[&promoted[0], &promoted[1], &promoted[2]])?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let x = jnp::subtract(&promoted[0], &promoted[2])?;
    let log_probs = jnp::add(
        &special::xlogy(&x, &promoted[1])?,
        &special::xlog1py(&jnp::subtract(&one, &x)?, &jnp::negative(&promoted[1])?)?,
    )?;
    let condition = jnp::logical_or(
        &jnp::logical_or(&jnp::less(&x, &zero)?, &jnp::greater(&x, &one)?)?,
        &jnp::not_equal(&jnp::remainder(&x, &one)?, &zero)?,
    )?;
    let neg_inf = typed(f32::NEG_INFINITY, dtype)?;
    jnp::where_(&condition, &neg_inf, &log_probs)
}

fn pmf_core(
    k: &CoreIrValue,
    p: &CoreIrValue,
    loc: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(k, p, loc)?)
}

fn cdf_core(k: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact("bernoulli.cdf", &[k, p])?;
    let dtype = promoted_dtype(&[&promoted[0], &promoted[1]])?;
    let zero = typed(0.0, dtype)?;
    let one = typed(1.0, dtype)?;
    let nan = typed(f32::NAN, dtype)?;
    let nan_cond = jnp::logical_or(
        &jnp::logical_or(&jnp::isnan(&promoted[0])?, &jnp::isnan(&promoted[1])?)?,
        &jnp::logical_or(
            &jnp::less(&promoted[1], &zero)?,
            &jnp::greater(&promoted[1], &one)?,
        )?,
    )?;
    let conds = vec![
        nan_cond,
        jnp::less(&promoted[0], &zero)?,
        jnp::logical_and(
            &jnp::greater_equal(&promoted[0], &zero)?,
            &jnp::less(&promoted[0], &one)?,
        )?,
        jnp::greater_equal(&promoted[0], &one)?,
    ];
    let vals = vec![
        nan,
        typed(0.0, dtype)?,
        jnp::subtract(&one, &promoted[1])?,
        typed(1.0, dtype)?,
    ];
    jnp::select(&conds, &vals, &zero)
}

fn ppf_core(q: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact("bernoulli.ppf", &[q, p])?;
    let dtype = promoted_dtype(&[&promoted[0], &promoted[1]])?;
    let nan = typed(f32::NAN, dtype)?;
    let one = typed(1.0, dtype)?;
    let zero = typed(0.0, dtype)?;
    let condition = jnp::logical_or(
        &jnp::logical_or(
            &jnp::logical_or(&jnp::isnan(&promoted[0])?, &jnp::isnan(&promoted[1])?)?,
            &jnp::logical_or(
                &jnp::less(&promoted[1], &zero)?,
                &jnp::greater(&promoted[1], &one)?,
            )?,
        )?,
        &jnp::logical_or(
            &jnp::less(&promoted[0], &zero)?,
            &jnp::greater(&promoted[0], &one)?,
        )?,
    )?;
    let inner = jnp::where_(
        &jnp::less_equal(&promoted[0], &jnp::subtract(&one, &promoted[1])?)?,
        &zero,
        &one,
    )?;
    jnp::where_(&condition, &nan, &inner)
}
