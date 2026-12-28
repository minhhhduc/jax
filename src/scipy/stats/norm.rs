//! `jax._src.scipy.stats.norm`.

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

fn scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(Arc::new(
        NdArrayValue::scalar(NdArrayScalar::F32(value))
            .map_err(|error| source_error(error.to_string()))?,
    ) as CoreIrValue)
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
    values: &[&CoreIrValue; 3],
) -> Result<[CoreIrValue; 3], CoreIrError> {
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
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| source_error("norm promotion returned the wrong arity"))
}

fn typed(value: f32, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

super::wrap_stats_ops! {
    /// `norm.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `norm.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `norm.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `norm.logcdf`.
    logcdf => logcdf_core(x: X, loc: L, scale: S),
    /// `norm.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
    /// `norm.logsf` (source `logcdf(-x, -loc, scale)`).
    logsf => logsf_core(x: X, loc: L, scale: S),
    /// `norm.sf` (source `cdf(-x, -loc, scale)`).
    sf => sf_core(x: X, loc: L, scale: S),
    /// `norm.isf` (source `-ppf(q, -loc, scale)`).
    isf => isf_core(q: Q, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.logpdf", &[x, loc, scale])?;
    let dtype = value_as_ndarray_host(&x)?.dtype();
    let two_pi = typed(2.0 * std::f32::consts::PI, dtype)?;
    let scale_sqrd = jnp::multiply(&scale, &scale)?;
    let log_normalizer = jnp::log(&jnp::multiply(&two_pi, &scale_sqrd)?)?;
    let quadratic = jnp::divide(
        &jnp::multiply(&jnp::subtract(&x, &loc)?, &jnp::subtract(&x, &loc)?)?,
        &scale_sqrd,
    )?;
    jnp::divide(
        &jnp::add(&log_normalizer, &quadratic)?,
        &typed(-2.0, dtype)?,
    )
}

fn pdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

fn cdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.cdf", &[x, loc, scale])?;
    special::ndtr(&jnp::divide(&jnp::subtract(&x, &loc)?, &scale)?)
}

fn logcdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.logcdf", &[x, loc, scale])?;
    special::log_ndtr(&jnp::divide(&jnp::subtract(&x, &loc)?, &scale)?)
}

fn ppf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("norm.ppf", &[q, loc, scale])?;
    jnp::add(&jnp::multiply(&special::ndtri(&q)?, &scale)?, &loc)
}

fn logsf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.logsf", &[x, loc, scale])?;
    logcdf(&jnp::negative(&x)?, &jnp::negative(&loc)?, &scale)
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.sf", &[x, loc, scale])?;
    cdf(&jnp::negative(&x)?, &jnp::negative(&loc)?, &scale)
}

fn isf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("norm.isf", &[q, loc, scale])?;
    jnp::negative(&ppf(&q, &jnp::negative(&loc)?, &scale)?)
}
