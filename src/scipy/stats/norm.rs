//! `jax._src.scipy.stats.norm`.

use std::any::Any;
use std::sync::Arc;

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput, WeakScalar};
use crate::_src::host_array::{HostArray, HostScalar};
use crate::_src::lax::eval::value_as_host_array;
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
        HostArray::scalar(HostScalar::F32(value))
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
                    value_as_host_array(value)?.dtype(),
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
                let array = HostArray::scalar(HostScalar::I64(*integer))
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

/// `norm.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.logpdf", &[x, loc, scale])?;
    let dtype = value_as_host_array(&x)?.dtype();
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

/// `norm.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `norm.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.cdf", &[x, loc, scale])?;
    special::ndtr(&jnp::divide(&jnp::subtract(&x, &loc)?, &scale)?)
}

/// `norm.logcdf`.
pub fn logcdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.logcdf", &[x, loc, scale])?;
    special::log_ndtr(&jnp::divide(&jnp::subtract(&x, &loc)?, &scale)?)
}

/// `norm.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("norm.ppf", &[q, loc, scale])?;
    jnp::add(&jnp::multiply(&special::ndtri(&q)?, &scale)?, &loc)
}

/// `norm.logsf` (source `logcdf(-x, -loc, scale)`).
pub fn logsf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.logsf", &[x, loc, scale])?;
    logcdf(&jnp::negative(&x)?, &jnp::negative(&loc)?, &scale)
}

/// `norm.sf` (source `cdf(-x, -loc, scale)`).
pub fn sf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("norm.sf", &[x, loc, scale])?;
    cdf(&jnp::negative(&x)?, &jnp::negative(&loc)?, &scale)
}

/// `norm.isf` (source `-ppf(q, -loc, scale)`).
pub fn isf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("norm.isf", &[q, loc, scale])?;
    jnp::negative(&ppf(&q, &jnp::negative(&loc)?, &scale)?)
}
