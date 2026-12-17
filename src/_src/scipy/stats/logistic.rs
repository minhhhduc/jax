//! Source-shaped implementation of `jax._src.scipy.stats.logistic`.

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

/// The source's weak integer defaults, materialized for the typed host seam.
#[doc(hidden)]
pub fn default_integer(value: i64) -> CoreIrValue {
    Arc::new(value)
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

/// Source `promote_args_inexact`, restricted to the typed host-array seam.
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
        .map_err(|_| source_error("logistic promotion returned the wrong arity"))
}

fn typed(value: f32, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::astype(&scalar(value)?, dtype)
}

fn standardized(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::divide(&jnp::subtract(x, loc)?, scale)
}

/// `logistic.logpdf`.
pub fn logpdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("logistic.logpdf", &[x, loc, scale])?;
    let z = standardized(&x, &loc, &scale)?;
    let dtype = value_as_host_array(&z)?.dtype();
    let two = typed(2.0, dtype)?;
    let half_z = jnp::divide(&z, &two)?;
    let logaddexp = jnp::logaddexp(&half_z, &jnp::negative(&half_z)?)?;
    jnp::subtract(
        &jnp::multiply(&jnp::negative(&two)?, &logaddexp)?,
        &jnp::log(&scale)?,
    )
}

/// `logistic.pdf`.
pub fn pdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, loc, scale)?)
}

/// `logistic.cdf`.
pub fn cdf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("logistic.cdf", &[x, loc, scale])?;
    special::expit(&standardized(&x, &loc, &scale)?)
}

/// `logistic.sf`.
pub fn sf(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("logistic.sf", &[x, loc, scale])?;
    special::expit(&jnp::negative(&standardized(&x, &loc, &scale)?)?)
}

/// `logistic.ppf`.
pub fn ppf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("logistic.ppf", &[q, loc, scale])?;
    jnp::add(&jnp::multiply(&special::logit(&q)?, &scale)?, &loc)
}

/// `logistic.isf`.
pub fn isf(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("logistic.isf", &[q, loc, scale])?;
    jnp::add(
        &jnp::multiply(&jnp::negative(&special::logit(&q)?)?, &scale)?,
        &loc,
    )
}
