//! Source-shaped implementation of `jax._src.scipy.stats.logistic`.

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

/// The source's weak integer defaults, materialized for the typed host seam.
#[doc(hidden)]
pub fn default_integer(value: i64) -> CoreIrValue {
    Arc::new(value)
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

crate::scipy::stats::wrap_stats_ops! {
    /// `logistic.logpdf`.
    logpdf => logpdf_core(x: X, loc: L, scale: S),
    /// `logistic.pdf`.
    pdf => pdf_core(x: X, loc: L, scale: S),
    /// `logistic.cdf`.
    cdf => cdf_core(x: X, loc: L, scale: S),
    /// `logistic.sf`.
    sf => sf_core(x: X, loc: L, scale: S),
    /// `logistic.ppf`.
    ppf => ppf_core(q: Q, loc: L, scale: S),
    /// `logistic.isf`.
    isf => isf_core(q: Q, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("logistic.logpdf", &[x, loc, scale])?;
    let z = standardized(&x, &loc, &scale)?;
    let dtype = value_as_ndarray_host(&z)?.dtype();
    let two = typed(2.0, dtype)?;
    let half_z = jnp::divide(&z, &two)?;
    let logaddexp = jnp::logaddexp(&half_z, &jnp::negative(&half_z)?)?;
    jnp::subtract(
        &jnp::multiply(&jnp::negative(&two)?, &logaddexp)?,
        &jnp::log(&scale)?,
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
    let [x, loc, scale] = promote_args_inexact("logistic.cdf", &[x, loc, scale])?;
    special::expit(&standardized(&x, &loc, &scale)?)
}

fn sf_core(
    x: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [x, loc, scale] = promote_args_inexact("logistic.sf", &[x, loc, scale])?;
    special::expit(&jnp::negative(&standardized(&x, &loc, &scale)?)?)
}

fn ppf_core(
    q: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let [q, loc, scale] = promote_args_inexact("logistic.ppf", &[q, loc, scale])?;
    jnp::add(&jnp::multiply(&special::logit(&q)?, &scale)?, &loc)
}

fn isf_core(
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
