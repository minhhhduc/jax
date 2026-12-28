//! Private implementations for `jax._src.scipy.stats`.

use std::any::Any;
use std::sync::Arc;

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{self, ArrayDType, DTypeInput, WeakScalar};
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::lax::eval::value_as_ndarray_host;
use crate::numpy::lax_numpy as jnp;

fn source_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

/// Source `promote_args_inexact` for the host-array distribution seam.
pub(crate) fn promote_args_inexact(
    values: &[&CoreIrValue],
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let inputs = values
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
    let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    let dtype = dtypes::canonicalize_dtype(&config, dtypes::to_inexact_dtype(dtype));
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

pub mod _core;
pub mod bernoulli;
pub mod beta;
pub mod betabinom;
pub mod binom;
pub mod cauchy;
pub mod chi2;
pub mod dirichlet;
pub mod expon;
pub mod gamma;
pub mod gennorm;
pub mod geom;
pub mod gumbel_l;
pub mod gumbel_r;
pub mod kde;
pub mod laplace;
pub mod logistic;
pub mod multinomial;
pub mod multivariate_normal;
pub mod nbinom;
pub mod norm;
pub mod pareto;
pub mod poisson;
pub mod t;
pub mod truncnorm;
pub mod uniform;
pub mod vonmises;
pub mod wrapcauchy;
