//! Private implementations for `jax._src.scipy.stats`.

use std::any::Any;

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{type_error, CoreIrError, CoreIrValue};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput, WeakScalar};
use crate::_src::numpy::lax_numpy::value_dtype;
use crate::numpy::lax_numpy as jnp;

/// Rank-0 constant of `dtype` created via `jnp::asarray` / `jnp::astype`
/// (mirrors upstream `lax._const` / `jnp.asarray(..., dtype)`).
pub(crate) fn typed_scalar(value: f64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    match dtype {
        DType::Float64 => jnp::asarray(value),
        DType::Float32 => jnp::asarray(value as f32),
        DType::Int64 => jnp::asarray(value as i64),
        DType::Int32 => jnp::asarray(value as i32),
        _ => jnp::astype(&jnp::asarray(value)?, dtype),
    }
}

/// Source `promote_args_inexact` for the distribution modules.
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
                    value_dtype(value)?,
                )))
            }
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let config = dtype_config();
    let (dtype, _weak) = dtypes::lattice_builtin_result_type(&config, &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    // Source `promote_dtypes_inexact` converts to the lattice result dtype with
    // `to_inexact_dtype` and never canonicalizes a pre-existing array dtype, so
    // an explicit float64 operand stays float64 while integers promote to
    // float32 (int32/uint32) or float64 (int64/uint64).
    let dtype = dtypes::to_inexact_dtype(dtype);
    values
        .iter()
        .map(|value| {
            if let Some(&integer) = (&***value as &dyn Any).downcast_ref::<i64>() {
                match dtype {
                    DType::Float64 => jnp::asarray(integer as f64),
                    DType::Float32 => jnp::asarray(integer as f32),
                    _ => jnp::astype(&jnp::asarray(integer)?, dtype),
                }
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
