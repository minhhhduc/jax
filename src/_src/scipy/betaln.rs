//! Port of `jax/_src/scipy/betaln.py`.
//!
//! Composes `lax` / CHLO primitives (`lgamma_p`, `is_finite_p`, `select`, etc.)
//! without host-array downcasts.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::lax::{eval::host_shape, lax};
use crate::_src::ndarray_host::{NdArrayStorage, NdArrayValue, NdArrayValueError};
use crate::_src::numpy::lax_numpy as jnp;

fn host_error(error: NdArrayValueError) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        error.to_string(),
    ))
}

fn scalar_like(dtype: DType, shape: &[usize], value: f64) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dtype {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        _ => NdArrayStorage::F32(vec![value as f32]),
    };
    let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?) as CoreIrValue;
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn broadcast_to(value: &CoreIrValue, target: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(value)?;
    if shape == target {
        Ok(Arc::clone(value))
    } else {
        let dims: Vec<usize> = (target.len() - shape.len()..target.len()).collect();
        lax::broadcast_in_dim(value, target, &dims)
    }
}

/// Source `_betaln` for real arrays via `lax` / CHLO primitives.
pub fn betaln(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let dt_a = jnp::value_dtype(a)?;
    let dt_b = jnp::value_dtype(b)?;
    if matches!(dt_a, DType::Complex32 | DType::Complex64 | DType::Complex128)
        || matches!(dt_b, DType::Complex32 | DType::Complex64 | DType::Complex128)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "betaln does not support complex-valued inputs.",
        )));
    }
    // `promote_dtypes_inexact` widens int64/uint64 to float64.
    let dtype = crate::_src::dtypes::to_inexact_dtype(dt_a.max(dt_b));
    let a = if dt_a == dtype { Arc::clone(a) } else { jnp::astype(a, dtype)? };
    let b = if dt_b == dtype { Arc::clone(b) } else { jnp::astype(b, dtype)? };
    let sa = host_shape(&a)?;
    let sb = host_shape(&b)?;
    let target = jnp::broadcast_shapes(&[&sa, &sb])?;
    let a = broadcast_to(&a, &target)?;
    let b = broadcast_to(&b, &target)?;

    let zero = scalar_like(dtype, &target, 0.0)?;
    let one = scalar_like(dtype, &target, 1.0)?;
    let pos_inf = scalar_like(dtype, &target, f64::INFINITY)?;
    let neg_inf = scalar_like(dtype, &target, f64::NEG_INFINITY)?;
    let nan = scalar_like(dtype, &target, f64::NAN)?;

    let a_nan = jnp::binary(lax::ne_p(), &a, &a)?;
    let b_nan = jnp::binary(lax::ne_p(), &b, &b)?;
    let a_fin = jnp::unary(lax::is_finite_p(), &a)?;
    let b_fin = jnp::unary(lax::is_finite_p(), &b)?;
    let a_inf = jnp::binary(lax::and_p(), &jnp::unary(lax::not_p(), &a_fin)?, &jnp::unary(lax::not_p(), &a_nan)?)?;
    let b_inf = jnp::binary(lax::and_p(), &jnp::unary(lax::not_p(), &b_fin)?, &jnp::unary(lax::not_p(), &b_nan)?)?;
    let any_nan = jnp::binary(lax::or_p(), &a_nan, &b_nan)?;
    let both_inf = jnp::binary(lax::and_p(), &a_inf, &b_inf)?;
    let nan_case = jnp::binary(lax::or_p(), &any_nan, &both_inf)?;

    let any_zero = jnp::binary(
        lax::or_p(),
        &jnp::binary(lax::eq_p(), &a, &zero)?,
        &jnp::binary(lax::eq_p(), &b, &zero)?,
    )?;
    let any_inf = jnp::binary(lax::or_p(), &a_inf, &b_inf)?;
    let any_neg = jnp::binary(
        lax::or_p(),
        &jnp::binary(lax::lt_p(), &a, &zero)?,
        &jnp::binary(lax::lt_p(), &b, &zero)?,
    )?;
    let inf_val = lax::select(&any_neg, &pos_inf, &neg_inf)?;

    let safe = jnp::binary(lax::and_p(), &a_fin, &b_fin)?;
    let a_s = lax::select(&safe, &a, &one)?;
    let b_s = lax::select(&safe, &b, &one)?;
    let ab_s = lax::add(&a_s, &b_s)?;
    let core = lax::sub(
        &lax::add(
            &jnp::unary(lax::lgamma_p(), &a_s)?,
            &jnp::unary(lax::lgamma_p(), &b_s)?,
        )?,
        &jnp::unary(lax::lgamma_p(), &ab_s)?,
    )?;
    let res = lax::select(&any_inf, &inf_val, &core)?;
    let res = lax::select(&any_zero, &pos_inf, &res)?;
    lax::select(&nan_case, &nan, &res)
}
