//! `jax._src.scipy.stats.multinomial` (logpmf and pmf).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DTypeKind;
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

fn dtype_of(x: &CoreIrValue) -> Result<crate::_src::dtypes::DType, CoreIrError> {
    Ok(crate::_src::numpy::lax_numpy::value_dtype(x)?)
}

crate::scipy::stats::wrap_stats_ops! {
    /// `multinomial.logpmf` over the last axis.
    logpmf => logpmf_core(x: X, n: N, p: P),
    /// `multinomial.pmf`.
    pmf => pmf_core(x: X, n: N, p: P),
}

fn logpmf_core(
    x: &CoreIrValue,
    n: &CoreIrValue,
    p: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let x_dtype = dtype_of(x)?;
    let n_dtype = dtype_of(n)?;
    let is_integer = |dtype: crate::_src::dtypes::DType| {
        matches!(
            dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        )
    };
    if !is_integer(x_dtype) || !is_integer(n_dtype) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "x and n must be of integer type; got x.dtype={}, n.dtype={}",
                x_dtype.name(),
                n_dtype.name()
            ),
        )));
    }
    let p = promote_args_inexact(&[p])?;
    let p = &p[0];
    let dtype = dtype_of(p)?;
    let rank = crate::_src::lax::eval::host_shape(x)?.len();
    if rank == 0 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "multinomial.logpmf requires an array with a trailing category axis",
        )));
    }
    let last_axis = rank as isize - 1;
    let support = jnp::equal(&jnp::sum(x, Some(&[last_axis]), false)?, n)?;
    let x = jnp::astype(x, dtype)?;
    let n = jnp::astype(n, dtype)?;
    let one = typed(1.0, dtype)?;
    let logprobs = jnp::add(
        &special::gammaln(&jnp::add(&n, &one)?)?,
        &jnp::sum(
            &jnp::subtract(
                &special::xlogy(&x, p)?,
                &special::gammaln(&jnp::add(&x, &one)?)?,
            )?,
            Some(&[last_axis]),
            false,
        )?,
    )?;
    jnp::where_(&support, &logprobs, &typed(f32::NEG_INFINITY, dtype)?)
}

fn pmf_core(x: &CoreIrValue, n: &CoreIrValue, p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpmf(x, n, p)?)
}
