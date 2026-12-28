//! `jax._src.scipy.stats.t` (logpdf and pdf).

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

super::wrap_stats_ops! {
    /// `t.logpdf`.
    logpdf => logpdf_core(x: X, df: D, loc: L, scale: S),
    /// `t.pdf`.
    pdf => pdf_core(x: X, df: D, loc: L, scale: S),
}

fn logpdf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = promote_args_inexact(&[x, df, loc, scale])?;
    let x = &promoted[0];
    let df = &promoted[1];
    let loc = &promoted[2];
    let scale = &promoted[3];
    let dtype = crate::_src::lax::eval::value_as_ndarray_host(x)?.dtype();
    let two = typed(2.0, dtype)?;
    let quadratic = jnp::divide(
        &jnp::multiply(
            &jnp::divide(&jnp::subtract(x, loc)?, scale)?,
            &jnp::divide(&jnp::subtract(x, loc)?, scale)?,
        )?,
        df,
    )?;
    let df_over_two = jnp::divide(df, &two)?;
    let df_plus_one_over_two = jnp::add(&df_over_two, &typed(0.5, dtype)?)?;
    let normalize_term_tmp = jnp::add(&jnp::divide(&jnp::log(df)?, &two)?, &jnp::log(scale)?)?;
    let normalize_term = jnp::add(
        &special::betaln(&df_over_two, &typed(0.5, dtype)?)?,
        &normalize_term_tmp,
    )?;
    jnp::negative(&jnp::add(
        &normalize_term,
        &jnp::multiply(&df_plus_one_over_two, &jnp::log1p(&quadratic)?)?,
    )?)
}

fn pdf_core(
    x: &CoreIrValue,
    df: &CoreIrValue,
    loc: &CoreIrValue,
    scale: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    jnp::exp(&logpdf(x, df, loc, scale)?)
}
