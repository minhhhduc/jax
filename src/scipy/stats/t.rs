//! `jax._src.scipy.stats.t` (logpdf and pdf).

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::scipy::stats::{promote_args_inexact, typed_scalar};
use crate::numpy::lax_numpy as jnp;
use crate::scipy::special;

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
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let two = typed_scalar(2.0, dtype)?;
    let quadratic = jnp::divide(
        &jnp::multiply(
            &jnp::divide(&jnp::subtract(x, loc)?, scale)?,
            &jnp::divide(&jnp::subtract(x, loc)?, scale)?,
        )?,
        df,
    )?;
    let df_over_two = jnp::divide(df, &two)?;
    let half = typed_scalar(0.5, dtype)?;
    let df_plus_one_over_two = jnp::add(&df_over_two, &half)?;
    let normalize_term_tmp = jnp::add(&jnp::divide(&jnp::log(df)?, &two)?, &jnp::log(scale)?)?;
    let normalize_term = jnp::add(&special::betaln(&df_over_two, &half)?, &normalize_term_tmp)?;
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
