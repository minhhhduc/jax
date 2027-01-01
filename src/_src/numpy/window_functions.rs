//! Port of `jax/_src/numpy/window_functions.py`.
//!
//! Preserves the upstream mirrored-index trick so symmetric cosine windows
//! produce identical endpoints and exact odd-size midpoints.

use crate::_src::core::{CoreIrError, CoreIrValue, value_error};
use crate::_src::dtypes::{DType, default_float_dtype};
use crate::_src::lax::{lax, other::scalar_of_dtype, trig::cospi_core};
use crate::_src::numpy::array_creation::ones;
use lax::{add, div, mul, sub};

fn window(
    m: isize,
    body: impl FnOnce(&CoreIrValue, DType) -> Result<CoreIrValue, CoreIrError>,
) -> Result<CoreIrValue, CoreIrError> {
    let dtype = default_float_dtype(&crate::_src::abstract_arrays::dtype_config());
    let m = usize::try_from(m)
        .map_err(|_| value_error(format!("window length M must be non-negative, got {m}")))?;
    if m <= 1 {
        return ones(&[m], dtype);
    }
    body(&lax::iota(dtype, &[m], 0)?, dtype)
}

fn mirrored_iota(n: &CoreIrValue, end: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    lax::min(n, &sub(end, n)?)
}

pub fn blackman(m: isize) -> Result<CoreIrValue, CoreIrError> {
    window(m, |n, dtype| {
        let f = |v| scalar_of_dtype(v, dtype);
        let end = f((m - 1) as f64)?;
        let n = mirrored_iota(n, &end)?;
        let cosine = |k| cospi_core(&div(&mul(&f(k)?, &n)?, &end)?);
        let base = add(&f(0.42)?, &mul(&f(0.08)?, &cosine(4.0)?)?)?;
        sub(&base, &mul(&f(0.5)?, &cosine(2.0)?)?)
    })
}

pub fn bartlett(m: isize) -> Result<CoreIrValue, CoreIrError> {
    window(m, |n, dtype| {
        let f = |v| scalar_of_dtype(v, dtype);
        let delta = sub(&add(&mul(&f(2.0)?, n)?, &f(1.0)?)?, &f(m as f64)?)?;
        sub(&f(1.0)?, &div(&lax::abs(&delta)?, &f((m - 1) as f64)?)?)
    })
}

pub fn hamming(m: isize) -> Result<CoreIrValue, CoreIrError> {
    window(m, |n, dtype| {
        let f = |v| scalar_of_dtype(v, dtype);
        let end = f((m - 1) as f64)?;
        let x = div(&mul(&f(2.0)?, &mirrored_iota(n, &end)?)?, &end)?;
        sub(&f(0.54)?, &mul(&f(0.46)?, &cospi_core(&x)?)?)
    })
}

pub fn hanning(m: isize) -> Result<CoreIrValue, CoreIrError> {
    window(m, |n, dtype| {
        let f = |v| scalar_of_dtype(v, dtype);
        let end = f((m - 1) as f64)?;
        let x = div(&mul(&f(2.0)?, &mirrored_iota(n, &end)?)?, &end)?;
        mul(&f(0.5)?, &sub(&f(1.0)?, &cospi_core(&x)?)?)
    })
}

pub fn kaiser(m: isize, beta: f64) -> Result<CoreIrValue, CoreIrError> {
    window(m, |n, dtype| {
        let f = |v| scalar_of_dtype(v, dtype);
        let alpha = f(0.5 * (m - 1) as f64)?;
        let x = div(&sub(n, &alpha)?, &alpha)?;
        let beta = f(beta)?;
        let arg = mul(&beta, &lax::sqrt(&sub(&f(1.0)?, &mul(&x, &x)?)?)?)?;
        div(
            &super::lax_numpy::i0_impl(&arg)?,
            &super::lax_numpy::i0_impl(&beta)?,
        )
    })
}
