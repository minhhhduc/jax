//! Port of `jax/_src/scipy/integrate.py` (`trapezoid`).

use crate::_src::core::{value_error, CoreIrError};
use crate::numpy::NumpyOperand;

/// `jax.scipy.integrate.trapezoid` (composite trapezoidal rule along `axis`).
pub fn trapezoid<Y: NumpyOperand + ?Sized>(
    y: &Y,
    x: Option<&Y>,
    dx: f64,
    axis: isize,
) -> Y::Output {
    Y::finish((|| {
        let yv = y.core_value()?;
        let xv = x.map(NumpyOperand::core_value).transpose()?;
        crate::_src::numpy::lax_numpy::trapezoid_axis(&yv, xv.as_ref(), dx, axis)
    })())
}

/// Composite Simpson's 1/3 rule on uniformly spaced samples `y` with step `dx`.
/// For an even number of samples (odd number of intervals), applies the trapezoidal
/// rule on the final interval.
pub fn simpson_uniform(y: &[f64], dx: f64) -> Result<f64, CoreIrError> {
    if y.is_empty() {
        return Err(value_error("simpson_uniform requires at least one sample"));
    }
    if y.len() == 1 {
        return Ok(0.0);
    }
    if y.len() == 2 {
        return Ok(0.5 * dx * (y[0] + y[1]));
    }
    let last_even = if y.len() % 2 == 1 {
        y.len() - 1
    } else {
        y.len() - 2
    };
    let mut sum = y[0] + y[last_even];
    for i in 1..last_even {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * y[i];
    }
    let mut area = (dx / 3.0) * sum;
    if last_even < y.len() - 1 {
        area += 0.5 * dx * (y[last_even] + y[y.len() - 1]);
    }
    Ok(area)
}
