//! Port of `jax/_src/scipy/integrate.py` (`trapezoid`).


use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::lax::eval::host_shape;
use crate::_src::numpy::lax_numpy::canonicalize_axis;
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
        trapezoid_core(&yv, xv.as_ref(), dx, axis)
    })())
}

fn trapezoid_core(
    y: &CoreIrValue,
    x: Option<&CoreIrValue>,
    dx: f64,
    axis: isize,
) -> Result<CoreIrValue, CoreIrError> {
    // Port of `jax/_src/scipy/integrate.py::trapezoid`: `sum(d * (y[1:] + y[:-1]) / 2, axis)`
    // built from primitives, so it traces and compiles like Python instead of touching host
    // arrays.
    let shape = host_shape(y)?;
    if shape.is_empty() {
        return Err(value_error(
            "trapezoid requires an array with at least one axis",
        ));
    }
    let rank = shape.len();
    let ax = canonicalize_axis(axis, rank)?;
    let n = shape[ax];
    if n < 2 {
        return Err(value_error("trapezoid requires at least 2 elements along axis"));
    }
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(y)?;
    let target = if crate::_src::dtypes::is_inexact(dtype) {
        dtype
    } else {
        crate::_src::dtypes::canonicalize_dtype(
            &crate::_src::abstract_arrays::dtype_config(),
            crate::_src::dtypes::to_inexact_dtype(dtype),
        )
    };
    let y = if dtype == target {
        CoreIrValue::clone(y)
    } else {
        crate::_src::numpy::lax_numpy::astype(y, target)?
    };

    let mut lower = shape.clone();
    lower[ax] = n - 1;
    let mut start_hi = vec![0usize; rank];
    start_hi[ax] = 1;
    let mut start_lo = vec![0usize; rank];
    start_lo[ax] = 0;
    let y_hi = crate::_src::lax::lax::slice(&y, &start_hi, &shape, None)?;
    let y_lo = crate::_src::lax::lax::slice(&y, &start_lo, &lower, None)?;
    let pair = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::add_p(),
        &y_hi,
        &y_lo,
    )?;

    let factor = match x {
        None => {
            let scalar = crate::_src::ndarray_host::NdArrayScalar::F64(dx);
            let value = crate::_src::numpy::array_creation::full(&[], scalar)?;
            crate::_src::numpy::lax_numpy::astype(&value, target)?
        }
        Some(xv) => {
            // scipy validates the spacing grid against `y`: a mismatched length is an error
            // (Python would silently broadcast a 1-element difference).
            let x_shape = host_shape(xv)?;
            let x_len = if x_shape.len() == 1 { x_shape[0] } else { x_shape[ax] };
            if x_len != n {
                return Err(value_error(
                    "trapezoid: x and y must have the same length along the integration axis",
                ));
            }
            let d = crate::_src::numpy::indexing::diff(xv, 1, ax as isize, None, None)?;
            let d = crate::_src::numpy::lax_numpy::astype(&d, target)?;
            // Python reshapes a 1-D spacing to `[1, ..., n-1, ..., 1]` along `axis`.
            let d_shape = host_shape(&d)?;
            if d_shape.len() == 1 && rank > 1 {
                let mut target_shape = vec![1isize; rank];
                target_shape[ax] = (n - 1) as isize;
                crate::_src::numpy::lax_numpy::reshape(&d, &target_shape)?
            } else {
                d
            }
        }
    };
    let scaled = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::mul_p(),
        &pair,
        &factor,
    )?;
    // Python divides by two after the spacing product: `sum(d * (y1 + y2) / 2)`.
    let half = crate::_src::numpy::array_creation::full(
        &[],
        crate::_src::ndarray_host::NdArrayScalar::F64(0.5),
    )?;
    let half = crate::_src::numpy::lax_numpy::astype(&half, target)?;
    let halved = crate::_src::numpy::lax_numpy::binary(
        crate::_src::lax::lax::mul_p(),
        &scaled,
        &half,
    )?;
    crate::_src::numpy::reductions::sum(&halved, Some(&[ax as isize]), false)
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
