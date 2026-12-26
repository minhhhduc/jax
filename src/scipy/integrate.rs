//! Port of `jax/_src/scipy/integrate.py` (`trapezoid`).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};
use crate::numpy::NumpyOperand;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn to_f64_vec(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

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
    let y_host = host(y)?;
    let shape = y_host.shape().to_vec();
    if shape.is_empty() {
        return Err(value_error(
            "trapezoid requires an array with at least one axis",
        ));
    }
    let rank = shape.len();
    let ax = if axis < 0 { rank as isize + axis } else { axis };
    if ax < 0 || ax >= rank as isize {
        return Err(value_error("axis is out of bounds"));
    }
    let ax = ax as usize;
    let len = shape[ax];
    let y_vals = to_f64_vec(y_host);

    let x_vals = if let Some(x_arr) = x {
        let x_host = host(x_arr)?;
        let xv = to_f64_vec(x_host);
        let full_rank = x_host.shape() == shape.as_slice();
        if x_host.shape() != [len] && !full_rank {
            return Err(value_error(format!(
                "x must be 1-D with length {len} or have y's shape {:?}, got shape {:?}",
                shape,
                x_host.shape()
            )));
        }
        Some((xv, full_rank))
    } else {
        None
    };

    let mut out_shape = shape.clone();
    out_shape.remove(ax);
    let out_count: usize = out_shape.iter().product();
    let strides = crate::_src::host_array::row_major_strides(&shape);
    let kept_dims: Vec<usize> = (0..rank).filter(|&d| d != ax).collect();
    let kept_shape: Vec<usize> = kept_dims.iter().map(|&d| shape[d]).collect();
    let kept_strides = crate::_src::host_array::row_major_strides(&kept_shape);

    let mut out = vec![0.0; out_count];
    if len >= 2 {
        for (lane, slot) in out.iter_mut().enumerate() {
            let mut base = 0usize;
            let mut rem = lane;
            for (pos, &dim) in kept_dims.iter().enumerate() {
                let coord = rem.checked_div(kept_strides[pos]).unwrap_or(0);
                rem %= kept_strides[pos].max(1);
                base += coord * strides[dim];
            }
            let mut acc = 0.0;
            for i in 0..(len - 1) {
                let y0 = y_vals[base + i * strides[ax]];
                let y1 = y_vals[base + (i + 1) * strides[ax]];
                let step = match &x_vals {
                    Some((xv, true)) => {
                        xv[base + (i + 1) * strides[ax]] - xv[base + i * strides[ax]]
                    }
                    Some((xv, false)) => xv[i + 1] - xv[i],
                    None => dx,
                };
                acc += 0.5 * (y0 + y1) * step;
            }
            *slot = acc;
        }
    }

    let dtype = if matches!(y_host.dtype(), DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    let nums: Vec<Num> = out.into_iter().map(Num::F).collect();
    Ok(Arc::new(
        HostArray::from_storage(out_shape, nums_to_storage(&nums, dtype))
            .expect("trapezoid result shape matches buffer"),
    ) as CoreIrValue)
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
