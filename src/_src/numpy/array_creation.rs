//! Array creation helpers from jax/_src/numpy/array_creation.py.

use super::array_constructors::array;
use super::lax_numpy::{astype, host_array, shape_error};
use super::ufuncs::power;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostScalar};

pub fn zeros(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array =
        HostArray::zeros(shape.to_vec(), dtype).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn ones(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array =
        HostArray::ones(shape.to_vec(), dtype).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn full(shape: &[usize], value: HostScalar) -> Result<CoreIrValue, CoreIrError> {
    let array =
        HostArray::full(shape.to_vec(), value).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn arange(start: f32, stop: f32, step: f32) -> Result<CoreIrValue, CoreIrError> {
    if !start.is_finite() || !stop.is_finite() || !step.is_finite() {
        return Err(shape_error("arange arguments must be finite"));
    }
    if step == 0.0 {
        return Err(shape_error("arange step must not be zero"));
    }
    let mut values = Vec::new();
    let mut current = start;
    while (step > 0.0 && current < stop) || (step < 0.0 && current > stop) {
        values.push(current);
        current += step;
    }
    Ok(array(values))
}

pub fn linspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let values: Vec<f32> = if num == 0 {
        Vec::new()
    } else if num == 1 {
        vec![start as f32]
    } else {
        let divisor = if endpoint { num - 1 } else { num } as f64;
        let step = (stop - start) / divisor;
        let mut values: Vec<f32> = (0..num)
            .map(|index| (start + step * index as f64) as f32)
            .collect();
        if endpoint {
            values[num - 1] = stop as f32;
        }
        values
    };
    let result = array(values);
    if dtype == DType::Float32 {
        Ok(result)
    } else {
        astype(&result, dtype)
    }
}

pub fn logspace(
    start: f64,
    stop: f64,
    num: usize,
    base: f64,
    endpoint: bool,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let exponents = linspace(start, stop, num, endpoint, DType::Float64)?;
    let exponent_array = astype(&exponents, DType::Float32)?;
    let base_array = full(&[], HostScalar::F32(base as f32))?;
    let values = power(&base_array, &exponent_array)?;
    if dtype == DType::Float32 {
        Ok(values)
    } else {
        astype(&values, dtype)
    }
}

/// `jnp.zeros_like`: returns an array of zeros with the same shape and dtype as `a`.
pub fn zeros_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let arr = host_array(a)?;
    zeros(arr.shape(), dtype.unwrap_or_else(|| arr.dtype()))
}

/// `jnp.ones_like`: returns an array of ones with the same shape and dtype as `a`.
pub fn ones_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let arr = host_array(a)?;
    ones(arr.shape(), dtype.unwrap_or_else(|| arr.dtype()))
}

/// `jnp.full_like`: returns an array filled with `fill_value` matching `a`'s shape.
pub fn full_like(a: &CoreIrValue, fill_value: HostScalar) -> Result<CoreIrValue, CoreIrError> {
    let arr = host_array(a)?;
    full(arr.shape(), fill_value)
}

/// `jnp.geomspace`: numbers spaced evenly on a log scale (geometric progression).
pub fn geomspace(
    start: f64,
    stop: f64,
    num: usize,
    endpoint: bool,
    dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    if start == 0.0 || stop == 0.0 {
        return Err(shape_error("Geometric sequence cannot include zero"));
    }
    if (start < 0.0) != (stop < 0.0) {
        return Err(shape_error(
            "geomspace requires start and stop to have the same sign for real dtypes",
        ));
    }
    let sign = if start < 0.0 { -1.0 } else { 1.0 };
    let out = logspace(
        start.abs().log10(),
        stop.abs().log10(),
        num,
        10.0,
        endpoint,
        dtype,
    )?;
    if sign < 0.0 {
        let neg = full(&[], HostScalar::F32(-1.0))?;
        super::ufuncs::multiply(&neg, &out)
    } else {
        Ok(out)
    }
}

/// `jnp.identity`: returns the `n x n` identity matrix.
pub fn identity(n: usize, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    super::lax_numpy::eye(n, dtype)
}

/// `jnp.empty`: host-backed equivalent returning a zero-initialized array of `shape`/`dtype`.
pub fn empty(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    zeros(shape, dtype)
}

/// `jnp.empty_like`: host-backed equivalent matching `a`'s shape and optional `dtype`.
pub fn empty_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    zeros_like(a, dtype)
}
