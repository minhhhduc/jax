//! Array creation helpers from jax/_src/numpy/array_creation.py.

use super::array_constructors::array;
use super::lax_numpy::{astype, shape_error};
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
