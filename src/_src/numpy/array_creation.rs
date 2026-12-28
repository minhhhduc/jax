//! Array creation helpers from jax/_src/numpy/array_creation.py.

use super::array_constructors::array;
use super::lax_numpy::{astype, ndarray_host, shape_error};
use super::ufuncs::power;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};

pub fn zeros(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array =
        NdArrayValue::zeros(shape.to_vec(), dtype).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn ones(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array = NdArrayValue::ones(shape.to_vec(), dtype)
        .and_then(|a| a.cast(dtype))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn full(shape: &[usize], value: NdArrayScalar) -> Result<CoreIrValue, CoreIrError> {
    let array =
        NdArrayValue::full(shape.to_vec(), value).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

pub fn arange(start: f32, stop: f32, step: f32) -> Result<CoreIrValue, CoreIrError> {
    if !start.is_finite() || !stop.is_finite() || !step.is_finite() {
        return Err(shape_error("arange arguments must be finite"));
    }
    if step == 0.0 {
        return Err(shape_error("arange step must not be zero"));
    }
    let start64 = f64::from(start);
    let stop64 = f64::from(stop);
    let step64 = f64::from(step);
    let mut values = Vec::new();
    if (step64 > 0.0 && start64 < stop64) || (step64 < 0.0 && start64 > stop64) {
        let count = ((stop64 - start64) / step64).ceil().max(0.0) as usize;
        values.reserve(count);
        for i in 0..count {
            let current = (start64 + (i as f64) * step64) as f32;
            if (step > 0.0 && current >= stop) || (step < 0.0 && current <= stop) {
                break;
            }
            values.push(current);
        }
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
    let values: Vec<f64> = if num == 0 {
        Vec::new()
    } else if num == 1 {
        vec![start]
    } else {
        let divisor = if endpoint { num - 1 } else { num } as f64;
        let step = (stop - start) / divisor;
        let mut values: Vec<f64> = (0..num).map(|index| start + step * index as f64).collect();
        if endpoint {
            values[num - 1] = stop;
        }
        values
    };
    if dtype == DType::Float64 {
        return Ok(std::sync::Arc::new(NdArrayValue::from_vec_f64(values)) as CoreIrValue);
    }
    if dtype == DType::Float32 {
        return Ok(array(values.into_iter().map(|v| v as f32).collect::<Vec<f32>>()));
    }
    let is_int = matches!(
        dtype.kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
    );
    let prepared: Vec<f64> = if is_int {
        values.into_iter().map(f64::floor).collect()
    } else {
        values
    };
    let as_f64 = std::sync::Arc::new(NdArrayValue::from_vec_f64(prepared)) as CoreIrValue;
    astype(&as_f64, dtype)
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
    if dtype == DType::Float64 {
        let exp_arr = ndarray_host(&exponents)?;
        let crate::_src::ndarray_host::NdArrayStorage::F64(exps) = exp_arr.storage() else {
            unreachable!("linspace Float64 returns Float64 storage");
        };
        let values: Vec<f64> = exps.iter().map(|&e| base.powf(e)).collect();
        return Ok(std::sync::Arc::new(NdArrayValue::from_vec_f64(values)) as CoreIrValue);
    }
    let exponent_array = astype(&exponents, DType::Float32)?;
    let base_array = full(&[], NdArrayScalar::F32(base as f32))?;
    let values = power(&base_array, &exponent_array)?;
    if dtype == DType::Float32 {
        Ok(values)
    } else {
        astype(&values, dtype)
    }
}

/// `jnp.zeros_like`: returns an array of zeros with the same shape and dtype as `a`.
pub fn zeros_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(a)?;
    zeros(arr.shape(), dtype.unwrap_or_else(|| arr.dtype()))
}

/// `jnp.ones_like`: returns an array of ones with the same shape and dtype as `a`.
pub fn ones_like(a: &CoreIrValue, dtype: Option<DType>) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(a)?;
    ones(arr.shape(), dtype.unwrap_or_else(|| arr.dtype()))
}

/// `jnp.full_like`: returns an array filled with `fill_value` matching `a`'s shape and dtype.
pub fn full_like(a: &CoreIrValue, fill_value: NdArrayScalar) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(a)?;
    let scalar = NdArrayValue::scalar(fill_value)
        .and_then(|s| s.cast(arr.dtype()))
        .and_then(|s| s.broadcast_to(arr.shape()))
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(scalar) as CoreIrValue)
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
        if matches!(dtype, DType::Complex64 | DType::Complex128) {
            return Err(shape_error(
                "geomspace requires start and stop to have the same sign for real dtypes",
            ));
        }
        let nans = full(&[num], NdArrayScalar::F64(f64::NAN))?;
        return astype(&nans, dtype);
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
        let neg = full(&[], NdArrayScalar::F32(-1.0))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::ndarray_host::NdArrayStorage;

    #[test]
    fn linspace_and_logspace_preserve_f64_and_arange_avoids_drift() {
        let ls = linspace(0.0, 1.0, 3, true, DType::Float64).unwrap();
        let ls_h = ndarray_host(&ls).unwrap();
        let NdArrayStorage::F64(lv) = ls_h.storage() else { panic!() };
        assert_eq!(lv, &[0.0, 0.5, 1.0]);

        let lg = logspace(0.0, 10.0, 2, 10.0, true, DType::Float64).unwrap();
        let lg_h = ndarray_host(&lg).unwrap();
        let NdArrayStorage::F64(gv) = lg_h.storage() else { panic!() };
        assert!((gv[1] - 1e10_f64).abs() < 1e-3);

        let ar = arange(0.0, 1.0, 0.2).unwrap();
        let ar_h = ndarray_host(&ar).unwrap();
        let NdArrayStorage::F32(av) = ar_h.storage() else { panic!() };
        assert_eq!(av.len(), 5);
    }
}
