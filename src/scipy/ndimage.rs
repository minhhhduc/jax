//! Port of `jax/_src/scipy/ndimage.py` (`map_coordinates` for orders 0 and 1).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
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

fn sample_1d(data: &[f64], index: isize, mode: &str, cval: f64) -> Result<f64, CoreIrError> {
    let n = data.len() as isize;
    if index >= 0 && index < n {
        return Ok(data[index as usize]);
    }
    match mode {
        "constant" => Ok(cval),
        "nearest" => Ok(data[index.clamp(0, n - 1) as usize]),
        "wrap" => Ok(data[index.rem_euclid(n) as usize]),
        "reflect" => {
            let period = 2 * n;
            let r = index.rem_euclid(period);
            let mapped = if r < n { r } else { period - 1 - r };
            Ok(data[mapped as usize])
        }
        other => Err(value_error(format!(
            "unsupported mode {other:?}; expected 'constant', 'nearest', 'wrap', or 'reflect'"
        ))),
    }
}

/// `jax.scipy.ndimage.map_coordinates` (1-D input, order 0 or 1).
pub fn map_coordinates(
    input: &CoreIrValue,
    coordinates: &CoreIrValue,
    order: i32,
    mode: &str,
    cval: f64,
) -> Result<CoreIrValue, CoreIrError> {
    if order != 0 && order != 1 {
        return Err(not_implemented(format!(
            "scipy.ndimage.map_coordinates only supports order 0 or 1, got {order}"
        )));
    }
    let in_h = host(input)?;
    let coord_h = host(coordinates)?;
    if in_h.shape().len() != 1 {
        return Err(not_implemented(
            "scipy.ndimage.map_coordinates currently supports 1-D inputs",
        ));
    }
    let data = to_f64_vec(in_h);
    let coords = to_f64_vec(coord_h);
    let mut out = Vec::with_capacity(coords.len());

    for &c in &coords {
        if order == 0 {
            let idx = c.round() as isize;
            out.push(sample_1d(&data, idx, mode, cval)?);
        } else {
            let lo = c.floor() as isize;
            let frac = c - lo as f64;
            let v0 = sample_1d(&data, lo, mode, cval)?;
            let v1 = sample_1d(&data, lo + 1, mode, cval)?;
            out.push(v0 * (1.0 - frac) + v1 * frac);
        }
    }

    let dtype = if matches!(in_h.dtype(), DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    };
    let nums: Vec<Num> = out.into_iter().map(Num::F).collect();
    let out_shape = coord_h.shape().to_vec();
    Ok(Arc::new(
        HostArray::from_storage(out_shape, nums_to_storage(&nums, dtype))
            .expect("map_coordinates result shape matches buffer"),
    ) as CoreIrValue)
}

/// 1-D Gaussian filter on `input` with standard deviation `sigma` and boundary `mode`.
pub fn gaussian_filter1d(
    input: &[f64],
    sigma: f64,
    mode: &str,
    cval: f64,
) -> Result<Vec<f64>, CoreIrError> {
    if sigma < 0.0 {
        return Err(value_error("sigma must be non-negative"));
    }
    if input.is_empty() || sigma == 0.0 {
        return Ok(input.to_vec());
    }
    let radius = (4.0 * sigma).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0;
    let denom = 2.0 * sigma * sigma;
    for k in -radius..=radius {
        let w = (-(k as f64 * k as f64) / denom).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    use rayon::prelude::*;
    (0..input.len() as isize)
        .into_par_iter()
        .map(|i| {
            let mut acc = 0.0;
            for (idx, &w) in kernel.iter().enumerate() {
                let k = idx as isize - radius;
                acc += sample_1d(input, i + k, mode, cval)? * w;
            }
            Ok(acc)
        })
        .collect()
}
