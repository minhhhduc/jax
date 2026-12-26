//! Port of `jax/_src/scipy/ndimage.py` (`map_coordinates` for orders 0 and 1).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{
    num_to_f64, nums_to_storage, row_major_strides, storage_to_nums, HostArray, Num,
};
use crate::numpy::NumpyOperand;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn validate_mode(mode: &str) -> Result<(), CoreIrError> {
    if matches!(mode, "constant" | "nearest" | "mirror" | "wrap" | "reflect") {
        Ok(())
    } else {
        Err(not_implemented(format!(
            "jax.scipy.ndimage.map_coordinates does not yet support mode {mode}."
        )))
    }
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

fn fixed_index(index: isize, size: usize, mode: &str) -> Result<(usize, bool), CoreIrError> {
    let n = size as isize;
    if index >= 0 && index < n {
        return Ok((index as usize, true));
    }
    match mode {
        "constant" => Ok((0, false)),
        "nearest" => Ok((index.clamp(0, n - 1) as usize, true)),
        "wrap" => Ok((index.rem_euclid(n) as usize, true)),
        "mirror" => {
            if size == 1 {
                Ok((0, true))
            } else {
                let half_period = n - 1;
                let mapped = (index + half_period).rem_euclid(2 * half_period) - half_period;
                Ok((mapped.unsigned_abs() as usize, true))
            }
        }
        "reflect" => {
            let mirror_size = 2 * n + 1;
            let half_period = mirror_size - 1;
            let mirrored = if half_period == 0 {
                0
            } else {
                ((2 * index + 1 + half_period).rem_euclid(2 * half_period) - half_period)
                    .unsigned_abs()
            };
            Ok(((mirrored as isize - 1).div_euclid(2) as usize, true))
        }
        other => Err(value_error(format!(
            "unsupported mode {other:?}; expected 'constant', 'nearest', 'mirror', 'wrap', or 'reflect'"
        ))),
    }
}

fn sample_1d(data: &[f64], index: isize, mode: &str, cval: f64) -> Result<f64, CoreIrError> {
    let (index, valid) = fixed_index(index, data.len(), mode)?;
    Ok(if valid { data[index] } else { cval })
}

fn sample_nd(
    data: &[f64],
    shape: &[usize],
    strides: &[usize],
    indices: &[isize],
    mode: &str,
    cval: f64,
) -> Result<f64, CoreIrError> {
    let mut flat = 0usize;
    for axis in 0..shape.len() {
        let (index, valid) = fixed_index(indices[axis], shape[axis], mode)?;
        if !valid {
            return Ok(cval);
        }
        flat += index * strides[axis];
    }
    Ok(data[flat])
}

fn interpolate_nd(
    axis: usize,
    choices: &[Vec<(isize, f64)>],
    indices: &mut [isize],
    data: &[f64],
    shape: &[usize],
    strides: &[usize],
    mode: &str,
    cval: f64,
) -> Result<f64, CoreIrError> {
    if axis == choices.len() {
        return Ok(sample_nd(data, shape, strides, indices, mode, cval)?);
    }
    let mut value = 0.0;
    for &(index, weight) in &choices[axis] {
        indices[axis] = index;
        value +=
            weight * interpolate_nd(axis + 1, choices, indices, data, shape, strides, mode, cval)?;
    }
    Ok(value)
}

/// `jax.scipy.ndimage.map_coordinates` for an N-D coordinate sequence.
pub fn map_coordinates_nd<A: NumpyOperand>(
    input: &A,
    coordinates: &[A],
    order: i32,
    mode: &str,
    cval: f64,
) -> A::Output {
    A::finish((|| {
        let input_v = input.core_value()?;
        let coord_vs = coordinates
            .iter()
            .map(NumpyOperand::core_value)
            .collect::<Result<Vec<_>, _>>()?;
        map_coordinates_nd_core(&input_v, &coord_vs, order, mode, cval)
    })())
}

fn map_coordinates_nd_core(
    input: &CoreIrValue,
    coordinates: &[CoreIrValue],
    order: i32,
    mode: &str,
    cval: f64,
) -> Result<CoreIrValue, CoreIrError> {
    let in_h = host(input)?;
    if coordinates.len() != in_h.shape().len() {
        return Err(value_error(format!(
            "coordinates must be a sequence of length input.ndim, but {} != {}",
            coordinates.len(),
            in_h.shape().len()
        )));
    }
    validate_mode(mode)?;
    if order != 0 && order != 1 {
        return Err(not_implemented(
            "jax.scipy.ndimage.map_coordinates currently requires order<=1",
        ));
    }
    if in_h.shape().contains(&0) {
        return Err(value_error("map_coordinates cannot sample an empty input"));
    }
    let coordinate_arrays = coordinates
        .iter()
        .map(host)
        .collect::<Result<Vec<_>, _>>()?;
    let mut coordinate_shape = Vec::new();
    for array in &coordinate_arrays {
        coordinate_shape = crate::_src::host_array::broadcast_shapes(&coordinate_shape, array.shape())
            .map_err(|e| value_error(e.to_string()))?;
    }
    let is_int = matches!(
        in_h.dtype(),
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
            | DType::Bool
    );
    let effective_cval = if is_int && mode == "constant" {
        if matches!(in_h.dtype(), DType::Bool) {
            if cval != 0.0 { 1.0 } else { 0.0 }
        } else {
            cval.trunc()
        }
    } else {
        cval
    };
    let data = to_f64_vec(in_h);
    let coordinate_values: Vec<Vec<f64>> = coordinate_arrays
        .iter()
        .map(|array| {
            let bcast = array
                .broadcast_to(&coordinate_shape)
                .map_err(|e| value_error(e.to_string()))?;
            Ok(to_f64_vec(&bcast))
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let strides = row_major_strides(in_h.shape());
    let output_size = coordinate_shape.iter().product::<usize>();
    let mut output = Vec::with_capacity(output_size);
    for flat in 0..output_size {
        let choices: Vec<Vec<(isize, f64)>> = coordinate_values
            .iter()
            .map(|values| {
                let coordinate = values[flat];
                if order == 0 {
                    vec![(coordinate.round() as isize, 1.0)]
                } else {
                    let lower = coordinate.floor();
                    let upper_weight = coordinate - lower;
                    vec![
                        (lower as isize, 1.0 - upper_weight),
                        (lower as isize + 1, upper_weight),
                    ]
                }
            })
            .collect();
        output.push(interpolate_nd(
            0,
            &choices,
            &mut vec![0; in_h.shape().len()],
            &data,
            in_h.shape(),
            &strides,
            mode,
            effective_cval,
        )?);
    }
    let output_dtype = in_h.dtype();
    if is_int {
        for value in &mut output {
            *value = value.round();
        }
    }
    let nums: Vec<Num> = output.into_iter().map(Num::F).collect();
    Ok(Arc::new(
        HostArray::from_storage(coordinate_shape, nums_to_storage(&nums, output_dtype))
            .expect("map_coordinates result shape matches buffer"),
    ) as CoreIrValue)
}

/// `jax.scipy.ndimage.map_coordinates` compatibility wrapper for 1-D callers.
pub fn map_coordinates<A: NumpyOperand + ?Sized, C: NumpyOperand + ?Sized>(
    input: &A,
    coordinates: &C,
    order: i32,
    mode: &str,
    cval: f64,
) -> A::Output {
    A::finish((|| {
        map_coordinates_nd_core(
            &input.core_value()?,
            &[coordinates.core_value()?],
            order,
            mode,
            cval,
        )
    })())
}

/// 1-D Gaussian filter on `input` with standard deviation `sigma` and boundary `mode`.
pub fn gaussian_filter1d(
    input: &[f64],
    sigma: f64,
    mode: &str,
    cval: f64,
) -> Result<Vec<f64>, CoreIrError> {
    validate_mode(mode)?;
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
    let mut out = Vec::with_capacity(input.len());
    for i in 0..input.len() as isize {
        let mut acc = 0.0;
        for (idx, &w) in kernel.iter().enumerate() {
            let k = idx as isize - radius;
            acc += sample_1d(input, i + k, mode, cval)? * w;
        }
        out.push(acc);
    }
    Ok(out)
}
