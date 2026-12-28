//! Port of `jax/_src/scipy/ndimage.py` (`map_coordinates` for orders 0 and 1).

use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind};
use crate::_src::ndarray_host::NdArrayValue;
use crate::_src::lax::lax::{
    add_p, floor_p, ge_p, lt_p, mul_p, round_p, sub_p,
};
use crate::_src::numpy::lax_numpy::{binary, unary, value_dtype};
use crate::numpy::NumpyOperand;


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
    // Port of `jax/_src/scipy/ndimage.py::_map_coordinates`: interpolate each axis into
    // (index, weight) nodes, fix the indices for `mode`, gather every node combination from the
    // input and combine with the weight products.
    let input_shape = crate::_src::lax::eval::host_shape(input)?;
    if coordinates.len() != input_shape.len() {
        return Err(value_error(format!(
            "coordinates must be a sequence of length input.ndim, but {} != {}",
            coordinates.len(),
            input_shape.len()
        )));
    }
    validate_mode(mode)?;
    if order != 0 && order != 1 {
        return Err(not_implemented(
            "jax.scipy.ndimage.map_coordinates currently requires order<=1",
        ));
    }
    if input_shape.contains(&0) {
        return Err(value_error("map_coordinates cannot sample an empty input"));
    }
    let dtype = value_dtype(input)?;
    let is_int = !matches!(
        dtype.kind(),
        DTypeKind::RealFloating | DTypeKind::ComplexFloating
    );
    let cval_array = ndimage_constant(dtype, cval)?;

    // Broadcast every coordinate to the common coordinate shape, as advanced indexing does.
    let mut coordinate_shape: Vec<usize> = Vec::new();
    for coordinate in coordinates {
        let shape = crate::_src::lax::eval::host_shape(coordinate)?;
        coordinate_shape = crate::_src::ndarray_host::broadcast_shapes(&coordinate_shape, &shape)
            .map_err(|error| value_error(error.to_string()))?;
    }
    let coordinate_shape_i64: Vec<isize> =
        coordinate_shape.iter().map(|&dim| dim as isize).collect();

    // One `(index, weight, validity)` triple per interpolation node and axis.
    struct Node {
        index: CoreIrValue,
        weight: CoreIrValue,
        valid: Option<CoreIrValue>,
    }
    let mut axis_nodes: Vec<Vec<Node>> = Vec::with_capacity(coordinates.len());
    for (coordinate, &size) in coordinates.iter().zip(input_shape.iter()) {
        let coordinate = crate::_src::numpy::lax_numpy::broadcast_to(coordinate, &coordinate_shape)?;
        let mut nodes = Vec::new();
        if order == 0 {
            let rounded = unary(round_p(), &coordinate)?;
            let index = crate::_src::numpy::lax_numpy::astype(&rounded, DType::Int32)?;
            let weight = ndimage_constant(value_dtype(&coordinate)?, 1.0)?;
            nodes.push((index, weight));
        } else {
            let lower = unary(floor_p(), &coordinate)?;
            let upper_weight = binary(sub_p(), &coordinate, &lower)?;
            let lower_weight = binary(
                sub_p(),
                &ndimage_constant(value_dtype(&coordinate)?, 1.0)?,
                &upper_weight,
            )?;
            let lower_index = crate::_src::numpy::lax_numpy::astype(&lower, DType::Int32)?;
            let upper_index = binary(
                add_p(),
                &lower_index,
                &crate::_src::numpy::lax_numpy::astype(
                    &ndimage_constant(DType::Int32, 1.0)?,
                    DType::Int32,
                )?,
            )?;
            nodes.push((lower_index, lower_weight));
            nodes.push((upper_index, upper_weight));
        }
        let mut fixed = Vec::with_capacity(nodes.len());
        for (index, weight) in nodes {
            let valid = if mode == "constant" {
                let zero = ndimage_constant(DType::Int32, 0.0)?;
                let size_bound = ndimage_constant(DType::Int32, size as f64)?;
                let lower_ok = binary(ge_p(), &index, &zero)?;
                let upper_ok = binary(lt_p(), &index, &size_bound)?;
                Some(crate::_src::numpy::ufuncs::logical_and(
                    &lower_ok,
                    &upper_ok,
                )?)
            } else {
                None
            };
            let index = fix_index(index, size, mode)?;
            fixed.push(Node {
                index,
                weight,
                valid,
            });
        }
        axis_nodes.push(fixed);
    }

    // Cartesian product over the per-axis nodes (2^ndim for linear interpolation).
    let mut combinations: Vec<Vec<usize>> = vec![Vec::new()];
    for nodes in &axis_nodes {
        let mut next = Vec::with_capacity(combinations.len() * nodes.len());
        for prefix in &combinations {
            for position in 0..nodes.len() {
                let mut extended = prefix.clone();
                extended.push(position);
                next.push(extended);
            }
        }
        combinations = next;
    }

    let mut terms: Vec<CoreIrValue> = Vec::with_capacity(combinations.len());
    for combination in &combinations {
        let mut stacked: Vec<CoreIrValue> = Vec::with_capacity(combination.len());
        let mut weight = ndimage_constant(
            value_dtype(&axis_nodes[0][combination[0]].weight)?,
            1.0,
        )?;
        let mut all_valid: Option<CoreIrValue> = None;
        for (dim, &position) in combination.iter().enumerate() {
            let node = &axis_nodes[dim][position];
            stacked.push(crate::_src::numpy::lax_numpy::expand_dims(
                &node.index,
                coordinate_shape.len() as isize,
            )?);
            weight = binary(mul_p(), &weight, &node.weight)?;
            if let Some(valid) = &node.valid {
                all_valid = Some(match all_valid {
                    None => valid.clone(),
                    Some(previous) => {
                        crate::_src::numpy::ufuncs::logical_and(&previous, valid)?
                    }
                });
            }
        }
        let index_vector =
            crate::_src::lax::lax::concatenate(&stacked, coordinate_shape.len())?;
        let gathered = gather_nodes(input, &index_vector)?;
        let contribution = match all_valid {
            Some(valid) => crate::_src::numpy::lax_numpy::where_(&valid, &gathered, &cval_array)?,
            None => gathered,
        };
        let weight = crate::_src::numpy::lax_numpy::broadcast_to(&weight, &coordinate_shape)?;
        terms.push(binary(mul_p(), &weight, &contribution)?);
    }
    let mut result = terms.remove(0);
    for term in terms {
        result = binary(add_p(), &result, &term)?;
    }
    let mut result = crate::_src::numpy::lax_numpy::reshape(&result, &coordinate_shape_i64)?;
    if is_int {
        result = unary(round_p(), &result)?;
    }
    crate::_src::numpy::lax_numpy::astype(&result, dtype)
}

/// Gather one element per index vector: `input_arr[indices]` for `indices` of shape `(..., n)`.
fn gather_nodes(input: &CoreIrValue, index_vector: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = crate::_src::lax::eval::host_shape(input)?.len();
    crate::_src::lax::lax::gather(
        input,
        index_vector,
        crate::_src::lax::lax::GatherDimensionNumbers {
            offset_dims: Vec::new(),
            collapsed_slice_dims: (0..rank).collect(),
            start_index_map: (0..rank).collect(),
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
        },
        &vec![1usize; rank],
        crate::_src::lax::lax::GatherScatterMode::Clip,
    )
}

/// `_INDEX_FIXERS[mode]`: map an out-of-range index back into `[0, size)`.
fn fix_index(index: CoreIrValue, size: usize, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    match mode {
        "constant" => Ok(index),
        "nearest" => crate::_src::numpy::lax_numpy::clip(
            &index,
            Some(&ndimage_constant(DType::Int32, 0.0)?),
            Some(&ndimage_constant(DType::Int32, size as f64 - 1.0)?),
        ),
        "wrap" => crate::_src::numpy::ufuncs::remainder(
            &index,
            &ndimage_constant(DType::Int32, size as f64)?,
        ),
        "mirror" => {
            let s = size - 1;
            if s == 0 {
                return crate::_src::numpy::ufuncs::multiply(
                    &index,
                    &ndimage_constant(DType::Int32, 0.0)?,
                );
            }
            let shifted = binary(
                add_p(),
                &index,
                &ndimage_constant(DType::Int32, s as f64)?,
            )?;
            let period = ndimage_constant(DType::Int32, (2 * s) as f64)?;
            let wrapped = crate::_src::numpy::ufuncs::remainder(&shifted, &period)?;
            let offset = binary(
                sub_p(),
                &wrapped,
                &ndimage_constant(DType::Int32, s as f64)?,
            )?;
            crate::_src::numpy::ufuncs::absolute(&offset)
        }
        "reflect" => {
            let doubled = binary(
                add_p(),
                &binary(
                    mul_p(),
                    &index,
                    &ndimage_constant(DType::Int32, 2.0)?,
                )?,
                &ndimage_constant(DType::Int32, 1.0)?,
            )?;
            let mirrored = fix_index(doubled, 2 * size + 1, "mirror")?;
            let shifted = binary(
                sub_p(),
                &mirrored,
                &ndimage_constant(DType::Int32, 1.0)?,
            )?;
            crate::_src::numpy::ufuncs::floor_divide(
                &shifted,
                &ndimage_constant(DType::Int32, 2.0)?,
            )
        }
        other => Err(not_implemented(format!(
            "jax.scipy.ndimage.map_coordinates does not yet support mode {other}."
        ))),
    }
}

/// Rank-0 constant of `dtype`.
fn ndimage_constant(dtype: DType, value: f64) -> Result<CoreIrValue, CoreIrError> {
    let scalar: CoreIrValue = match dtype {
        DType::Float64 => Arc::new(NdArrayValue::from_vec_f64(vec![value])) as CoreIrValue,
        DType::Int64 => Arc::new(NdArrayValue::from_vec_i64(vec![value as i64])) as CoreIrValue,
        DType::Int32 => Arc::new(NdArrayValue::from_vec_i32(vec![value as i32])) as CoreIrValue,
        DType::Bool => Arc::new(NdArrayValue::from_vec_i32(vec![(value != 0.0) as i32]))
            as CoreIrValue,
        _ => Arc::new(NdArrayValue::from_vec_f32(vec![value as f32])) as CoreIrValue,
    };
    let scalar = if matches!(dtype, DType::Bool) {
        crate::_src::numpy::lax_numpy::astype(&scalar, DType::Bool)?
    } else {
        crate::_src::numpy::lax_numpy::astype(&scalar, dtype)?
    };
    crate::_src::numpy::lax_numpy::reshape(&scalar, &[])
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
