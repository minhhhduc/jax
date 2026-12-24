//! Shape, indexing, and orchestration helpers from jax/_src/numpy/lax_numpy.py.

use super::array_creation::{full, zeros};
use super::indexing::take;
use super::reductions::sum;
use super::ufuncs::{add, equal, greater_equal, less_equal};
use crate::_src::core::{
    CoreIrError, CoreIrValue, JaxprParams, PrimitiveRef, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostScalar};
use crate::_src::interpreters::partial_eval::DynamicJaxprTracer;
use crate::_src::lax::eval::{aval_shape, eval_primitive_host};
use crate::_src::lax::lax;
use crate::_src::tree_util::{RustTreeTuple, RustTreeValue};
use num_bigint::BigInt;

pub(crate) fn shape_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub(crate) fn parameter(name: &str, value: CoreIrValue) -> (String, CoreIrValue) {
    (name.to_owned(), value)
}

pub(crate) fn int_tuple(values: &[usize]) -> CoreIrValue {
    std::sync::Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|value| std::sync::Arc::new(BigInt::from(*value)) as RustTreeValue)
            .collect(),
    ))
}

pub(crate) fn isize_tuple(values: &[isize]) -> CoreIrValue {
    std::sync::Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|value| std::sync::Arc::new(BigInt::from(*value)) as RustTreeValue)
            .collect(),
    ))
}

pub(crate) fn params(entries: Vec<(String, CoreIrValue)>) -> JaxprParams {
    std::sync::Arc::new(std::sync::RwLock::new(entries.into_iter().collect()))
}

pub(crate) fn apply(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    parameters: JaxprParams,
) -> Result<CoreIrValue, CoreIrError> {
    let mut out = eval_primitive_host(primitive, args, parameters)?;
    if out.len() != 1 {
        return Err(shape_error(format!(
            "{} returned {} results but one was expected",
            primitive.name().map_err(CoreIrError::Source)?,
            out.len()
        )));
    }
    Ok(out.pop().expect("one result"))
}

pub(crate) fn unary(primitive: &PrimitiveRef, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    apply(primitive, std::slice::from_ref(x), JaxprParams::default())
}

pub(crate) fn binary(
    primitive: &PrimitiveRef,
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) || is_dynamic_tracer(y) {
        let x_shape = host_shape(x)?;
        let y_shape = host_shape(y)?;
        if x_shape != y_shape {
            let target = broadcast_shapes(&[x_shape.as_slice(), y_shape.as_slice()])?;
            let x_b = if x_shape == target {
                x.clone()
            } else {
                broadcast_to(x, &target)?
            };
            let y_b = if y_shape == target {
                y.clone()
            } else {
                broadcast_to(y, &target)?
            };
            return apply(primitive, &[x_b, y_b], JaxprParams::default());
        }
    }
    apply(primitive, &[x.clone(), y.clone()], JaxprParams::default())
}

pub(crate) fn is_dynamic_tracer(value: &CoreIrValue) -> bool {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<DynamicJaxprTracer>()
        .is_some()
}

pub(crate) fn canonicalize_axis(axis: isize, rank: usize) -> Result<usize, CoreIrError> {
    let rank_i = rank as isize;
    let axis = if axis < 0 { axis + rank_i } else { axis };
    if axis < 0 || axis >= rank_i {
        return Err(shape_error(format!(
            "axis {axis} is out of bounds for array of dimension {rank}"
        )));
    }
    Ok(axis as usize)
}

fn canonicalize_permutation(axes: &[isize], rank: usize) -> Result<Vec<usize>, CoreIrError> {
    if axes.len() != rank {
        return Err(shape_error(format!(
            "transpose axes length {} does not match rank {rank}",
            axes.len()
        )));
    }
    let mut permutation = Vec::with_capacity(rank);
    let mut seen = vec![false; rank];
    for &axis in axes {
        let axis = canonicalize_axis(axis, rank)?;
        if seen[axis] {
            return Err(shape_error("transpose axes must be a permutation"));
        }
        seen[axis] = true;
        permutation.push(axis);
    }
    Ok(permutation)
}

pub(crate) fn host_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    if let Some(array) = (&**value as &dyn std::any::Any).downcast_ref::<HostArray>() {
        return Ok(array.shape().to_vec());
    }
    if let Some(tracer) = (&**value as &dyn std::any::Any).downcast_ref::<DynamicJaxprTracer>() {
        return aval_shape(&tracer.aval());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "numpy host operations require a host array operand",
    )))
}

pub(crate) fn value_dtype(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    if let Some(array) = (&**value as &dyn std::any::Any).downcast_ref::<HostArray>() {
        return Ok(array.dtype());
    }
    if let Some(tracer) = (&**value as &dyn std::any::Any).downcast_ref::<DynamicJaxprTracer>() {
        return tracer
            .aval()
            .comparison()
            .map(|cmp| cmp.dtype)
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "numpy operations require a shaped abstract value",
                ))
            });
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "numpy host operations require a host array operand",
    )))
}

pub(crate) fn host_array(value: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "numpy host operations require a host array operand",
            ))
        })
}

pub(crate) fn bound_scalar(dtype: DType, lower: bool) -> Result<CoreIrValue, CoreIrError> {
    match dtype.kind() {
        crate::_src::dtypes::DTypeKind::RealFloating
        | crate::_src::dtypes::DTypeKind::ComplexFloating => {
            let value = if lower {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            let scalar: CoreIrValue = std::sync::Arc::new(
                HostArray::scalar(HostScalar::F64(value))
                    .map_err(|error| shape_error(error.to_string()))?,
            ) as CoreIrValue;
            astype(&scalar, dtype)
        }
        _ => {
            let info = crate::_src::host_array::integer_info(dtype)
                .map_err(|error| shape_error(error.to_string()))?;
            let value = if lower { info.min } else { info.max };
            let scalar: CoreIrValue = std::sync::Arc::new(
                HostArray::scalar(HostScalar::I64(value as i64))
                    .map_err(|error| shape_error(error.to_string()))?,
            ) as CoreIrValue;
            astype(&scalar, dtype)
        }
    }
}

fn scalar_i32(value: i32) -> Result<CoreIrValue, CoreIrError> {
    full(&[], HostScalar::I64(value as i64))
}

fn iota_2d(rows: usize, columns: usize, dimension: usize) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::lax::lax::iota(DType::Int32, &[rows, columns], dimension)
}

fn index_grids(rows: usize, columns: usize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    Ok((iota_2d(rows, columns, 0)?, iota_2d(rows, columns, 1)?))
}

fn zeros_like_array(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    zeros(&shape, host_array(x)?.dtype())
}

pub fn reshape(x: &CoreIrValue, new_shape: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    apply(
        lax::reshape_p(),
        std::slice::from_ref(x),
        params(vec![parameter("new_sizes", isize_tuple(new_shape))]),
    )
}

pub fn transpose(x: &CoreIrValue, axes: Option<&[isize]>) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let permutation: Vec<usize> = match axes {
        None => (0..shape.len()).rev().collect(),
        Some(axes) => canonicalize_permutation(axes, shape.len())?,
    };
    apply(
        lax::transpose_p(),
        std::slice::from_ref(x),
        params(vec![parameter("permutation", int_tuple(&permutation))]),
    )
}

pub fn squeeze(x: &CoreIrValue, axis: Option<&[isize]>) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let dims: Vec<usize> = match axis {
        None => shape
            .iter()
            .enumerate()
            .filter_map(|(index, &size)| (size == 1).then_some(index))
            .collect(),
        Some(axes) => {
            let mut dims = Vec::with_capacity(axes.len());
            let mut seen = vec![false; shape.len()];
            for value in axes {
                let axis = canonicalize_axis(*value, shape.len())?;
                if seen[axis] {
                    return Err(shape_error("squeeze axes must be unique"));
                }
                seen[axis] = true;
                if shape[axis] != 1 {
                    return Err(shape_error(format!(
                        "cannot select an axis to squeeze out which has size not equal to one, \
                         got shape={shape:?} and dimensions={axes:?}"
                    )));
                }
                dims.push(axis);
            }
            dims
        }
    };
    apply(
        lax::squeeze_p(),
        std::slice::from_ref(x),
        params(vec![parameter("dimensions", int_tuple(&dims))]),
    )
}

pub fn expand_dims(x: &CoreIrValue, axis: isize) -> Result<CoreIrValue, CoreIrError> {
    let mut shape = host_shape(x)?;
    let rank = shape.len();
    let axis = canonicalize_axis(axis, rank + 1)?;
    shape.insert(axis, 1);
    apply(
        lax::reshape_p(),
        std::slice::from_ref(x),
        params(vec![parameter("new_sizes", int_tuple(&shape))]),
    )
}

pub fn broadcast_to(x: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let in_shape = host_shape(x)?;
    if in_shape.len() > shape.len() {
        return Err(shape_error(format!(
            "cannot broadcast array with shape {in_shape:?} to a shape with fewer dimensions {shape:?}"
        )));
    }
    for (index, &dim) in in_shape.iter().enumerate() {
        let target = shape[shape.len() - in_shape.len() + index];
        if dim != target && dim != 1 {
            return Err(shape_error(format!(
                "cannot broadcast array with shape {in_shape:?} to shape {shape:?}"
            )));
        }
    }
    let dims: Vec<usize> = (shape.len() - in_shape.len()..shape.len()).collect();
    apply(
        lax::broadcast_in_dim_p(),
        std::slice::from_ref(x),
        params(vec![
            parameter("shape", int_tuple(shape)),
            parameter("broadcast_dimensions", int_tuple(&dims)),
        ]),
    )
}

pub fn concatenate(arrays: &[CoreIrValue], axis: isize) -> Result<CoreIrValue, CoreIrError> {
    if arrays.is_empty() {
        return Err(shape_error(
            "concatenate requires a non-empty sequence of arrays",
        ));
    }
    let shape = host_shape(&arrays[0])?;
    let axis = canonicalize_axis(axis, shape.len())?;
    for array in &arrays[1..] {
        let other = host_shape(array)?;
        if other.len() != shape.len()
            || other
                .iter()
                .enumerate()
                .any(|(dimension, &size)| dimension != axis && size != shape[dimension])
        {
            return Err(shape_error(format!(
                "all input arrays must have the same shape except along axis {axis}"
            )));
        }
    }
    apply(
        lax::concatenate_p(),
        arrays,
        params(vec![parameter(
            "dimension",
            std::sync::Arc::new(BigInt::from(axis)) as CoreIrValue,
        )]),
    )
}

pub fn stack(arrays: &[CoreIrValue], axis: isize) -> Result<CoreIrValue, CoreIrError> {
    if arrays.is_empty() {
        return Err(shape_error("stack requires a non-empty sequence of arrays"));
    }
    let mut expanded = Vec::with_capacity(arrays.len());
    for array in arrays {
        expanded.push(expand_dims(array, axis)?);
    }
    let rank = host_shape(&expanded[0])?.len();
    let axis = canonicalize_axis(axis, rank)?;
    concatenate(&expanded, axis as isize)
}

pub fn astype(x: &CoreIrValue, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    apply(
        lax::convert_element_type_p(),
        std::slice::from_ref(x),
        params(vec![parameter(
            "new_dtype",
            std::sync::Arc::new(dtype) as CoreIrValue,
        )]),
    )
}

pub fn select(
    condlist: &[CoreIrValue],
    choicelist: &[CoreIrValue],
    default: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    if condlist.len() != choicelist.len() {
        return Err(shape_error(
            "select requires the same number of conditions and choices",
        ));
    }
    if condlist.is_empty() {
        return Ok(default.clone());
    }
    let mut result = default.clone();
    for (condition, choice) in condlist.iter().zip(choicelist.iter()).rev() {
        result = where_(condition, choice, &result)?;
    }
    Ok(result)
}

pub fn where_(
    predicate: &CoreIrValue,
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    apply(
        lax::select_p(),
        &[predicate.clone(), x.clone(), y.clone()],
        JaxprParams::default(),
    )
}

pub fn clip(
    x: &CoreIrValue,
    min: Option<&CoreIrValue>,
    max: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    if min.is_none() && max.is_none() {
        return Err(shape_error("clip requires at least one of a_min or a_max"));
    }
    let dtype = value_dtype(x)?;
    let min_owned;
    let min = match min {
        Some(min) => min,
        None => {
            min_owned = bound_scalar(dtype, true)?;
            &min_owned
        }
    };
    let max_owned;
    let max = match max {
        Some(max) => max,
        None => {
            max_owned = bound_scalar(dtype, false)?;
            &max_owned
        }
    };
    apply(
        lax::clamp_p(),
        &[x.clone(), min.clone(), max.clone()],
        JaxprParams::default(),
    )
}

pub fn pad(
    x: &CoreIrValue,
    pad_width: &[(isize, isize)],
    constant_value: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    if pad_width.len() != rank {
        return Err(shape_error(format!(
            "pad_width must have one (before, after) pair per dimension, got {} pairs for rank {rank}",
            pad_width.len()
        )));
    }
    let config: Vec<(isize, isize, isize)> = pad_width
        .iter()
        .map(|(before, after)| (*before, *after, 0))
        .collect();
    crate::_src::lax::lax::pad(x, constant_value, &config)
}

pub fn eye(size: usize, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let rows = crate::_src::lax::lax::iota(DType::Int32, &[size, size], 0)?;
    let columns = crate::_src::lax::lax::iota(DType::Int32, &[size, size], 1)?;
    let equal = crate::_src::lax::lax::eq(&rows, &columns)?;
    astype(&equal, dtype)
}

pub fn ravel(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    reshape(x, &[-1])
}

pub fn swapaxes(x: &CoreIrValue, axis1: isize, axis2: isize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let rank = shape.len();
    let first = canonicalize_axis(axis1, rank)?;
    let second = canonicalize_axis(axis2, rank)?;
    let mut permutation: Vec<isize> = (0..rank as isize).collect();
    permutation.swap(first, second);
    transpose(x, Some(&permutation))
}

pub fn moveaxis(
    x: &CoreIrValue,
    source: isize,
    destination: isize,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let rank = shape.len();
    let source = canonicalize_axis(source, rank)?;
    let destination = canonicalize_axis(destination, rank)?;
    let mut order: Vec<usize> = (0..rank).collect();
    let moved = order.remove(source);
    order.insert(destination, moved);
    let permutation: Vec<isize> = order.into_iter().map(|axis| axis as isize).collect();
    transpose(x, Some(&permutation))
}

pub fn repeat(
    x: &CoreIrValue,
    repeats: usize,
    axis: Option<isize>,
) -> Result<CoreIrValue, CoreIrError> {
    if repeats == 0 {
        return Err(shape_error("repeats may not be zero"));
    }
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let shape = host_shape(&source)?;
    let rank = shape.len();
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let mut indices: Vec<i64> = Vec::with_capacity(shape[axis] * repeats);
    for index in 0..shape[axis] {
        for _ in 0..repeats {
            indices.push(index as i64);
        }
    }
    take(&source, &indices, Some(axis as isize))
}

pub fn tile(x: &CoreIrValue, reps: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    if reps.is_empty() {
        return Ok(x.clone());
    }
    let mut shape = host_shape(x)?;
    let mut current = x.clone();
    if shape.len() < reps.len() {
        let mut padded = vec![1usize; reps.len() - shape.len()];
        padded.extend_from_slice(&shape);
        current = reshape(
            &current,
            &padded.iter().map(|dim| *dim as isize).collect::<Vec<_>>(),
        )?;
        shape = padded;
    } else if shape.len() > reps.len() {
        let mut full_reps = vec![1usize; shape.len() - reps.len()];
        full_reps.extend_from_slice(reps);
        return tile(&current, &full_reps);
    }
    for (axis, &rep) in reps.iter().enumerate() {
        if rep == 0 {
            let mut zero_shape = shape.clone();
            zero_shape[axis] = 0;
            current = zeros(&zero_shape, host_array(&current)?.dtype())?;
            shape = zero_shape;
            continue;
        }
        if rep == 1 {
            continue;
        }
        // Insert a unit axis, broadcast the copy count into it, then merge both
        // axes so the original elements repeat with the source stride.
        let mut expanded = shape.clone();
        expanded.insert(axis, 1);
        current = reshape(
            &current,
            &expanded.iter().map(|dim| *dim as isize).collect::<Vec<_>>(),
        )?;
        let mut target = shape.clone();
        target.insert(axis, rep);
        let dims: Vec<usize> = (0..expanded.len()).collect();
        current = crate::_src::lax::lax::broadcast_in_dim(&current, &target, &dims)?;
        let mut merged = target.clone();
        merged[axis] = rep * shape[axis];
        merged.remove(axis + 1);
        current = reshape(
            &current,
            &merged.iter().map(|dim| *dim as isize).collect::<Vec<_>>(),
        )?;
        shape = merged;
    }
    Ok(current)
}

pub fn argmax(
    x: &CoreIrValue,
    axis: Option<isize>,
    index_dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let axis = axis.unwrap_or(0);
    crate::_src::lax::lax::argmax(&source, axis, index_dtype)
}

pub fn argmin(
    x: &CoreIrValue,
    axis: Option<isize>,
    index_dtype: DType,
) -> Result<CoreIrValue, CoreIrError> {
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let axis = axis.unwrap_or(0);
    crate::_src::lax::lax::argmin(&source, axis, index_dtype)
}

pub fn atleast_1d(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if host_shape(x)?.is_empty() {
        reshape(x, &[1])
    } else {
        Ok(x.clone())
    }
}

pub fn atleast_2d(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    match shape.len() {
        0 => reshape(x, &[1, 1]),
        1 => reshape(x, &[1, shape[0] as isize]),
        _ => Ok(x.clone()),
    }
}

pub fn atleast_3d(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    match shape.len() {
        0 => reshape(x, &[1, 1, 1]),
        1 => reshape(x, &[1, shape[0] as isize, 1]),
        2 => reshape(x, &[shape[0] as isize, shape[1] as isize, 1]),
        _ => Ok(x.clone()),
    }
}

pub fn hstack(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if arrays.is_empty() {
        return Err(shape_error(
            "hstack requires a non-empty sequence of arrays",
        ));
    }
    let mut promoted = Vec::with_capacity(arrays.len());
    let mut rank = 1usize;
    for array in arrays {
        let value = atleast_1d(array)?;
        rank = rank.max(host_shape(&value)?.len());
        promoted.push(value);
    }
    let axis = if rank == 1 { 0 } else { 1 } as isize;
    if rank > 1 {
        for value in &mut promoted {
            let shape = host_shape(value)?;
            if shape.len() == 1 {
                *value = expand_dims(value, 0)?;
            }
        }
    }
    concatenate(&promoted, axis)
}

pub fn vstack(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if arrays.is_empty() {
        return Err(shape_error(
            "vstack requires a non-empty sequence of arrays",
        ));
    }
    let promoted: Vec<CoreIrValue> = arrays.iter().map(atleast_2d).collect::<Result<_, _>>()?;
    concatenate(&promoted, 0)
}

pub fn triu(x: &CoreIrValue, k: isize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.len() != 2 {
        return Err(shape_error("triu requires a 2-D array"));
    }
    let (rows, columns) = index_grids(shape[0], shape[1])?;
    let offset = scalar_i32(k as i32)?;
    let threshold = add(&rows, &offset)?;
    let mask = greater_equal(&columns, &threshold)?;
    crate::_src::lax::lax::select(&mask, x, &zeros_like_array(x)?)
}

pub fn tril(x: &CoreIrValue, k: isize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.len() != 2 {
        return Err(shape_error("tril requires a 2-D array"));
    }
    let (rows, columns) = index_grids(shape[0], shape[1])?;
    let offset = scalar_i32(k as i32)?;
    let threshold = add(&rows, &offset)?;
    let mask = less_equal(&columns, &threshold)?;
    crate::_src::lax::lax::select(&mask, x, &zeros_like_array(x)?)
}

pub fn trace(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.len() != 2 {
        return Err(shape_error("trace requires a 2-D array"));
    }
    let diagonal = diag(x, 0)?;
    sum(&diagonal, None, false)
}

pub fn diag(x: &CoreIrValue, k: isize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    match shape.len() {
        1 => {
            let size = shape[0] + k.unsigned_abs();
            let (rows, columns) = index_grids(size, size)?;
            let offset = scalar_i32(k as i32)?;
            let mask = if k >= 0 {
                equal(&add(&rows, &offset)?, &columns)?
            } else {
                equal(&rows, &add(&columns, &scalar_i32(-(k as i32))?)?)?
            };
            // Pad the vector to `size` along the diagonal's axis so the
            // broadcast can stretch it across both dimensions.
            let zero = zeros(&[], host_array(x)?.dtype())?;
            let padding = k.unsigned_abs() as isize;
            let (padded, dims) = if k >= 0 {
                (pad(x, &[(0, padding)], &zero)?, vec![0])
            } else {
                (pad(x, &[(0, padding)], &zero)?, vec![1])
            };
            let values = crate::_src::lax::lax::broadcast_in_dim(&padded, &[size, size], &dims)?;
            let zeros_grid = zeros(&[size, size], host_array(x)?.dtype())?;
            crate::_src::lax::lax::select(&mask, &values, &zeros_grid)
        }
        2 => {
            let (rows, columns) = (shape[0], shape[1]);
            let length = if k >= 0 {
                columns.saturating_sub(k as usize).min(rows)
            } else {
                let offset = k.unsigned_abs();
                rows.saturating_sub(offset).min(columns)
            };
            if length == 0 {
                return zeros(&[0], host_array(x)?.dtype());
            }
            let (row_start, column_start) = if k >= 0 {
                (0, k as usize)
            } else {
                (k.unsigned_abs(), 0)
            };
            let trimmed = crate::_src::lax::lax::slice(
                x,
                &[row_start, column_start],
                &[row_start + length, column_start + length],
                None,
            )?;
            let mask = eye(length, DType::Bool)?;
            let zeros_grid = zeros(&[length, length], host_array(x)?.dtype())?;
            let masked = crate::_src::lax::lax::select(&mask, &trimmed, &zeros_grid)?;
            sum(&masked, Some(&[1]), false)
        }
        _ => Err(shape_error("diag requires a 1-D or 2-D array")),
    }
}

/// `jnp.flipud`: reverse the order of elements along axis 0 (up/down).
pub fn flipud(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    if rank < 1 {
        return Err(shape_error("flipud requires at least a 1-D array"));
    }
    super::indexing::flip(x, Some(&[0]))
}

/// `jnp.fliplr`: reverse the order of elements along axis 1 (left/right).
pub fn fliplr(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    if rank < 2 {
        return Err(shape_error("fliplr requires at least a 2-D array"));
    }
    super::indexing::flip(x, Some(&[1]))
}

/// `jnp.diagflat`: create a 2-D array with the flattened input as a diagonal.
pub fn diagflat(x: &CoreIrValue, k: isize) -> Result<CoreIrValue, CoreIrError> {
    let flat = ravel(x)?;
    diag(&flat, k)
}

/// `jnp.tri`: array with ones at and below the given diagonal and zeros elsewhere.
pub fn tri(n: usize, m: Option<usize>, k: isize, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let cols = m.unwrap_or(n);
    let ones_mat = super::array_creation::ones(&[n, cols], dtype)?;
    tril(&ones_mat, k)
}

/// `jnp.row_stack`: stack arrays in sequence vertically (alias for `vstack`).
pub fn row_stack(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    vstack(arrays)
}

/// `jnp.column_stack`: stack 1-D arrays as columns into a 2-D array.
pub fn column_stack(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    let cols: Result<Vec<CoreIrValue>, CoreIrError> = arrays
        .iter()
        .map(|a| {
            let shape = host_shape(a)?;
            if shape.len() == 1 {
                reshape(a, &[shape[0] as isize, 1])
            } else {
                atleast_2d(a)
            }
        })
        .collect();
    hstack(&cols?)
}

/// `jnp.dstack`: stack arrays in sequence depth-wise (along third axis).
pub fn dstack(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    let promoted: Result<Vec<CoreIrValue>, CoreIrError> =
        arrays.iter().map(atleast_3d).collect();
    concatenate(&promoted?, 2)
}

/// `jnp.rot90`: rotate an array by 90 degrees in the plane specified by `(axis0, axis1)`.
pub fn rot90(
    m: &CoreIrValue,
    k: isize,
    axes: (isize, isize),
) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(m)?.len();
    if rank < 2 {
        return Err(shape_error("Input must >= 2-d."));
    }
    let ax0 = canonicalize_axis(axes.0, rank)?;
    let ax1 = canonicalize_axis(axes.1, rank)?;
    if ax0 == ax1 {
        return Err(shape_error("Axes must be different."));
    }
    let steps = k.rem_euclid(4);
    if steps == 0 {
        return Ok(m.clone());
    }
    if steps == 2 {
        return super::indexing::flip(m, Some(&[ax0 as isize, ax1 as isize]));
    }
    if steps == 1 {
        let flipped = super::indexing::flip(m, Some(&[ax1 as isize]))?;
        swapaxes(&flipped, ax0 as isize, ax1 as isize)
    } else {
        let swapped = swapaxes(m, ax0 as isize, ax1 as isize)?;
        super::indexing::flip(&swapped, Some(&[ax1 as isize]))
    }
}

/// `jnp.split`: split an array into `sections` equal sub-arrays along `axis`.
pub fn split(
    ary: &CoreIrValue,
    sections: usize,
    axis: isize,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if sections == 0 {
        return Err(shape_error("array split does not result in an equal division"));
    }
    let shape = host_shape(ary)?;
    let ax = canonicalize_axis(axis, shape.len())?;
    let dim = shape[ax];
    if !dim.is_multiple_of(sections) {
        return Err(shape_error("array split does not result in an equal division"));
    }
    let size = dim / sections;
    let mut out = Vec::with_capacity(sections);
    for i in 0..sections {
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        starts[ax] = i * size;
        limits[ax] = (i + 1) * size;
        out.push(crate::_src::lax::lax::slice(ary, &starts, &limits, None)?);
    }
    Ok(out)
}

/// `jnp.vsplit`: split an array vertically (along axis 0).
pub fn vsplit(ary: &CoreIrValue, sections: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if host_shape(ary)?.len() < 2 {
        return Err(shape_error("vsplit only works on arrays of 2 or more dimensions"));
    }
    split(ary, sections, 0)
}

/// `jnp.hsplit`: split an array horizontally (along axis 1 for >=2-D, axis 0 for 1-D).
pub fn hsplit(ary: &CoreIrValue, sections: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let rank = host_shape(ary)?.len();
    if rank == 0 {
        return Err(shape_error("hsplit only works on arrays of 1 or more dimensions"));
    }
    let axis = if rank == 1 { 0 } else { 1 };
    split(ary, sections, axis)
}

/// `jnp.dsplit`: split an array along the 3rd axis (depth).
pub fn dsplit(ary: &CoreIrValue, sections: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if host_shape(ary)?.len() < 3 {
        return Err(shape_error("dsplit only works on arrays of 3 or more dimensions"));
    }
    split(ary, sections, 2)
}

/// `jnp.append`: append values to the end of an array (flattening if `axis` is `None`).
pub fn append(
    arr: &CoreIrValue,
    values: &CoreIrValue,
    axis: Option<isize>,
) -> Result<CoreIrValue, CoreIrError> {
    match axis {
        None => concatenate(&[ravel(arr)?, ravel(values)?], 0),
        Some(ax) => concatenate(&[arr.clone(), values.clone()], ax),
    }
}

/// `jnp.matrix_transpose`: transposes the last two axes of `x`.
pub fn matrix_transpose(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(x)?.len();
    if rank < 2 {
        return Err(shape_error("matrix_transpose requires at least a 2-D array"));
    }
    swapaxes(x, (rank - 1) as isize, (rank - 2) as isize)
}

/// `jnp.broadcast_shapes`: computes the NumPy-broadcasted output shape of `shapes`.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>, CoreIrError> {
    let max_rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; max_rank];
    for &shape in shapes {
        let offset = max_rank - shape.len();
        for (i, &dim) in shape.iter().enumerate() {
            let cur = out[offset + i];
            if cur == 1 {
                out[offset + i] = dim;
            } else if dim != 1 && dim != cur {
                return Err(shape_error(format!(
                    "Incompatible shapes for broadcasting: {cur} vs {dim}"
                )));
            }
        }
    }
    Ok(out)
}

/// `jnp.rollaxis`: roll the specified axis backwards until it lies in `start`.
pub fn rollaxis(a: &CoreIrValue, axis: isize, start: isize) -> Result<CoreIrValue, CoreIrError> {
    let rank = host_shape(a)?.len();
    let ax = canonicalize_axis(axis, rank)?;
    let st = if start < 0 {
        let s = rank as isize + start;
        if s < 0 {
            return Err(shape_error(format!(
                "start {start} is out of bounds for array of dimension {rank}"
            )));
        }
        s as usize
    } else {
        start as usize
    };
    if st > rank {
        return Err(shape_error(format!(
            "start {start} is out of bounds for array of dimension {rank}"
        )));
    }
    if st == ax {
        return Ok(a.clone());
    }
    let dest = if ax < st { st - 1 } else { st };
    moveaxis(a, ax as isize, dest as isize)
}

/// `jnp.ndim`: return the number of dimensions of an array.
pub fn ndim(a: &CoreIrValue) -> Result<usize, CoreIrError> {
    Ok(host_shape(a)?.len())
}

/// `jnp.shape`: return the shape of an array.
pub fn shape(a: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    host_shape(a)
}

/// `jnp.size`: return the number of elements along a given axis (or total if `None`).
pub fn size(a: &CoreIrValue, axis: Option<isize>) -> Result<usize, CoreIrError> {
    let s = host_shape(a)?;
    match axis {
        None => Ok(s.iter().product()),
        Some(ax) => Ok(s[canonicalize_axis(ax, s.len())?]),
    }
}

/// `jnp.average`: compute the (optionally weighted) average along the specified axis.
pub fn average(
    a: &CoreIrValue,
    axis: Option<&[isize]>,
    weights: Option<&CoreIrValue>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    match weights {
        None => super::reductions::mean(a, axis, keepdims),
        Some(w) => {
            let num = super::reductions::sum(&super::ufuncs::multiply(a, w)?, axis, keepdims)?;
            let den = super::reductions::sum(w, axis, keepdims)?;
            super::ufuncs::true_divide(&num, &den)
        }
    }
}

/// `jnp.isclose`: returns a boolean array where `|a - b| <= atol + rtol * |b|`.
pub fn isclose(
    a: &CoreIrValue,
    b: &CoreIrValue,
    rtol: f32,
    atol: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let diff = super::ufuncs::abs(&super::ufuncs::subtract(a, b)?)?;
    let rtol_s = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(rtol))?;
    let atol_s = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(atol))?;
    let tol = super::ufuncs::add(&atol_s, &super::ufuncs::multiply(&rtol_s, &super::ufuncs::abs(b)?)?)?;
    super::ufuncs::less_equal(&diff, &tol)
}

/// `jnp.allclose`: returns true if two arrays are element-wise equal within a tolerance.
pub fn allclose(
    a: &CoreIrValue,
    b: &CoreIrValue,
    rtol: f32,
    atol: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let close = isclose(a, b, rtol, atol)?;
    super::reductions::all(&close, None, false)
}

/// `jnp.signbit`: returns element-wise `True` where `x < 0`.
pub fn signbit(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    super::ufuncs::less(x, &zero)
}

/// `jnp.sinc`: normalized sinc function `sin(pi * x) / (pi * x)` with `sinc(0) = 1`.
pub fn sinc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let pi = super::array_creation::full(
        &[],
        crate::_src::host_array::HostScalar::F32(std::f32::consts::PI),
    )?;
    let one = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(1.0))?;
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    let is_zero = super::ufuncs::equal(x, &zero)?;
    let safe_x = where_(&is_zero, &one, x)?;
    let pix = super::ufuncs::multiply(&pi, &safe_x)?;
    let ratio = super::ufuncs::true_divide(&super::ufuncs::sin(&pix)?, &pix)?;
    where_(&is_zero, &one, &ratio)
}

/// `jnp.heaviside`: Heaviside step function `0` for `x1 < 0`, `x2` for `x1 == 0`, `1` for `x1 > 0`.
pub fn heaviside(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    let one = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(1.0))?;
    let is_neg = super::ufuncs::less(x1, &zero)?;
    let is_zero = super::ufuncs::equal(x1, &zero)?;
    let non_neg = where_(&is_zero, x2, &one)?;
    where_(&is_neg, &zero, &non_neg)
}

/// `jnp.copysign`: change the sign of `x1` to that of `x2`, element-wise.
pub fn copysign(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let mag = super::ufuncs::abs(x1)?;
    let neg_mag = super::ufuncs::negative(&mag)?;
    where_(&signbit(x2)?, &neg_mag, &mag)
}

/// `jnp.fix` / `jnp.trunc`: round to nearest integer towards zero.
pub fn fix(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    let is_non_neg = super::ufuncs::greater_equal(x, &zero)?;
    where_(&is_non_neg, &super::ufuncs::floor(x)?, &super::ufuncs::ceil(x)?)
}

pub fn trunc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fix(x)
}

/// `jnp.round` / `jnp.around`: evenly round to the given number of decimals.
pub fn round(a: &CoreIrValue, decimals: i32) -> Result<CoreIrValue, CoreIrError> {
    if decimals == 0 {
        return super::ufuncs::rint(a);
    }
    let scale = 10.0_f32.powi(decimals);
    let factor = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(scale))?;
    let scaled = super::ufuncs::multiply(a, &factor)?;
    let rounded = super::ufuncs::rint(&scaled)?;
    super::ufuncs::divide(&rounded, &factor)
}

pub fn around(a: &CoreIrValue, decimals: i32) -> Result<CoreIrValue, CoreIrError> {
    round(a, decimals)
}

/// `jnp.angle`: return the angle of the complex argument (for real arrays, 0 for >= 0 and pi for < 0).
pub fn angle(z: &CoreIrValue, deg: bool) -> Result<CoreIrValue, CoreIrError> {
    let re = super::ufuncs::real(z)?;
    let im = super::ufuncs::imag(z)?;
    let rad = super::ufuncs::arctan2(&im, &re)?;
    if deg {
        super::ufuncs::rad2deg(&rad)
    } else {
        Ok(rad)
    }
}

/// `jnp.broadcast_arrays`: broadcast any number of arrays against each other.
pub fn broadcast_arrays(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if args.is_empty() {
        return Ok(Vec::new());
    }
    let shapes: Vec<Vec<usize>> = args
        .iter()
        .map(host_shape)
        .collect::<Result<Vec<_>, _>>()?;
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let target = broadcast_shapes(&shape_refs)?;
    args.iter().map(|a| broadcast_to(a, &target)).collect()
}

/// `jnp.array_split`: split an array into multiple sub-arrays along `axis` (sizes may differ by at most 1).
pub fn array_split(
    ary: &CoreIrValue,
    sections: usize,
    axis: isize,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if sections == 0 {
        return Err(shape_error("number sections must be larger than 0"));
    }
    let shape = host_shape(ary)?;
    let ax = canonicalize_axis(axis, shape.len())?;
    let total = shape[ax];
    let neach = total / sections;
    let extras = total % sections;
    let mut out = Vec::with_capacity(sections);
    let mut cursor = 0usize;
    for i in 0..sections {
        let len = neach + usize::from(i < extras);
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        starts[ax] = cursor;
        limits[ax] = cursor + len;
        cursor += len;
        out.push(crate::_src::lax::lax::slice(ary, &starts, &limits, None)?);
    }
    Ok(out)
}

/// `jnp.unstack`: split an array into a sequence of arrays along `axis`, removing that axis.
pub fn unstack(x: &CoreIrValue, axis: isize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let shape = host_shape(x)?;
    let ax = canonicalize_axis(axis, shape.len())?;
    let n = shape[ax];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut starts = vec![0usize; shape.len()];
        let mut limits = shape.clone();
        starts[ax] = i;
        limits[ax] = i + 1;
        let sliced = crate::_src::lax::lax::slice(x, &starts, &limits, None)?;
        out.push(squeeze(&sliced, Some(&[ax as isize]))?);
    }
    Ok(out)
}

/// `jnp.trapezoid`: integrate 1-D array `y` using the composite trapezoidal rule.
pub fn trapezoid(
    y: &CoreIrValue,
    x: Option<&CoreIrValue>,
    dx: f32,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(y)?;
    let len = *shape
        .last()
        .ok_or_else(|| shape_error("trapezoid requires at least 1-D input"))?;
    if len < 2 {
        return super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0));
    }
    let last_ax = shape.len() - 1;
    let mut s1 = vec![0usize; shape.len()];
    let l1 = shape.clone();
    s1[last_ax] = 1;
    let s0 = vec![0usize; shape.len()];
    let mut l0 = shape.clone();
    l0[last_ax] = len - 1;
    let y0 = crate::_src::lax::lax::slice(y, &s0, &l0, None)?;
    let y1 = crate::_src::lax::lax::slice(y, &s1, &l1, None)?;
    let half = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.5))?;
    let avg = super::ufuncs::multiply(&half, &super::ufuncs::add(&y0, &y1)?)?;
    let d = match x {
        None => super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(dx))?,
        Some(xv) => {
            let xs = host_shape(xv)?;
            let xax = xs.len().saturating_sub(1);
            let mut xs1 = vec![0usize; xs.len()];
            let xl1 = xs.clone();
            xs1[xax] = 1;
            let xs0 = vec![0usize; xs.len()];
            let mut xl0 = xs.clone();
            xl0[xax] = xs[xax].saturating_sub(1);
            let x0 = crate::_src::lax::lax::slice(xv, &xs0, &xl0, None)?;
            let x1 = crate::_src::lax::lax::slice(xv, &xs1, &xl1, None)?;
            super::ufuncs::subtract(&x1, &x0)?
        }
    };
    let prod = super::ufuncs::multiply(&avg, &d)?;
    super::reductions::sum(&prod, Some(&[last_ax as isize]), false)
}

fn storage_to_f64_vec(arr: &crate::_src::host_array::HostArray) -> Result<Vec<f64>, CoreIrError> {
    use crate::_src::host_array::HostStorage;
    match arr.storage() {
        HostStorage::F32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        HostStorage::F64(v) => Ok(v.clone()),
        HostStorage::I32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        HostStorage::I64(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        HostStorage::Bool(v) => Ok(v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect()),
        other => Err(shape_error(format!("unsupported storage for float conversion: {other:?}"))),
    }
}

/// `jnp.diag_indices`: return the indices to access the main diagonal of an array.
pub fn diag_indices(n: usize, ndim: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let idx: Vec<i32> = (0..n as i32).collect();
    let arr = std::sync::Arc::new(
        crate::_src::host_array::HostArray::from_storage(
            vec![n],
            crate::_src::host_array::HostStorage::I32(idx),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    Ok(vec![arr; ndim])
}

/// `jnp.triu_indices`: return the indices for the upper-triangle of an `(n, m)` array.
pub fn triu_indices(
    n: usize,
    k: isize,
    m: Option<usize>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let cols = m.unwrap_or(n);
    let mut rows = Vec::new();
    let mut cs = Vec::new();
    for i in 0..n {
        for j in 0..cols {
            if (j as isize) - (i as isize) >= k {
                rows.push(i as i32);
                cs.push(j as i32);
            }
        }
    }
    let len = rows.len();
    let r = std::sync::Arc::new(
        crate::_src::host_array::HostArray::from_storage(
            vec![len],
            crate::_src::host_array::HostStorage::I32(rows),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let c = std::sync::Arc::new(
        crate::_src::host_array::HostArray::from_storage(
            vec![len],
            crate::_src::host_array::HostStorage::I32(cs),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    Ok((r, c))
}

/// `jnp.tril_indices`: return the indices for the lower-triangle of an `(n, m)` array.
pub fn tril_indices(
    n: usize,
    k: isize,
    m: Option<usize>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let cols = m.unwrap_or(n);
    let mut rows = Vec::new();
    let mut cs = Vec::new();
    for i in 0..n {
        for j in 0..cols {
            if (j as isize) - (i as isize) <= k {
                rows.push(i as i32);
                cs.push(j as i32);
            }
        }
    }
    let len = rows.len();
    let r = std::sync::Arc::new(
        crate::_src::host_array::HostArray::from_storage(
            vec![len],
            crate::_src::host_array::HostStorage::I32(rows),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let c = std::sync::Arc::new(
        crate::_src::host_array::HostArray::from_storage(
            vec![len],
            crate::_src::host_array::HostStorage::I32(cs),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    Ok((r, c))
}

/// `jnp.digitize`: return the indices of the bins to which each value in `x` belongs.
pub fn digitize(
    x: &CoreIrValue,
    bins: &CoreIrValue,
    right: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let x_arr = host_array(x)?;
    let b_arr = host_array(bins)?;
    let shape = x_arr.shape().to_vec();
    let xs = storage_to_f64_vec(x_arr)?;
    let bs = storage_to_f64_vec(b_arr)?;
    let mut out = Vec::with_capacity(xs.len());
    for val in xs {
        let mut idx = 0i32;
        for &b in &bs {
            let cond = if right { val > b } else { val >= b };
            if cond {
                idx += 1;
            }
        }
        out.push(idx);
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.interp`: one-dimensional linear interpolation.
pub fn interp(
    x: &CoreIrValue,
    xp: &CoreIrValue,
    fp: &CoreIrValue,
    left: Option<f64>,
    right: Option<f64>,
) -> Result<CoreIrValue, CoreIrError> {
    let x_arr = host_array(x)?;
    let shape = x_arr.shape().to_vec();
    let xs = storage_to_f64_vec(x_arr)?;
    let xps = storage_to_f64_vec(host_array(xp)?)?;
    let fps = storage_to_f64_vec(host_array(fp)?)?;
    if xps.is_empty() || xps.len() != fps.len() {
        return Err(shape_error("xp and fp must be non-empty and have the same length"));
    }
    let lval = left.unwrap_or(fps[0]);
    let rval = right.unwrap_or(fps[fps.len() - 1]);
    let mut out = Vec::with_capacity(xs.len());
    for v in xs {
        if v < xps[0] {
            out.push(lval as f32);
        } else if v > xps[xps.len() - 1] {
            out.push(rval as f32);
        } else if xps.len() == 1 {
            out.push(fps[0] as f32);
        } else {
            let mut pos = 0usize;
            while pos + 1 < xps.len() && xps[pos + 1] < v {
                pos += 1;
            }
            if pos + 1 >= xps.len() {
                out.push(fps[fps.len() - 1] as f32);
            } else {
                let x0 = xps[pos];
                let x1 = xps[pos + 1];
                let f0 = fps[pos];
                let f1 = fps[pos + 1];
                let t = if x1 == x0 { 0.0 } else { (v - x0) / (x1 - x0) };
                out.push((f0 + t * (f1 - f0)) as f32);
            }
        }
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unwrap`: unwrap a 1-D phase array by changing deltas between values to their `period` complement.
pub fn unwrap(p: &CoreIrValue, discont: Option<f64>, period: f64) -> Result<CoreIrValue, CoreIrError> {
    let arr = host_array(p)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    if vals.is_empty() {
        return Ok(p.clone());
    }
    let d = discont.unwrap_or(period * 0.5);
    let mut out = Vec::with_capacity(vals.len());
    out.push(vals[0] as f32);
    let mut offset = 0.0_f64;
    for i in 1..vals.len() {
        let mut diff = vals[i] - vals[i - 1];
        if diff.abs() > d {
            let half = period * 0.5;
            let wrapped = (diff + half).rem_euclid(period) - half;
            let adj = if wrapped == -half && diff > 0.0 {
                half
            } else {
                wrapped
            };
            offset += adj - diff;
        }
        diff = vals[i] + offset;
        out.push(diff as f32);
    }
    let res = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.convolve`: discrete, linear convolution of two 1-D sequences (`mode`: "full", "same", "valid").
pub fn convolve(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    let av = storage_to_f64_vec(host_array(a)?)?;
    let vv = storage_to_f64_vec(host_array(v)?)?;
    if av.is_empty() || vv.is_empty() {
        return Err(shape_error("convolve inputs cannot be empty"));
    }
    let full_len = av.len() + vv.len() - 1;
    let mut full = vec![0.0_f64; full_len];
    for (i, &x) in av.iter().enumerate() {
        for (j, &y) in vv.iter().enumerate() {
            full[i + j] += x * y;
        }
    }
    let slice: Vec<f32> = match mode {
        "full" => full.into_iter().map(|x| x as f32).collect(),
        "same" => {
            let out_len = av.len().max(vv.len());
            let start = (full_len - out_len) / 2;
            full[start..start + out_len].iter().map(|&x| x as f32).collect()
        }
        "valid" => {
            let out_len = av.len().max(vv.len()) - av.len().min(vv.len()) + 1;
            let start = av.len().min(vv.len()) - 1;
            full[start..start + out_len].iter().map(|&x| x as f32).collect()
        }
        other => return Err(shape_error(format!("unsupported convolve mode: {other}"))),
    };
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![slice.len()],
        crate::_src::host_array::HostStorage::F32(slice),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.correlate`: cross-correlation of two 1-D sequences (`mode`: "full", "same", "valid").
pub fn correlate(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    let v_rev = super::indexing::flip(v, None)?;
    convolve(a, &v_rev, mode)
}

/// `jnp.cross`: cross product of two 3-D vectors.
pub fn cross(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let av = storage_to_f64_vec(host_array(a)?)?;
    let bv = storage_to_f64_vec(host_array(b)?)?;
    if av.len() != 3 || bv.len() != 3 {
        return Err(shape_error("cross expects two 3-element vectors"));
    }
    let out = vec![
        (av[1] * bv[2] - av[2] * bv[1]) as f32,
        (av[2] * bv[0] - av[0] * bv[2]) as f32,
        (av[0] * bv[1] - av[1] * bv[0]) as f32,
    ];
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![3],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.bincount`: count number of occurrences of each value in array of non-negative ints.
pub fn bincount(
    x: &CoreIrValue,
    weights: Option<&CoreIrValue>,
    minlength: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let xv = storage_to_f64_vec(host_array(x)?)?;
    let max_val = xv.iter().map(|&v| v.max(0.0) as usize).max().unwrap_or(0);
    let len = if xv.is_empty() {
        minlength
    } else {
        (max_val + 1).max(minlength)
    };
    if let Some(w) = weights {
        let wv = storage_to_f64_vec(host_array(w)?)?;
        if wv.len() != xv.len() {
            return Err(shape_error("weights and x must have the same length"));
        }
        let mut out = vec![0.0_f64; len];
        for (&bin, &weight) in xv.iter().zip(wv.iter()) {
            if bin >= 0.0 {
                out[bin as usize] += weight;
            }
        }
        let arr = crate::_src::host_array::HostArray::from_storage(
            vec![len],
            crate::_src::host_array::HostStorage::F32(out.into_iter().map(|v| v as f32).collect()),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    } else {
        let mut out = vec![0i32; len];
        for &bin in &xv {
            if bin >= 0.0 {
                out[bin as usize] += 1;
            }
        }
        let arr = crate::_src::host_array::HostArray::from_storage(
            vec![len],
            crate::_src::host_array::HostStorage::I32(out),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

/// `jnp.histogram`: compute the histogram of a dataset.
pub fn histogram(
    a: &CoreIrValue,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    if bins == 0 {
        return Err(shape_error("bins must be positive"));
    }
    let av = storage_to_f64_vec(host_array(a)?)?;
    let (lo, hi) = match range {
        Some(r) => r,
        None => {
            let min_v = av.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = av.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !min_v.is_finite() || !max_v.is_finite() {
                (0.0, 1.0)
            } else if min_v == max_v {
                (min_v - 0.5, max_v + 0.5)
            } else {
                (min_v, max_v)
            }
        }
    };
    let width = (hi - lo) / bins as f64;
    let edges: Vec<f32> = (0..=bins).map(|i| (lo + i as f64 * width) as f32).collect();
    let mut counts = vec![0i32; bins];
    for v in av {
        if v < lo || v > hi {
            continue;
        }
        let idx = if v == hi {
            bins - 1
        } else {
            ((v - lo) / width).floor() as usize
        };
        counts[idx.min(bins - 1)] += 1;
    }
    let c_arr = crate::_src::host_array::HostArray::from_storage(
        vec![bins],
        crate::_src::host_array::HostStorage::I32(counts),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let e_arr = crate::_src::host_array::HostArray::from_storage(
        vec![bins + 1],
        crate::_src::host_array::HostStorage::F32(edges),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(c_arr) as CoreIrValue,
        std::sync::Arc::new(e_arr) as CoreIrValue,
    ))
}

/// `jnp.ravel_multi_index`: converts a tuple of coordinate arrays into a flat index array.
pub fn ravel_multi_index(multi_index: &[CoreIrValue], dims: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    if multi_index.len() != dims.len() {
        return Err(shape_error("multi_index length must match dims length"));
    }
    if dims.is_empty() {
        return Ok(std::sync::Arc::new(
            crate::_src::host_array::HostArray::from_storage(
                vec![],
                crate::_src::host_array::HostStorage::I32(vec![0]),
            )
            .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue);
    }
    let coords: Vec<Vec<f64>> = multi_index
        .iter()
        .map(|c| storage_to_f64_vec(host_array(c)?))
        .collect::<Result<Vec<_>, _>>()?;
    let n = coords[0].len();
    let mut out = vec![0i32; n];
    for i in 0..n {
        let mut flat = 0usize;
        for (axis, &dim) in dims.iter().enumerate() {
            let c = coords[axis][i] as usize;
            flat = flat * dim + c;
        }
        out[i] = flat as i32;
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        host_shape(&multi_index[0])?,
        crate::_src::host_array::HostStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unravel_index`: converts flat indices into coordinate arrays for the given `shape`.
pub fn unravel_index(indices: &CoreIrValue, shape: &[usize]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let idx = storage_to_f64_vec(host_array(indices)?)?;
    let out_shape = host_shape(indices)?;
    let rank = shape.len();
    let mut cols = vec![vec![0i32; idx.len()]; rank];
    for (pos, &flat_f) in idx.iter().enumerate() {
        let mut rem = flat_f as usize;
        for axis in (0..rank).rev() {
            let d = shape[axis];
            cols[axis][pos] = (rem % d) as i32;
            rem /= d;
        }
    }
    cols.into_iter()
        .map(|c| {
            let arr = crate::_src::host_array::HostArray::from_storage(
                out_shape.clone(),
                crate::_src::host_array::HostStorage::I32(c),
            )
            .map_err(|e| shape_error(e.to_string()))?;
            Ok(std::sync::Arc::new(arr) as CoreIrValue)
        })
        .collect()
}

/// `jnp.meshgrid`: return coordinate matrices from 1-D coordinate vectors (`indexing`: "xy" or "ij").
pub fn meshgrid(xi: &[CoreIrValue], indexing: &str) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if xi.is_empty() {
        return Ok(Vec::new());
    }
    let mut inputs = xi.to_vec();
    let mut lengths: Vec<usize> = inputs
        .iter()
        .map(|a| Ok(host_shape(a)?.iter().product()))
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    if indexing == "xy" && inputs.len() >= 2 {
        inputs.swap(0, 1);
        lengths.swap(0, 1);
    }
    let ndim = inputs.len();
    let mut outputs = Vec::with_capacity(ndim);
    for (i, inp) in inputs.iter().enumerate() {
        let mut shape = vec![1usize; ndim];
        shape[i] = lengths[i];
        let s_i: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
        let reshaped = reshape(inp, &s_i)?;
        outputs.push(broadcast_to(&reshaped, &lengths)?);
    }
    if indexing == "xy" && outputs.len() >= 2 {
        outputs.swap(0, 1);
    }
    Ok(outputs)
}

/// `jnp.nanargmax`: return the index of the maximum value in the flattened array ignoring NaNs.
pub fn nanargmax(a: &CoreIrValue) -> Result<usize, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(a)?)?;
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.into_iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i)
        .ok_or_else(|| shape_error("All-NaN slice encountered in nanargmax"))
}

/// `jnp.nanargmin`: return the index of the minimum value in the flattened array ignoring NaNs.
pub fn nanargmin(a: &CoreIrValue) -> Result<usize, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(a)?)?;
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.into_iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v < bv) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i)
        .ok_or_else(|| shape_error("All-NaN slice encountered in nanargmin"))
}

/// `jnp.gradient`: return the gradient of a 1-D array using second-order accurate central differences.
pub fn gradient(f: &CoreIrValue, spacing: f64) -> Result<CoreIrValue, CoreIrError> {
    let v = storage_to_f64_vec(host_array(f)?)?;
    let n = v.len();
    if n < 2 {
        return Err(shape_error("gradient requires at least 2 elements"));
    }
    let mut out = vec![0.0_f32; n];
    out[0] = ((v[1] - v[0]) / spacing) as f32;
    out[n - 1] = ((v[n - 1] - v[n - 2]) / spacing) as f32;
    for i in 1..n - 1 {
        out[i] = ((v[i + 1] - v[i - 1]) / (2.0 * spacing)) as f32;
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![n],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.cov`: estimate covariance matrix of 1-D or 2-D array `m` (each row is a variable).
pub fn cov(m: &CoreIrValue, ddof: f64) -> Result<CoreIrValue, CoreIrError> {
    let arr = host_array(m)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let (rows, cols) = match shape.as_slice() {
        [n] => (1, *n),
        [r, c] => (*r, *c),
        _ => return Err(shape_error("cov supports 1-D or 2-D arrays")),
    };
    let denom = (cols as f64) - ddof;
    let mut means = vec![0.0_f64; rows];
    for r in 0..rows {
        means[r] = (0..cols).map(|c| vals[r * cols + c]).sum::<f64>() / cols as f64;
    }
    let mut out = vec![0.0_f32; rows * rows];
    for i in 0..rows {
        for j in 0..rows {
            let s: f64 = (0..cols)
                .map(|c| (vals[i * cols + c] - means[i]) * (vals[j * cols + c] - means[j]))
                .sum();
            out[i * rows + j] = (s / denom) as f32;
        }
    }
    let res = crate::_src::host_array::HostArray::from_storage(
        vec![rows, rows],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.corrcoef`: return Pearson product-moment correlation coefficients.
pub fn corrcoef(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let c = cov(x, 1.0)?;
    let c_arr = host_array(&c)?;
    let n = c_arr.shape()[0];
    let vals = storage_to_f64_vec(c_arr)?;
    let diag: Vec<f64> = (0..n).map(|i| vals[i * n + i].sqrt()).collect();
    let mut out = vec![0.0_f32; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (vals[i * n + j] / (diag[i] * diag[j])) as f32;
        }
    }
    let res = crate::_src::host_array::HostArray::from_storage(
        vec![n, n],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.isscalar`: returns `true` if `element` has rank 0.
pub fn isscalar(element: &CoreIrValue) -> Result<bool, CoreIrError> {
    Ok(host_shape(element)?.is_empty())
}

/// `jnp.iscomplex`: returns a bool array where `imag(x) != 0`.
pub fn iscomplex(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let im = super::ufuncs::imag(x)?;
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    super::ufuncs::not_equal(&im, &zero)
}

/// `jnp.isreal`: returns a bool array where `imag(x) == 0`.
pub fn isreal(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let im = super::ufuncs::imag(x)?;
    let zero = super::array_creation::full(&[], crate::_src::host_array::HostScalar::F32(0.0))?;
    super::ufuncs::equal(&im, &zero)
}

/// `jnp.ediff1d`: differences between consecutive elements of the flattened array.
pub fn ediff1d(ary: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(ary)?)?;
    if vals.len() < 2 {
        let arr = crate::_src::host_array::HostArray::from_storage(
            vec![0],
            crate::_src::host_array::HostStorage::F32(Vec::new()),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(arr) as CoreIrValue);
    }
    let out: Vec<f32> = vals.windows(2).map(|w| (w[1] - w[0]) as f32).collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![out.len()],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.flatnonzero`: return indices that are non-zero in the flattened version of `a`.
pub fn flatnonzero(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(a)?)?;
    let idx: Vec<i32> = vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| if v != 0.0 { Some(i as i32) } else { None })
        .collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![idx.len()],
        crate::_src::host_array::HostStorage::I32(idx),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.indices`: return an array representing the indices of a grid.
pub fn indices(dimensions: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let ndim = dimensions.len();
    let total: usize = dimensions.iter().product();
    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dimensions[i + 1];
    }
    let mut out = Vec::with_capacity(ndim * total);
    for axis in 0..ndim {
        let dim = dimensions[axis];
        let stride = strides[axis];
        for flat in 0..total {
            out.push(((flat / stride) % dim) as i32);
        }
    }
    let mut shape = Vec::with_capacity(ndim + 1);
    shape.push(ndim);
    shape.extend_from_slice(dimensions);
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.diag_indices_from`: return the indices to access the main diagonal from an array.
pub fn diag_indices_from(arr: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() < 2 {
        return Err(shape_error("input array must be at least 2-D"));
    }
    let n = shape[0];
    if shape.iter().any(|&d| d != n) {
        return Err(shape_error("All dimensions of input must be of equal length"));
    }
    diag_indices(n, shape.len())
}

/// `jnp.triu_indices_from`: return the indices for the upper-triangle of `arr`.
pub fn triu_indices_from(arr: &CoreIrValue, k: isize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() != 2 {
        return Err(shape_error("input array must be 2-D"));
    }
    triu_indices(shape[0], k, Some(shape[1]))
}

/// `jnp.tril_indices_from`: return the indices for the lower-triangle of `arr`.
pub fn tril_indices_from(arr: &CoreIrValue, k: isize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() != 2 {
        return Err(shape_error("input array must be 2-D"));
    }
    tril_indices(shape[0], k, Some(shape[1]))
}

/// `jnp.trim_zeros`: trim leading and/or trailing zeros from a 1-D array (`trim`: "f", "b", "fb").
pub fn trim_zeros(filt: &CoreIrValue, trim: &str) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(filt)?)?;
    let mut start = 0usize;
    let mut end = vals.len();
    if trim.contains('f') || trim.contains('F') {
        while start < end && vals[start] == 0.0 {
            start += 1;
        }
    }
    if trim.contains('b') || trim.contains('B') {
        while end > start && vals[end - 1] == 0.0 {
            end -= 1;
        }
    }
    let out: Vec<f32> = vals[start..end].iter().map(|&v| v as f32).collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![out.len()],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.extract`: return the elements of an array that satisfy some condition.
pub fn extract(condition: &CoreIrValue, arr: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let cond = storage_to_f64_vec(host_array(condition)?)?;
    let vals = storage_to_f64_vec(host_array(arr)?)?;
    let out: Vec<f32> = vals
        .into_iter()
        .zip(cond)
        .filter_map(|(v, c)| if c != 0.0 { Some(v as f32) } else { None })
        .collect();
    let res = crate::_src::host_array::HostArray::from_storage(
        vec![out.len()],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.compress`: return selected slices of an array along given axis (flattened when `axis` is `None`).
pub fn compress(condition: &CoreIrValue, a: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    match axis {
        None => extract(condition, a),
        Some(ax) => {
            let cond = storage_to_f64_vec(host_array(condition)?)?;
            let indices: Vec<i64> = cond
                .into_iter()
                .enumerate()
                .filter_map(|(i, c)| if c != 0.0 { Some(i as i64) } else { None })
                .collect();
            super::indexing::take(a, &indices, Some(ax))
        }
    }
}

/// `jnp.histogram_bin_edges`: compute only the bin edges used by `histogram`.
pub fn histogram_bin_edges(
    a: &CoreIrValue,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<CoreIrValue, CoreIrError> {
    let (_, edges) = histogram(a, bins, range)?;
    Ok(edges)
}

/// `jnp.resize`: return a new array with the specified shape by cycling elements of `a`.
pub fn resize(a: &CoreIrValue, new_shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(a)?)?;
    let total: usize = new_shape.iter().product();
    let out: Vec<f32> = if vals.is_empty() {
        vec![0.0; total]
    } else {
        (0..total).map(|i| vals[i % vals.len()] as f32).collect()
    };
    let arr = crate::_src::host_array::HostArray::from_storage(
        new_shape.to_vec(),
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.vander`: generate a Vandermonde matrix.
pub fn vander(x: &CoreIrValue, n: Option<usize>, increasing: bool) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(x)?)?;
    let rows = vals.len();
    let cols = n.unwrap_or(rows);
    let mut out = Vec::with_capacity(rows * cols);
    for &v in &vals {
        for c in 0..cols {
            let exp = if increasing { c } else { cols - 1 - c };
            out.push(v.powi(exp as i32) as f32);
        }
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![rows, cols],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.packbits`: pack elements of a binary-valued array into bits in a uint8/i32 array (flattened).
pub fn packbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(a)?)?;
    let big = bitorder != "little";
    let nbytes = vals.len().div_ceil(8);
    let mut out = vec![0i32; nbytes];
    for (i, &v) in vals.iter().enumerate() {
        if v != 0.0 {
            let byte = i / 8;
            let bit = i % 8;
            let shift = if big { 7 - bit } else { bit };
            out[byte] |= 1 << shift;
        }
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![nbytes],
        crate::_src::host_array::HostStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unpackbits`: unpack elements of a uint8/i32 array into a binary-valued output array (flattened).
pub fn unpackbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(a)?)?;
    let big = bitorder != "little";
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &b in &vals {
        let byte = (b as i32) & 0xff;
        for bit in 0..8 {
            let shift = if big { 7 - bit } else { bit };
            out.push((byte >> shift) & 1);
        }
    }
    let arr = crate::_src::host_array::HostArray::from_storage(
        vec![out.len()],
        crate::_src::host_array::HostStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.delete`: return a new 1-D array with elements at `indices` removed.
pub fn delete(arr: &CoreIrValue, indices: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(host_array(arr)?)?;
    let n = vals.len();
    let mut drop_set = vec![false; n];
    for &idx in indices {
        let i = canonicalize_axis(idx, n)?;
        drop_set[i] = true;
    }
    let out: Vec<f32> = vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| if drop_set[i] { None } else { Some(v as f32) })
        .collect();
    let res = crate::_src::host_array::HostArray::from_storage(
        vec![out.len()],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.insert`: insert values before the given index in a flattened 1-D array.
pub fn insert(arr: &CoreIrValue, index: usize, values: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let mut base = storage_to_f64_vec(host_array(arr)?)?;
    let ins = storage_to_f64_vec(host_array(values)?)?;
    let pos = index.min(base.len());
    let tail = base.split_off(pos);
    base.extend(ins);
    base.extend(tail);
    let out: Vec<f32> = base.into_iter().map(|v| v as f32).collect();
    let res = crate::_src::host_array::HostArray::from_storage(
        vec![out.len()],
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.choose`: construct an array from an index array and a list of choice arrays.
pub fn choose(a: &CoreIrValue, choices: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if choices.is_empty() {
        return Err(shape_error("choices must be non-empty"));
    }
    let idx = storage_to_f64_vec(host_array(a)?)?;
    let shape = host_shape(a)?;
    let chs: Vec<Vec<f64>> = choices
        .iter()
        .map(|c| storage_to_f64_vec(host_array(c)?))
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = Vec::with_capacity(idx.len());
    for (i, &ci) in idx.iter().enumerate() {
        let c = ci as usize;
        if c >= chs.len() {
            return Err(shape_error(format!("choice index {c} out of range for {} choices", chs.len())));
        }
        let val = if chs[c].len() == 1 { chs[c][0] } else { chs[c][i] };
        out.push(val as f32);
    }
    let res = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.modf`: return the fractional and integral parts of an array, element-wise.
pub fn modf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let arr = host_array(x)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let mut frac = Vec::with_capacity(vals.len());
    let mut integ = Vec::with_capacity(vals.len());
    for v in vals {
        let i = v.trunc();
        integ.push(i as f32);
        frac.push((v - i) as f32);
    }
    let f_arr = crate::_src::host_array::HostArray::from_storage(
        shape.clone(),
        crate::_src::host_array::HostStorage::F32(frac),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let i_arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(integ),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(f_arr) as CoreIrValue,
        std::sync::Arc::new(i_arr) as CoreIrValue,
    ))
}

/// `jnp.frexp`: decompose elements into mantissa `m` and exponent `e` with `x = m * 2^e`.
pub fn frexp(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let arr = host_array(x)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let mut mant = Vec::with_capacity(vals.len());
    let mut exp = Vec::with_capacity(vals.len());
    for v in vals {
        if v == 0.0 || !v.is_finite() {
            mant.push(v as f32);
            exp.push(0i32);
        } else {
            let e = v.abs().log2().floor() as i32 + 1;
            let m = v / 2.0_f64.powi(e);
            mant.push(m as f32);
            exp.push(e);
        }
    }
    let m_arr = crate::_src::host_array::HostArray::from_storage(
        shape.clone(),
        crate::_src::host_array::HostStorage::F32(mant),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let e_arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::I32(exp),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(m_arr) as CoreIrValue,
        std::sync::Arc::new(e_arr) as CoreIrValue,
    ))
}

/// `jnp.nextafter`: return the next floating-point value after `x1` towards `x2`.
pub fn nextafter(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = host_array(x1)?;
    let shape = a.shape().to_vec();
    let v1 = storage_to_f64_vec(a)?;
    let v2 = storage_to_f64_vec(host_array(x2)?)?;
    let out: Vec<f32> = v1
        .into_iter()
        .enumerate()
        .map(|(i, x)| {
            let y = v2[i % v2.len()];
            let xf = x as f32;
            let yf = y as f32;
            if xf.is_nan() || yf.is_nan() {
                f32::NAN
            } else if xf == yf {
                yf
            } else if yf > xf {
                xf.next_up()
            } else {
                xf.next_down()
            }
        })
        .collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.spacing`: return the distance between `x` and the nearest adjacent representable float.
pub fn spacing(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = host_array(x)?;
    let shape = a.shape().to_vec();
    let vals = storage_to_f64_vec(a)?;
    let out: Vec<f32> = vals
        .into_iter()
        .map(|v| {
            let vf = v.abs() as f32;
            if !vf.is_finite() {
                f32::NAN
            } else {
                vf.next_up() - vf
            }
        })
        .collect();
    let arr = crate::_src::host_array::HostArray::from_storage(
        shape,
        crate::_src::host_array::HostStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.ix_`: construct an open mesh from multiple 1-D sequences.
pub fn ix_(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let n = args.len();
    let mut out = Vec::with_capacity(n);
    for (k, arg) in args.iter().enumerate() {
        let len = host_shape(arg)?.iter().product::<usize>() as isize;
        let mut shape = vec![1isize; n];
        shape[k] = len;
        out.push(reshape(arg, &shape)?);
    }
    Ok(out)
}

/// Ergonomic conversion into a JAX [`CoreIrValue`] array handle used by
/// [`asarray`] and [`asarray_with_shape`].
pub trait IntoArray {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError>;
}

impl IntoArray for CoreIrValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self)
    }
}

impl IntoArray for &CoreIrValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(self.clone())
    }
}

impl IntoArray for HostArray {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self) as CoreIrValue)
    }
}

impl IntoArray for &HostArray {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.clone()) as CoreIrValue)
    }
}

impl IntoArray for crate::_src::array::Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.to_host()?) as CoreIrValue)
    }
}

impl IntoArray for &crate::_src::array::Array {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self.to_host()?) as CoreIrValue)
    }
}

impl IntoArray for f32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_f32(self))
    }
}

impl IntoArray for f64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_f64(self))
    }
}

impl IntoArray for i32 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_i32_val(self))
    }
}

impl IntoArray for i64 {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(scalar_i64(self))
    }
}

impl IntoArray for bool {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = HostArray::from_storage(
            Vec::new(),
            crate::_src::host_array::HostStorage::Bool(vec![self]),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for Vec<f32> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(HostArray::from_vec_f32(self)) as CoreIrValue)
    }
}

impl IntoArray for &[f32] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(HostArray::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl<const N: usize> IntoArray for [f32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(HostArray::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl<const N: usize> IntoArray for &[f32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(HostArray::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl IntoArray for Vec<f64> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = HostArray::from_storage(
            vec![self.len()],
            crate::_src::host_array::HostStorage::F64(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[f64] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [f64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[f64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl IntoArray for Vec<i32> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = HostArray::from_storage(
            vec![self.len()],
            crate::_src::host_array::HostStorage::I32(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[i32] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [i32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[i32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl IntoArray for Vec<i64> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = HostArray::from_storage(
            vec![self.len()],
            crate::_src::host_array::HostStorage::I64(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[i64] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [i64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[i64; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl IntoArray for Vec<bool> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = HostArray::from_storage(
            vec![self.len()],
            crate::_src::host_array::HostStorage::Bool(self),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for &[bool] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for [bool; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

impl<const N: usize> IntoArray for &[bool; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        self.to_vec().into_jax_array()
    }
}

/// `jnp.asarray`: convert Rust scalars, slices, arrays, `Vec`s, `HostArray`,
/// or `Array` handles into a [`CoreIrValue`].
pub fn asarray(value: impl IntoArray) -> Result<CoreIrValue, CoreIrError> {
    value.into_jax_array()
}

/// Convert `value` via [`asarray`] and reshape it to `shape`.
pub fn asarray_with_shape(
    value: impl IntoArray,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let arr = value.into_jax_array()?;
    let signed: Vec<isize> = shape
        .iter()
        .map(|&d| isize::try_from(d).map_err(|_| shape_error("shape dimension overflows isize")))
        .collect::<Result<_, _>>()?;
    reshape(&arr, &signed)
}

/// Construct a shaped `Float32` array from a flat slice.
pub fn array_from_f32(values: &[f32], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = super::util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = HostArray::from_storage(
        shape.to_vec(),
        crate::_src::host_array::HostStorage::F32(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a shaped `Float64` array from a flat slice.
pub fn array_from_f64(values: &[f64], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = super::util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = HostArray::from_storage(
        shape.to_vec(),
        crate::_src::host_array::HostStorage::F64(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a shaped `Int32` array from a flat slice.
pub fn array_from_i32(values: &[i32], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = super::util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = HostArray::from_storage(
        shape.to_vec(),
        crate::_src::host_array::HostStorage::I32(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a shaped `Int64` array from a flat slice.
pub fn array_from_i64(values: &[i64], shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let expected = super::util::checked_shape_size(shape)?;
    if expected != values.len() {
        return Err(shape_error(format!(
            "cannot reshape array of size {} into shape {shape:?}",
            values.len()
        )));
    }
    let arr = HostArray::from_storage(
        shape.to_vec(),
        crate::_src::host_array::HostStorage::I64(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a 0-D `Float32` scalar [`CoreIrValue`].
pub fn scalar_f32(value: f32) -> CoreIrValue {
    let arr = HostArray::from_storage(
        Vec::new(),
        crate::_src::host_array::HostStorage::F32(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Float64` scalar [`CoreIrValue`].
pub fn scalar_f64(value: f64) -> CoreIrValue {
    let arr = HostArray::from_storage(
        Vec::new(),
        crate::_src::host_array::HostStorage::F64(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Int32` scalar [`CoreIrValue`].
pub fn scalar_i32_val(value: i32) -> CoreIrValue {
    let arr = HostArray::from_storage(
        Vec::new(),
        crate::_src::host_array::HostStorage::I32(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Int64` scalar [`CoreIrValue`].
pub fn scalar_i64(value: i64) -> CoreIrValue {
    let arr = HostArray::from_storage(
        Vec::new(),
        crate::_src::host_array::HostStorage::I64(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}
