//! Shape, indexing, and orchestration helpers from jax/_src/numpy/lax_numpy.py.

use super::array_creation::{full, zeros};
use super::indexing::take;
use super::reductions::sum;
use super::ufuncs::{add, equal, greater_equal, less_equal};
use crate::_src::core::{
    CoreIrError, CoreIrValue, JaxprParams, PrimitiveRef, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use crate::_src::interpreters::partial_eval::DynamicJaxprTracer;
use crate::_src::lax::eval::{aval_shape, trace_primitive};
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
    // Python parity: a primitive called with concrete operands compiles and runs through
    // XLA (`apply_primitive` -> `jit(prim.bind)`), not a host kernel.
    let mut out = if let Some(staged) = trace_primitive(primitive, args, parameters.clone())? {
        staged
    } else if let Some(result) = crate::_src::api::primitive_values(primitive, args, &parameters) {
        result?
    } else {
        return Err(no_dispatch_error(primitive));
    };
    if out.len() != 1 {
        return Err(shape_error(format!(
            "{} returned {} results but one was expected",
            primitive.name().map_err(CoreIrError::Source)?,
            out.len()
        )));
    }
    Ok(out.pop().expect("one result"))
}

/// Variant of [`apply`] for `multiple_results` primitives (`prim.bind` returning a tuple).
pub(crate) fn apply_multi(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    parameters: JaxprParams,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if let Some(staged) = trace_primitive(primitive, args, parameters.clone())? {
        return Ok(staged);
    }
    if let Some(result) = crate::_src::api::primitive_values(primitive, args, &parameters) {
        return result;
    }
    Err(no_dispatch_error(primitive))
}

fn no_dispatch_error(primitive: &PrimitiveRef) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::RuntimeError,
        format!(
            "primitive {} requires a StableHLO/PJRT backend; set PJRT_CPU_PLUGIN_PATH or use a device array",
            primitive
                .name()
                .unwrap_or_else(|_| "<unknown>".to_owned())
        ),
    ))
}

pub(crate) fn unary(primitive: &PrimitiveRef, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    apply(primitive, std::slice::from_ref(x), JaxprParams::default())
}

pub(crate) fn binary(
    primitive: &PrimitiveRef,
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    // Python's `lax.binary_op` promotes the operands to a common dtype before binding;
    // without this the primitive rejects e.g. int32 + int64.
    let (promoted_x, promoted_y) = promote_binary_args(x, y)?;
    let (x, y) = (&promoted_x, &promoted_y);
    {
        let x_shape = host_shape(x)?;
        let y_shape = host_shape(y)?;
        if x_shape != y_shape {
            let target = broadcast_shapes(&[x_shape.as_slice(), y_shape.as_slice()])?;
            let align = |val: &CoreIrValue, shape: &[usize]| -> Result<CoreIrValue, CoreIrError> {
                if shape == target {
                    return Ok(val.clone());
                }
                // Keep concrete NdArrayValue constants compact while tracing (avoid
                // eagerly materializing full-shape buffers on host); lax binary
                // abstract_eval accepts rank-0 scalars and same-rank size-1 dims.
                if !is_dynamic_tracer(val) {
                    if shape.is_empty() || shape.len() == target.len() {
                        return Ok(val.clone());
                    }
                    if let Some(arr) = (&**val as &dyn std::any::Any).downcast_ref::<NdArrayValue>() {
                        let mut padded = vec![1isize; target.len() - shape.len()];
                        padded.extend(shape.iter().map(|&d| d as isize));
                        let reshaped = arr
                            .reshape(&padded)
                            .map_err(|e| shape_error(e.to_string()))?;
                        return Ok(std::sync::Arc::new(reshaped) as CoreIrValue);
                    }
                }
                broadcast_to(val, &target)
            };
            let x_b = align(x, &x_shape)?;
            let y_b = align(y, &y_shape)?;
            return apply(primitive, &[x_b, y_b], JaxprParams::default());
        }
    }
    apply(primitive, &[x.clone(), y.clone()], JaxprParams::default())
}

pub(crate) fn promote_binary_args(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let x_dt = value_dtype(x)?;
    let y_dt = value_dtype(y)?;
    if x_dt == y_dt {
        return Ok((CoreIrValue::clone(x), CoreIrValue::clone(y)));
    }
    let cfg = crate::_src::abstract_arrays::dtype_config();
    let inputs = [
        crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(x_dt)),
        crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(y_dt)),
    ];
    let (dtype, _) = crate::_src::dtypes::lattice_builtin_result_type(&cfg, &inputs)
        .map_err(|e| CoreIrError::Source(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::TypeError,
            e.to_string(),
        )))?;
    let dtype = crate::_src::dtypes::canonicalize_dtype(&cfg, dtype);
    let x = if x_dt == dtype { CoreIrValue::clone(x) } else { astype(x, dtype)? };
    let y = if y_dt == dtype { CoreIrValue::clone(y) } else { astype(y, dtype)? };
    Ok((x, y))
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
    if let Some(array) = (&**value as &dyn std::any::Any).downcast_ref::<NdArrayValue>() {
        return Ok(array.shape().to_vec());
    }
    if let Some(array) =
        (&**value as &dyn std::any::Any).downcast_ref::<crate::_src::array::Array>()
    {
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
    if let Some(array) = (&**value as &dyn std::any::Any).downcast_ref::<NdArrayValue>() {
        return Ok(array.dtype());
    }
    if let Some(array) =
        (&**value as &dyn std::any::Any).downcast_ref::<crate::_src::array::Array>()
    {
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

pub(crate) fn ndarray_host(
    value: &CoreIrValue,
) -> Result<std::borrow::Cow<'_, NdArrayValue>, CoreIrError> {
    let any = &**value as &dyn std::any::Any;
    if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        return Ok(std::borrow::Cow::Borrowed(host));
    }
    if let Some(array) = any.downcast_ref::<crate::_src::array::Array>() {
        return Ok(std::borrow::Cow::Owned(array.to_host()?));
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "numpy host operations require a host array operand",
    )))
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
                NdArrayValue::scalar(NdArrayScalar::F64(value))
                    .map_err(|error| shape_error(error.to_string()))?,
            ) as CoreIrValue;
            astype(&scalar, dtype)
        }
        _ => {
            let info = crate::_src::ndarray_host::integer_info(dtype)
                .map_err(|error| shape_error(error.to_string()))?;
            let value = if lower { info.min } else { info.max };
            let scalar: CoreIrValue = std::sync::Arc::new(
                NdArrayValue::scalar(NdArrayScalar::I64(value as i64))
                    .map_err(|error| shape_error(error.to_string()))?,
            ) as CoreIrValue;
            astype(&scalar, dtype)
        }
    }
}

fn scalar_i32(value: i32) -> Result<CoreIrValue, CoreIrError> {
    full(&[], NdArrayScalar::I64(value as i64))
}

fn iota_2d(rows: usize, columns: usize, dimension: usize) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::lax::lax::iota(DType::Int32, &[rows, columns], dimension)
}

fn index_grids(rows: usize, columns: usize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    Ok((iota_2d(rows, columns, 0)?, iota_2d(rows, columns, 1)?))
}

fn zeros_like_array(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    zeros(&shape, value_dtype(x)?)
}

pub fn reshape(x: &CoreIrValue, new_shape: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    // NumPy/JAX allow one `-1` entry, inferred from the element count.
    let mut sizes = new_shape.to_vec();
    if let Some(index) = sizes.iter().position(|&d| d < 0) {
        if sizes.iter().filter(|&&d| d < 0).count() > 1 {
            return Err(shape_error(
                "reshape can only specify one unknown dimension".to_owned(),
            ));
        }
        let total: usize = host_shape(x)?.iter().product();
        let known: usize = sizes.iter().filter(|&&d| d > 0).map(|&d| d as usize).product();
        if known == 0 || total % known != 0 {
            return Err(shape_error(format!(
                "cannot reshape array of size {total} into shape {sizes:?}"
            )));
        }
        sizes[index] = (total / known) as isize;
    }
    apply(
        lax::reshape_p(),
        std::slice::from_ref(x),
        params(vec![parameter("new_sizes", isize_tuple(&sizes))]),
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
        return Err(shape_error(format!(
            "condlist must have length equal to choicelist ({} vs {})",
            condlist.len(),
            choicelist.len()
        )));
    }
    if condlist.is_empty() {
        return Err(shape_error("condlist must be non-empty"));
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
        &[predicate.clone(), y.clone(), x.clone()],
        JaxprParams::default(),
    )
}

pub fn clip(
    x: &CoreIrValue,
    min: Option<&CoreIrValue>,
    max: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    if min.is_none() && max.is_none() {
        return Ok(x.clone());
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
        &[min.clone(), x.clone(), max.clone()],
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
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let mut shape = host_shape(&source)?;
    let rank = shape.len();
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    if repeats == 0 {
        shape[axis] = 0;
        return zeros(&shape, value_dtype(&source)?);
    }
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
            current = zeros(&zero_shape, ndarray_host(&current)?.dtype())?;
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
    // Python normalises a negative axis against the operand rank before reducing.
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, host_shape(&source)?.len())? as isize,
        None => 0,
    };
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
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, host_shape(&source)?.len())? as isize,
        None => 0,
    };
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
    let rank = shape.len();
    if rank < 2 {
        return Err(shape_error("triu requires at least a 2-D array"));
    }
    let (rows, columns) = index_grids(shape[rank - 2], shape[rank - 1])?;
    let offset = scalar_i32(k as i32)?;
    let threshold = add(&rows, &offset)?;
    let mask_2d = greater_equal(&columns, &threshold)?;
    let mask = if rank == 2 {
        mask_2d
    } else {
        crate::_src::lax::lax::broadcast_in_dim(&mask_2d, &shape, &[rank - 2, rank - 1])?
    };
    crate::_src::lax::lax::select(&mask, x, &zeros_like_array(x)?)
}

pub fn tril(x: &CoreIrValue, k: isize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(shape_error("tril requires at least a 2-D array"));
    }
    let (rows, columns) = index_grids(shape[rank - 2], shape[rank - 1])?;
    let offset = scalar_i32(k as i32)?;
    let threshold = add(&rows, &offset)?;
    let mask_2d = less_equal(&columns, &threshold)?;
    let mask = if rank == 2 {
        mask_2d
    } else {
        crate::_src::lax::lax::broadcast_in_dim(&mask_2d, &shape, &[rank - 2, rank - 1])?
    };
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
            let zero = zeros(&[], value_dtype(x)?)?;
            let padding = k.unsigned_abs() as isize;
            let (padded, dims) = if k >= 0 {
                (pad(x, &[(0, padding)], &zero)?, vec![0])
            } else {
                (pad(x, &[(0, padding)], &zero)?, vec![1])
            };
            let values = crate::_src::lax::lax::broadcast_in_dim(&padded, &[size, size], &dims)?;
            let zeros_grid = zeros(&[size, size], value_dtype(x)?)?;
            crate::_src::lax::lax::select(&mask, &values, &zeros_grid)
        }
        2 => super::linalg::diagonal(x, k),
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
    let shape = host_shape(m)?;
    let rank = shape.len();
    if rank < 2 {
        let shape_str = match shape.as_slice() {
            [] => "()".to_owned(),
            [d] => format!("({d},)"),
            many => format!(
                "({})",
                many.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
            ),
        };
        return Err(shape_error(format!(
            "rot90 requires its first argument to have ndim at least two, but got first argument of shape {shape_str}, which has ndim {rank}"
        )));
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
        return Err(shape_error(format!(
            "array split does not result in an equal division: rest is {}",
            dim % sections
        )));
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
                "start={start} must satisfy -{rank}<=start<={rank}"
            )));
        }
        s as usize
    } else {
        start as usize
    };
    if st > rank {
        return Err(shape_error(format!(
            "start={start} must satisfy -{rank}<=start<={rank}"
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
            let a_shape = host_shape(a)?;
            let w_shape = host_shape(w)?;
            let w_aligned = if w_shape == a_shape {
                w.clone()
            } else {
                match axis {
                    None => {
                        return Err(shape_error(
                            "Axis must be specified when shapes of a and weights differ.",
                        ));
                    }
                    Some([ax]) if w_shape.len() == 1 => {
                        let norm = canonicalize_axis(*ax, a_shape.len())?;
                        let mut target = vec![1isize; a_shape.len()];
                        target[norm] = w_shape[0] as isize;
                        reshape(w, &target)?
                    }
                    Some(_) => w.clone(),
                }
            };
            let num =
                super::reductions::sum(&super::ufuncs::multiply(a, &w_aligned)?, axis, keepdims)?;
            let den = super::reductions::sum(&w_aligned, axis, keepdims)?;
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
    let rtol_s = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(rtol))?;
    let atol_s = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(atol))?;
    let tol = super::ufuncs::add(&atol_s, &super::ufuncs::multiply(&rtol_s, &super::ufuncs::abs(b)?)?)?;
    let finite = super::ufuncs::logical_and(
        &super::ufuncs::isfinite(a)?,
        &super::ufuncs::isfinite(b)?,
    )?;
    let close = super::ufuncs::logical_and(&finite, &super::ufuncs::less_equal(&diff, &tol)?)?;
    super::ufuncs::logical_or(&super::ufuncs::equal(a, b)?, &close)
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

/// `jnp.signbit`: returns element-wise `True` where the IEEE sign bit is set (including `-0.0` and `-NaN`).
pub fn signbit(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_dynamic_tracer(x) {
        let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
        return super::ufuncs::less(x, &zero);
    }
    use crate::_src::ndarray_host::NdArrayStorage;
    let arr = ndarray_host(x)?;
    let flags: Vec<bool> = match arr.storage() {
        NdArrayStorage::F32(v) => v.iter().map(|val| val.is_sign_negative()).collect(),
        NdArrayStorage::F64(v) => v.iter().map(|val| val.is_sign_negative()).collect(),
        NdArrayStorage::I8(v) => v.iter().map(|&val| val < 0).collect(),
        NdArrayStorage::I16(v) => v.iter().map(|&val| val < 0).collect(),
        NdArrayStorage::I32(v) => v.iter().map(|&val| val < 0).collect(),
        NdArrayStorage::I64(v) => v.iter().map(|&val| val < 0).collect(),
        _ => vec![false; arr.size()],
    };
    let out = NdArrayValue::from_storage(arr.shape().to_vec(), NdArrayStorage::Bool(flags))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(out) as CoreIrValue)
}

/// `jnp.sinc`: normalized sinc function `sin(pi * x) / (pi * x)` with `sinc(0) = 1`.
pub fn sinc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if !is_dynamic_tracer(x) {
        let arr = ndarray_host(x)?;
        let shape = arr.shape().to_vec();
        let vals = storage_to_f64_vec(arr)?;
        let out: Vec<f32> = vals
            .into_iter()
            .map(|v| {
                if v == 0.0 {
                    1.0
                } else if v.is_finite() && v.fract() == 0.0 {
                    0.0
                } else {
                    let pv = std::f64::consts::PI * v;
                    (pv.sin() / pv) as f32
                }
            })
            .collect();
        let res = NdArrayValue::from_storage(shape, crate::_src::ndarray_host::NdArrayStorage::F32(out))
            .map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(res) as CoreIrValue);
    }
    let pi = super::array_creation::full(
        &[],
        crate::_src::ndarray_host::NdArrayScalar::F32(std::f32::consts::PI),
    )?;
    let one = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(1.0))?;
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let is_zero = super::ufuncs::equal(x, &zero)?;
    let safe_x = where_(&is_zero, &one, x)?;
    let pix = super::ufuncs::multiply(&pi, &safe_x)?;
    let ratio = super::ufuncs::true_divide(&super::ufuncs::sin(&pix)?, &pix)?;
    where_(&is_zero, &one, &ratio)
}

/// `jnp.heaviside`: Heaviside step function `0` for `x1 < 0`, `x2` for `x1 == 0`, `1` for `x1 > 0`.
pub fn heaviside(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let one = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(1.0))?;
    let is_neg = super::ufuncs::less(x1, &zero)?;
    let is_zero = super::ufuncs::equal(x1, &zero)?;
    let non_neg = where_(&is_zero, x2, &one)?;
    let step = where_(&is_neg, &zero, &non_neg)?;
    where_(&super::ufuncs::isnan(x1)?, x1, &step)
}

/// `jnp.copysign`: change the sign of `x1` to that of `x2`, element-wise.
pub fn copysign(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let raw = crate::_src::ndarray_host::numpy_promote(value_dtype(x1)?, value_dtype(x2)?)
        .map_err(|e| shape_error(e.to_string()))?;
    let promoted = crate::_src::dtypes::canonicalize_dtype(
        &crate::_src::abstract_arrays::dtype_config(),
        raw,
    );
    let x1_p = astype(x1, promoted)?;
    let x2_p = astype(x2, promoted)?;
    let mag = super::ufuncs::abs(&x1_p)?;
    let neg_mag = super::ufuncs::negative(&mag)?;
    where_(&signbit(&x2_p)?, &neg_mag, &mag)
}

/// `jnp.fix` / `jnp.trunc`: round to nearest integer towards zero.
pub fn fix(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    let is_non_neg = super::ufuncs::greater_equal(x, &zero)?;
    where_(&is_non_neg, &super::ufuncs::floor(x)?, &super::ufuncs::ceil(x)?)
}

pub fn trunc(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    fix(x)
}

/// `jnp.round` / `jnp.around`: evenly round to the given number of decimals.
pub fn round(a: &CoreIrValue, decimals: i32) -> Result<CoreIrValue, CoreIrError> {
    let dtype = value_dtype(a)?;
    if matches!(
        dtype.kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
    ) {
        if decimals < 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "integer np.round not implemented for decimals < 0",
            )));
        }
        return Ok(a.clone());
    }
    if decimals == 0 {
        return super::ufuncs::rint(a);
    }
    let scale = 10.0_f32.powi(decimals);
    let factor = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(scale))?;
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
        return super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0));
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
    let half = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.5))?;
    let avg = super::ufuncs::multiply(&half, &super::ufuncs::add(&y0, &y1)?)?;
    let d = match x {
        None => super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(dx))?,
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

fn storage_to_f64_vec(arr: impl std::borrow::Borrow<crate::_src::ndarray_host::NdArrayValue>) -> Result<Vec<f64>, CoreIrError> {
    use crate::_src::ndarray_host::NdArrayStorage;
    match arr.borrow().storage() {
        NdArrayStorage::F32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        NdArrayStorage::F64(v) => Ok(v.clone()),
        NdArrayStorage::I32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        NdArrayStorage::I64(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        NdArrayStorage::Bool(v) => Ok(v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect()),
        other => Err(shape_error(format!("unsupported storage for float conversion: {other:?}"))),
    }
}

/// `jnp.diag_indices`: return the indices to access the main diagonal of an array.
pub fn diag_indices(n: usize, ndim: usize) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let idx: Vec<i32> = (0..n as i32).collect();
    let arr = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![n],
            crate::_src::ndarray_host::NdArrayStorage::I32(idx),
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
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(rows),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let c = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(cs),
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
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(rows),
        )
        .map_err(|e| shape_error(e.to_string()))?,
    ) as CoreIrValue;
    let c = std::sync::Arc::new(
        crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(cs),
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
    let x_arr = ndarray_host(x)?;
    let b_arr = ndarray_host(bins)?;
    if b_arr.shape().len() != 1 {
        return Err(shape_error("bins must be a 1-dimensional array"));
    }
    let shape = x_arr.shape().to_vec();
    let xs = storage_to_f64_vec(x_arr)?;
    let bs = storage_to_f64_vec(b_arr)?;
    let decreasing = bs.len() > 1 && bs[0] > bs[bs.len() - 1];
    let mut out = Vec::with_capacity(xs.len());
    for val in xs {
        let mut idx = 0i32;
        for &b in &bs {
            let cond = if decreasing {
                if right { val <= b } else { val < b }
            } else if right {
                val > b
            } else {
                val >= b
            };
            if cond {
                idx += 1;
            }
        }
        out.push(idx);
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(out),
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
    let x_arr = ndarray_host(x)?;
    let xp_arr = ndarray_host(xp)?;
    let fp_arr = ndarray_host(fp)?;
    if xp_arr.shape().len() != 1
        || fp_arr.shape().len() != 1
        || xp_arr.shape()[0] != fp_arr.shape()[0]
    {
        return Err(shape_error(
            "xp and fp must be one-dimensional arrays of equal size",
        ));
    }
    let shape = x_arr.shape().to_vec();
    let xs = storage_to_f64_vec(x_arr)?;
    let xps = storage_to_f64_vec(xp_arr)?;
    let fps = storage_to_f64_vec(fp_arr)?;
    if xps.is_empty() {
        return Err(shape_error("xp and fp must be non-empty and have the same length"));
    }
    let lval = left.unwrap_or(fps[0]);
    let rval = right.unwrap_or(fps[fps.len() - 1]);
    let mut out = Vec::with_capacity(xs.len());
    for v in xs {
        if v.is_nan() {
            out.push(f32::NAN);
        } else if v < xps[0] {
            out.push(lval as f32);
        } else if v > xps[xps.len() - 1] {
            out.push(rval as f32);
        } else if xps.len() == 1 {
            out.push(fps[0] as f32);
        } else {
            let mut pos = 0usize;
            while pos + 1 < xps.len() && xps[pos + 1] <= v {
                pos += 1;
            }
            if pos + 1 >= xps.len() {
                out.push(fps[fps.len() - 1] as f32);
            } else {
                let x0 = xps[pos];
                let x1 = xps[pos + 1];
                let f0 = fps[pos];
                let f1 = fps[pos + 1];
                if v == x0 {
                    out.push(f0 as f32);
                } else if v == x1 {
                    out.push(f1 as f32);
                } else {
                    let t = if x1 == x0 { 0.0 } else { (v - x0) / (x1 - x0) };
                    out.push(((1.0 - t) * f0 + t * f1) as f32);
                }
            }
        }
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unwrap`: unwrap a 1-D phase array by changing deltas between values to their `period` complement.
pub fn unwrap(p: &CoreIrValue, discont: Option<f64>, period: f64) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(p)?;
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
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.convolve`: discrete, linear convolution of two 1-D sequences (`mode`: "full", "same", "valid").
pub fn convolve(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    let av = storage_to_f64_vec(ndarray_host(a)?)?;
    let vv = storage_to_f64_vec(ndarray_host(v)?)?;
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
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![slice.len()],
        crate::_src::ndarray_host::NdArrayStorage::F32(slice),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.correlate`: cross-correlation of two 1-D sequences (`mode`: "full", "same", "valid").
pub fn correlate(a: &CoreIrValue, v: &CoreIrValue, mode: &str) -> Result<CoreIrValue, CoreIrError> {
    let v_rev = super::indexing::flip(v, None)?;
    convolve(a, &v_rev, mode)
}

/// `jnp.cross`: cross product of two 3-D vectors (broadcast across leading batch dimensions).
pub fn cross(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_arr = ndarray_host(a)?;
    let b_arr = ndarray_host(b)?;
    let a_shape = a_arr.shape();
    let b_shape = b_arr.shape();
    if a_shape.last() != Some(&3) || b_shape.last() != Some(&3) {
        return Err(shape_error("Dimension must be 3 for cross product"));
    }
    let batch = broadcast_shapes(&[&a_shape[..a_shape.len() - 1], &b_shape[..b_shape.len() - 1]])?;
    let mut target = batch;
    target.push(3);
    let dtype = crate::_src::ndarray_host::numpy_promote(a_arr.dtype(), b_arr.dtype())
        .map_err(|e| shape_error(e.to_string()))?;
    let a_b = a_arr
        .cast(dtype)
        .and_then(|x| x.broadcast_to(&target))
        .map_err(|e| shape_error(e.to_string()))?;
    let b_b = b_arr
        .cast(dtype)
        .and_then(|x| x.broadcast_to(&target))
        .map_err(|e| shape_error(e.to_string()))?;
    let av = crate::_src::ndarray_host::storage_to_nums(a_b.storage());
    let bv = crate::_src::ndarray_host::storage_to_nums(b_b.storage());
    let mut out = Vec::with_capacity(av.len());
    let is_int = matches!(
        dtype.kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
    );
    for chunk in (0..av.len()).step_by(3) {
        if is_int {
            let a0 = crate::_src::ndarray_host::num_to_i128(av[chunk]);
            let a1 = crate::_src::ndarray_host::num_to_i128(av[chunk + 1]);
            let a2 = crate::_src::ndarray_host::num_to_i128(av[chunk + 2]);
            let b0 = crate::_src::ndarray_host::num_to_i128(bv[chunk]);
            let b1 = crate::_src::ndarray_host::num_to_i128(bv[chunk + 1]);
            let b2 = crate::_src::ndarray_host::num_to_i128(bv[chunk + 2]);
            out.push(crate::_src::ndarray_host::Num::I(a1 * b2 - a2 * b1));
            out.push(crate::_src::ndarray_host::Num::I(a2 * b0 - a0 * b2));
            out.push(crate::_src::ndarray_host::Num::I(a0 * b1 - a1 * b0));
        } else {
            let a0 = crate::_src::ndarray_host::num_to_f64(av[chunk]);
            let a1 = crate::_src::ndarray_host::num_to_f64(av[chunk + 1]);
            let a2 = crate::_src::ndarray_host::num_to_f64(av[chunk + 2]);
            let b0 = crate::_src::ndarray_host::num_to_f64(bv[chunk]);
            let b1 = crate::_src::ndarray_host::num_to_f64(bv[chunk + 1]);
            let b2 = crate::_src::ndarray_host::num_to_f64(bv[chunk + 2]);
            out.push(crate::_src::ndarray_host::Num::F(a1 * b2 - a2 * b1));
            out.push(crate::_src::ndarray_host::Num::F(a2 * b0 - a0 * b2));
            out.push(crate::_src::ndarray_host::Num::F(a0 * b1 - a1 * b0));
        }
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        target,
        crate::_src::ndarray_host::nums_to_storage(&out, dtype),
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
    let x_arr = ndarray_host(x)?;
    if !matches!(
        x_arr.dtype().kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "x argument to bincount must have an integer type",
        )));
    }
    if x_arr.shape().len() != 1 {
        return Err(shape_error("only 1-dimensional input supported."));
    }
    let xv: Vec<i128> = crate::_src::ndarray_host::storage_to_nums(x_arr.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_i128)
        .collect();
    let max_val = xv.iter().map(|&v| v.max(0) as usize).max().unwrap_or(0);
    let len = if xv.is_empty() {
        minlength
    } else {
        (max_val + 1).max(minlength)
    };
    if let Some(w) = weights {
        let wv = storage_to_f64_vec(ndarray_host(w)?)?;
        if wv.len() != xv.len() {
            return Err(shape_error("weights and x must have the same length"));
        }
        let mut out = vec![0.0_f64; len];
        for (&bin, &weight) in xv.iter().zip(wv.iter()) {
            out[bin.max(0) as usize] += weight;
        }
        let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::F32(out.into_iter().map(|v| v as f32).collect()),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    } else {
        let mut out = vec![0i32; len];
        for &bin in &xv {
            out[bin.max(0) as usize] += 1;
        }
        let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![len],
            crate::_src::ndarray_host::NdArrayStorage::I32(out),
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
    let av = storage_to_f64_vec(ndarray_host(a)?)?;
    let (lo, hi) = match range {
        Some((lo, hi)) => {
            if lo == hi {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            }
        }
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
    let mut counts = vec![0.0_f32; bins];
    for v in av {
        if v.is_nan() || v < lo || v > hi {
            continue;
        }
        let idx = if v == hi {
            bins - 1
        } else {
            ((v - lo) / width).floor() as usize
        };
        counts[idx.min(bins - 1)] += 1.0;
    }
    let c_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![bins],
        crate::_src::ndarray_host::NdArrayStorage::F32(counts),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let e_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![bins + 1],
        crate::_src::ndarray_host::NdArrayStorage::F32(edges),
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
            crate::_src::ndarray_host::NdArrayValue::from_storage(
                vec![],
                crate::_src::ndarray_host::NdArrayStorage::I32(vec![0]),
            )
            .map_err(|e| shape_error(e.to_string()))?,
        ) as CoreIrValue);
    }
    let mut total_u128 = 1u128;
    for &d in dims {
        total_u128 = total_u128.saturating_mul(d as u128);
    }
    if total_u128 > i32::MAX as u128 {
        return Err(shape_error("not large enough to hold flattened index"));
    }
    let shapes: Vec<Vec<usize>> = multi_index
        .iter()
        .map(host_shape)
        .collect::<Result<Vec<_>, _>>()?;
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let out_shape = broadcast_shapes(&shape_refs)?;
    let coords: Vec<Vec<i128>> = multi_index
        .iter()
        .map(|c| {
            let h = ndarray_host(c)?;
            let b = h
                .broadcast_to(&out_shape)
                .map_err(|e| shape_error(e.to_string()))?;
            Ok(crate::_src::ndarray_host::storage_to_nums(b.storage())
                .into_iter()
                .map(crate::_src::ndarray_host::num_to_i128)
                .collect())
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let n: usize = out_shape.iter().product();
    let mut out = vec![0i32; n];
    for i in 0..n {
        let mut flat = 0i128;
        for (axis, &dim) in dims.iter().enumerate() {
            let c = coords[axis][i];
            if c < 0 || c >= dim as i128 {
                return Err(shape_error("invalid entry in coordinates array"));
            }
            flat = flat * dim as i128 + c;
        }
        out[i] = flat as i32;
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        out_shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.unravel_index`: converts flat indices into coordinate arrays for the given `shape`.
pub fn unravel_index(indices: &CoreIrValue, shape: &[usize]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let idx_arr = ndarray_host(indices)?;
    let out_shape = idx_arr.shape().to_vec();
    let idx: Vec<i128> = crate::_src::ndarray_host::storage_to_nums(idx_arr.storage())
        .into_iter()
        .map(crate::_src::ndarray_host::num_to_i128)
        .collect();
    let rank = shape.len();
    let total: usize = shape.iter().product();
    let mut cols = vec![vec![0i32; idx.len()]; rank];
    for (pos, &flat_i) in idx.iter().enumerate() {
        let mut adjusted = flat_i;
        if adjusted < 0 {
            adjusted += total as i128;
        }
        let mut rem = adjusted.clamp(0, total.saturating_sub(1) as i128) as usize;
        for axis in (0..rank).rev() {
            let d = shape[axis];
            cols[axis][pos] = (rem % d) as i32;
            rem /= d;
        }
    }
    cols.into_iter()
        .map(|c| {
            let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
                out_shape.clone(),
                crate::_src::ndarray_host::NdArrayStorage::I32(c),
            )
            .map_err(|e| shape_error(e.to_string()))?;
            Ok(std::sync::Arc::new(arr) as CoreIrValue)
        })
        .collect()
}

/// `jnp.meshgrid`: return coordinate matrices from 1-D coordinate vectors (`indexing`: "xy" or "ij").
pub fn meshgrid(xi: &[CoreIrValue], indexing: &str) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if !matches!(indexing, "xy" | "ij") {
        return Err(shape_error("Valid values for indexing are 'xy' and 'ij'."));
    }
    if xi.is_empty() {
        return Ok(Vec::new());
    }
    for a in xi {
        if host_shape(a)?.len() > 1 {
            return Err(shape_error(
                "meshgrid inputs must be 0-D or 1-D arrays",
            ));
        }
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

/// `jnp.nanargmax`: return the index of the maximum value in the flattened array ignoring NaNs (`-1` if all-NaN).
pub fn nanargmax(a: &CoreIrValue) -> Result<isize, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(a)?)?;
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.into_iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i, v));
        }
    }
    Ok(best.map(|(i, _)| i as isize).unwrap_or(-1))
}

/// `jnp.nanargmin`: return the index of the minimum value in the flattened array ignoring NaNs (`-1` if all-NaN).
pub fn nanargmin(a: &CoreIrValue) -> Result<isize, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(a)?)?;
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.into_iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v < bv) {
            best = Some((i, v));
        }
    }
    Ok(best.map(|(i, _)| i as isize).unwrap_or(-1))
}

/// `jnp.gradient`: return the gradient of a 1-D array using second-order accurate central differences.
pub fn gradient(f: &CoreIrValue, spacing: f64) -> Result<CoreIrValue, CoreIrError> {
    let v = storage_to_f64_vec(ndarray_host(f)?)?;
    let n = v.len();
    if n < 2 {
        return Err(shape_error(
            "Shape of array too small to calculate a numerical gradient, at least 2 elements are required.",
        ));
    }
    let mut out = vec![0.0_f32; n];
    out[0] = ((v[1] - v[0]) / spacing) as f32;
    out[n - 1] = ((v[n - 1] - v[n - 2]) / spacing) as f32;
    for i in 1..n - 1 {
        out[i] = ((v[i + 1] - v[i - 1]) / (2.0 * spacing)) as f32;
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![n],
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.cov`: estimate covariance matrix of 1-D or 2-D array `m` (each row is a variable).
pub fn cov(m: &CoreIrValue, ddof: f64) -> Result<CoreIrValue, CoreIrError> {
    let arr = ndarray_host(m)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let (rows, cols) = match shape.as_slice() {
        [n] => (1, *n),
        [r, c] => (*r, *c),
        _ => return Err(shape_error("m has more than 2 dimensions")),
    };
    let out = if cols == 0 {
        vec![f32::NAN; rows * rows]
    } else {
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
        out
    };
    let out_shape = if rows == 1 { vec![] } else { vec![rows, rows] };
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        out_shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.corrcoef`: return Pearson product-moment correlation coefficients.
pub fn corrcoef(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let c = cov(x, 1.0)?;
    let c_arr = ndarray_host(&c)?;
    if c_arr.shape().is_empty() {
        let vals = storage_to_f64_vec(c_arr)?;
        let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
            vec![],
            crate::_src::ndarray_host::NdArrayStorage::F32(vec![(vals[0] / vals[0]) as f32]),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(res) as CoreIrValue);
    }
    let n = c_arr.shape()[0];
    let vals = storage_to_f64_vec(c_arr)?;
    let diag: Vec<f64> = (0..n).map(|i| vals[i * n + i].sqrt()).collect();
    let mut out = vec![0.0_f32; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (vals[i * n + j] / (diag[i] * diag[j])) as f32;
        }
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![n, n],
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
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
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    super::ufuncs::not_equal(&im, &zero)
}

/// `jnp.isreal`: returns a bool array where `imag(x) == 0`.
pub fn isreal(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let im = super::ufuncs::imag(x)?;
    let zero = super::array_creation::full(&[], crate::_src::ndarray_host::NdArrayScalar::F32(0.0))?;
    super::ufuncs::equal(&im, &zero)
}

/// `jnp.ediff1d`: differences between consecutive elements of the flattened array.
pub fn ediff1d(ary: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{Num, nums_to_storage, storage_to_nums};
    let arr = ndarray_host(ary)?;
    let dtype = arr.dtype();
    let vals = storage_to_nums(arr.storage());
    if vals.len() < 2 {
        let out = NdArrayValue::zeros(vec![0], dtype).map_err(|e| shape_error(e.to_string()))?;
        return Ok(std::sync::Arc::new(out) as CoreIrValue);
    }
    let out: Vec<Num> = vals
        .windows(2)
        .map(|w| match (w[1], w[0]) {
            (Num::I(b), Num::I(a)) => Num::I(b - a),
            (Num::U(b), Num::U(a)) => Num::U(b.wrapping_sub(a)),
            (Num::F(b), Num::F(a)) => Num::F(b - a),
            (Num::C(br, bi), Num::C(ar, ai)) => Num::C(br - ar, bi - ai),
            (b, a) => Num::F(
                crate::_src::ndarray_host::num_to_f64(b) - crate::_src::ndarray_host::num_to_f64(a),
            ),
        })
        .collect();
    let out_arr = NdArrayValue::from_storage(vec![out.len()], nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(out_arr) as CoreIrValue)
}

/// `jnp.flatnonzero`: return indices that are non-zero in the flattened version of `a`.
pub fn flatnonzero(a: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(a)?)?;
    let idx: Vec<i32> = vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| if v != 0.0 { Some(i as i32) } else { None })
        .collect();
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![idx.len()],
        crate::_src::ndarray_host::NdArrayStorage::I32(idx),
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
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.diag_indices_from`: return the indices to access the main diagonal from an array.
pub fn diag_indices_from(arr: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() < 2 {
        return Err(shape_error("input array must be at least 2-d"));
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
        return Err(shape_error("Only 2-D inputs are accepted"));
    }
    triu_indices(shape[0], k, Some(shape[1]))
}

/// `jnp.tril_indices_from`: return the indices for the lower-triangle of `arr`.
pub fn tril_indices_from(arr: &CoreIrValue, k: isize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = host_shape(arr)?;
    if shape.len() != 2 {
        return Err(shape_error("Only 2-D inputs are accepted"));
    }
    tril_indices(shape[0], k, Some(shape[1]))
}

/// `jnp.trim_zeros`: trim leading and/or trailing zeros along every axis (`trim`: "f", "b", "fb").
pub fn trim_zeros(filt: &CoreIrValue, trim: &str) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{Num, row_major_strides, storage_to_nums};
    let arr = ndarray_host(filt)?;
    let shape = arr.shape().to_vec();
    let rank = shape.len();
    if rank == 0 {
        return Ok(filt.clone());
    }
    let vals = storage_to_nums(arr.storage());
    let strides = row_major_strides(&shape);
    let trim_f = trim.contains('f') || trim.contains('F');
    let trim_b = trim.contains('b') || trim.contains('B');
    let mut mins = vec![usize::MAX; rank];
    let mut maxs = vec![0usize; rank];
    let mut any_nonzero = false;
    for (flat, &v) in vals.iter().enumerate() {
        let nonzero = match v {
            Num::I(i) => i != 0,
            Num::U(u) => u != 0,
            Num::F(f) => f != 0.0,
            Num::C(r, i) => r != 0.0 || i != 0.0,
        };
        if !nonzero {
            continue;
        }
        any_nonzero = true;
        let mut rem = flat;
        for d in 0..rank {
            let coord = rem / strides[d];
            rem %= strides[d];
            mins[d] = mins[d].min(coord);
            maxs[d] = maxs[d].max(coord);
        }
    }
    if !any_nonzero {
        let mut starts = vec![0usize; rank];
        let mut limits = shape.clone();
        for d in 0..rank {
            if trim_f && trim_b {
                limits[d] = 0;
            } else if trim_f {
                starts[d] = shape[d];
            } else if trim_b {
                limits[d] = 0;
            }
        }
        return crate::_src::lax::lax::slice(filt, &starts, &limits, None);
    }
    let starts: Vec<usize> = (0..rank)
        .map(|d| if trim_f { mins[d] } else { 0 })
        .collect();
    let limits: Vec<usize> = (0..rank)
        .map(|d| if trim_b { maxs[d] + 1 } else { shape[d] })
        .collect();
    crate::_src::lax::lax::slice(filt, &starts, &limits, None)
}

/// `jnp.extract`: return the elements of an array that satisfy some condition.
pub fn extract(condition: &CoreIrValue, arr: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{Num, nums_to_storage, storage_to_nums};
    let cond = storage_to_f64_vec(ndarray_host(condition)?)?;
    let a_host = ndarray_host(arr)?;
    let dtype = a_host.dtype();
    let vals = storage_to_nums(a_host.storage());
    let out: Vec<Num> = vals
        .into_iter()
        .zip(cond)
        .filter_map(|(v, c)| if c != 0.0 { Some(v) } else { None })
        .collect();
    let res = NdArrayValue::from_storage(vec![out.len()], nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.compress`: return selected slices of an array along given axis (flattened when `axis` is `None`).
pub fn compress(condition: &CoreIrValue, a: &CoreIrValue, axis: Option<isize>) -> Result<CoreIrValue, CoreIrError> {
    let cond_host = ndarray_host(condition)?;
    if cond_host.shape().len() != 1 {
        return Err(shape_error("condition must be a 1D array"));
    }
    let a_shape = host_shape(a)?;
    let target_len = match axis {
        None => a_shape.iter().product(),
        Some(ax) => a_shape[canonicalize_axis(ax, a_shape.len())?],
    };
    let cond_nums = crate::_src::ndarray_host::storage_to_nums(cond_host.storage());
    let mut indices = Vec::new();
    for (i, &c) in cond_nums.iter().enumerate() {
        let truthy = match c {
            crate::_src::ndarray_host::Num::I(v) => v != 0,
            crate::_src::ndarray_host::Num::U(v) => v != 0,
            crate::_src::ndarray_host::Num::F(v) => v != 0.0,
            crate::_src::ndarray_host::Num::C(r, im) => r != 0.0 || im != 0.0,
        };
        if truthy {
            if i >= target_len {
                return Err(shape_error("condition contains entries that are out of bounds"));
            }
            indices.push(i as i64);
        }
    }
    match axis {
        None => super::indexing::take(&ravel(a)?, &indices, Some(0)),
        Some(ax) => super::indexing::take(a, &indices, Some(ax)),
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
    use crate::_src::ndarray_host::{nums_to_storage, storage_to_nums};
    let arr = ndarray_host(a)?;
    let dtype = arr.dtype();
    let vals = storage_to_nums(arr.storage());
    let total: usize = new_shape.iter().product();
    let res = if vals.is_empty() {
        NdArrayValue::zeros(new_shape.to_vec(), dtype)
    } else {
        let out: Vec<_> = (0..total).map(|i| vals[i % vals.len()]).collect();
        NdArrayValue::from_storage(new_shape.to_vec(), nums_to_storage(&out, dtype))
    }
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.vander`: generate a Vandermonde matrix.
pub fn vander(x: &CoreIrValue, n: Option<usize>, increasing: bool) -> Result<CoreIrValue, CoreIrError> {
    let vals = storage_to_f64_vec(ndarray_host(x)?)?;
    let rows = vals.len();
    let cols = n.unwrap_or(rows);
    let mut out = Vec::with_capacity(rows * cols);
    for &v in &vals {
        for c in 0..cols {
            let exp = if increasing { c } else { cols - 1 - c };
            out.push(v.powi(exp as i32) as f32);
        }
    }
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![rows, cols],
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.packbits`: pack elements of a binary-valued array into bits in a uint8 array (flattened).
pub fn packbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bitorder, "big" | "little") {
        return Err(shape_error("'order' must be either 'little' or 'big'"));
    }
    let arr = ndarray_host(a)?;
    if !matches!(
        arr.dtype().kind(),
        crate::_src::dtypes::DTypeKind::SignedInteger
            | crate::_src::dtypes::DTypeKind::UnsignedInteger
            | crate::_src::dtypes::DTypeKind::Bool
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Expected an input array of integer or boolean data type",
        )));
    }
    let vals = crate::_src::ndarray_host::storage_to_nums(arr.storage());
    let big = bitorder == "big";
    let nbytes = vals.len().div_ceil(8);
    let mut out = vec![0u8; nbytes];
    for (i, &v) in vals.iter().enumerate() {
        let nonzero = match v {
            crate::_src::ndarray_host::Num::I(n) => n != 0,
            crate::_src::ndarray_host::Num::U(n) => n != 0,
            crate::_src::ndarray_host::Num::F(n) => n != 0.0,
            crate::_src::ndarray_host::Num::C(r, im) => r != 0.0 || im != 0.0,
        };
        if nonzero {
            let byte = i / 8;
            let bit = i % 8;
            let shift = if big { 7 - bit } else { bit };
            out[byte] |= 1u8 << shift;
        }
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![nbytes],
        crate::_src::ndarray_host::NdArrayStorage::U8(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.unpackbits`: unpack elements of a uint8 array into a binary-valued uint8 output array (flattened).
pub fn unpackbits(a: &CoreIrValue, bitorder: &str) -> Result<CoreIrValue, CoreIrError> {
    if !matches!(bitorder, "big" | "little") {
        return Err(shape_error("'order' must be either 'little' or 'big'"));
    }
    let arr = ndarray_host(a)?;
    let crate::_src::ndarray_host::NdArrayStorage::U8(bytes) = arr.storage() else {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Expected an input array of unsigned byte data type",
        )));
    };
    let big = bitorder == "big";
    let mut out = Vec::with_capacity(bytes.len() * 8);
    for &byte in bytes {
        for bit in 0..8 {
            let shift = if big { 7 - bit } else { bit };
            out.push((byte >> shift) & 1);
        }
    }
    let res = crate::_src::ndarray_host::NdArrayValue::from_storage(
        vec![out.len()],
        crate::_src::ndarray_host::NdArrayStorage::U8(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.delete`: return a new 1-D array with elements at `indices` removed.
pub fn delete(arr: &CoreIrValue, indices: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{nums_to_storage, storage_to_nums};
    let a = ndarray_host(arr)?;
    let dtype = a.dtype();
    let vals = storage_to_nums(a.storage());
    let n = vals.len();
    let mut drop_set = vec![false; n];
    for &idx in indices {
        let i = canonicalize_axis(idx, n)?;
        drop_set[i] = true;
    }
    let out: Vec<_> = vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| if drop_set[i] { None } else { Some(v) })
        .collect();
    let res = NdArrayValue::from_storage(vec![out.len()], nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.insert`: insert values before the given index in a flattened 1-D array.
pub fn insert(arr: &CoreIrValue, index: usize, values: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{nums_to_storage, numpy_promote, storage_to_nums};
    let a = ndarray_host(arr)?;
    let v = ndarray_host(values)?;
    let dtype = numpy_promote(a.dtype(), v.dtype()).map_err(|e| shape_error(e.to_string()))?;
    let mut base = storage_to_nums(a.storage());
    let ins = storage_to_nums(v.storage());
    let pos = index.min(base.len());
    let tail = base.split_off(pos);
    base.extend(ins);
    base.extend(tail);
    let res = NdArrayValue::from_storage(vec![base.len()], nums_to_storage(&base, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.choose`: construct an array from an index array and a list of choice arrays.
pub fn choose(a: &CoreIrValue, choices: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::ndarray_host::{num_to_i128, nums_to_storage, numpy_promote, storage_to_nums};
    if choices.is_empty() {
        return Err(shape_error("choices must be non-empty"));
    }
    let mut shapes = vec![host_shape(a)?];
    for c in choices {
        shapes.push(host_shape(c)?);
    }
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let out_shape = broadcast_shapes(&shape_refs)?;
    let mut dtype = value_dtype(&choices[0])?;
    for c in &choices[1..] {
        dtype = numpy_promote(dtype, value_dtype(c)?).map_err(|e| shape_error(e.to_string()))?;
    }
    let idx_b = ndarray_host(a)?
        .broadcast_to(&out_shape)
        .map_err(|e| shape_error(e.to_string()))?;
    let idx: Vec<i128> = storage_to_nums(idx_b.storage())
        .into_iter()
        .map(num_to_i128)
        .collect();
    let chs: Vec<Vec<crate::_src::ndarray_host::Num>> = choices
        .iter()
        .map(|c| {
            let b = ndarray_host(c)?
                .broadcast_to(&out_shape)
                .map_err(|e| shape_error(e.to_string()))?;
            Ok(storage_to_nums(b.storage()))
        })
        .collect::<Result<Vec<_>, CoreIrError>>()?;
    let mut out = Vec::with_capacity(idx.len());
    for (i, &ci) in idx.iter().enumerate() {
        if ci < 0 || ci >= chs.len() as i128 {
            return Err(shape_error("invalid entry in choice array"));
        }
        out.push(chs[ci as usize][i]);
    }
    let res = NdArrayValue::from_storage(out_shape, nums_to_storage(&out, dtype))
        .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(res) as CoreIrValue)
}

/// `jnp.modf`: return the fractional and integral parts of an array, element-wise.
pub fn modf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let arr = ndarray_host(x)?;
    let shape = arr.shape().to_vec();
    let vals = storage_to_f64_vec(arr)?;
    let mut frac = Vec::with_capacity(vals.len());
    let mut integ = Vec::with_capacity(vals.len());
    for v in vals {
        let i = v.trunc();
        integ.push(i as f32);
        frac.push((v - i) as f32);
    }
    let f_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape.clone(),
        crate::_src::ndarray_host::NdArrayStorage::F32(frac),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let i_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(integ),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(f_arr) as CoreIrValue,
        std::sync::Arc::new(i_arr) as CoreIrValue,
    ))
}

/// `jnp.frexp`: decompose elements into mantissa `m` and exponent `e` with `x = m * 2^e`.
pub fn frexp(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let arr = ndarray_host(x)?;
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
    let m_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape.clone(),
        crate::_src::ndarray_host::NdArrayStorage::F32(mant),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    let e_arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::I32(exp),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok((
        std::sync::Arc::new(m_arr) as CoreIrValue,
        std::sync::Arc::new(e_arr) as CoreIrValue,
    ))
}

/// `jnp.nextafter`: return the next floating-point value after `x1` towards `x2`.
pub fn nextafter(x1: &CoreIrValue, x2: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = ndarray_host(x1)?;
    let b = ndarray_host(x2)?;
    let shape = broadcast_shapes(&[a.shape(), b.shape()])?;
    let a_b = a.broadcast_to(&shape).map_err(|e| shape_error(e.to_string()))?;
    let b_b = b.broadcast_to(&shape).map_err(|e| shape_error(e.to_string()))?;
    let v1 = storage_to_f64_vec(a_b)?;
    let v2 = storage_to_f64_vec(b_b)?;
    let out: Vec<f32> = v1
        .into_iter()
        .zip(v2)
        .map(|(x, y)| {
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
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// `jnp.spacing`: return the distance between `x` and the nearest adjacent representable float.
pub fn spacing(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = ndarray_host(x)?;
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
    let arr = crate::_src::ndarray_host::NdArrayValue::from_storage(
        shape,
        crate::_src::ndarray_host::NdArrayStorage::F32(out),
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

impl IntoArray for NdArrayValue {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(self) as CoreIrValue)
    }
}

impl IntoArray for &NdArrayValue {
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
        let arr = NdArrayValue::from_storage(
            Vec::new(),
            crate::_src::ndarray_host::NdArrayStorage::Bool(vec![self]),
        )
        .map_err(|e| shape_error(e.to_string()))?;
        Ok(std::sync::Arc::new(arr) as CoreIrValue)
    }
}

impl IntoArray for Vec<f32> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self)) as CoreIrValue)
    }
}

impl IntoArray for &[f32] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl<const N: usize> IntoArray for [f32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl<const N: usize> IntoArray for &[f32; N] {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        Ok(std::sync::Arc::new(NdArrayValue::from_vec_f32(self.to_vec())) as CoreIrValue)
    }
}

impl IntoArray for Vec<f64> {
    fn into_jax_array(self) -> Result<CoreIrValue, CoreIrError> {
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::F64(self),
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
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::I32(self),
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
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::I64(self),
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
        let arr = NdArrayValue::from_storage(
            vec![self.len()],
            crate::_src::ndarray_host::NdArrayStorage::Bool(self),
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

/// `jnp.asarray`: convert Rust scalars, slices, arrays, `Vec`s, `NdArrayValue`,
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
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::F32(values.to_vec()),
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
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::F64(values.to_vec()),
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
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::I32(values.to_vec()),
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
    let arr = NdArrayValue::from_storage(
        shape.to_vec(),
        crate::_src::ndarray_host::NdArrayStorage::I64(values.to_vec()),
    )
    .map_err(|e| shape_error(e.to_string()))?;
    Ok(std::sync::Arc::new(arr) as CoreIrValue)
}

/// Construct a 0-D `Float32` scalar [`CoreIrValue`].
pub fn scalar_f32(value: f32) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::F32(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Float64` scalar [`CoreIrValue`].
pub fn scalar_f64(value: f64) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::F64(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Int32` scalar [`CoreIrValue`].
pub fn scalar_i32_val(value: i32) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::I32(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}

/// Construct a 0-D `Int64` scalar [`CoreIrValue`].
pub fn scalar_i64(value: i64) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(
        Vec::new(),
        crate::_src::ndarray_host::NdArrayStorage::I64(vec![value]),
    )
    .expect("0-D scalar storage");
    std::sync::Arc::new(arr) as CoreIrValue
}
