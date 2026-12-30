//! Shape, indexing, and orchestration helpers from jax/_src/numpy/lax_numpy.py.

use super::array_creation::zeros;
use super::indexing::take;
use super::reductions::sum;
use super::ufuncs::{add, equal, greater_equal, less_equal};
use crate::_src::array::{Array as NativeArray, PjrtElement};
use crate::_src::core::{
    CoreIrError, CoreIrValue, JaxprParams, PrimitiveRef, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::interpreters::partial_eval::{
    current_active_dynamic_trace, DynamicJaxprTracer,
};
use crate::_src::api::trace_primitive;
use crate::_src::core::aval_shape;
use crate::_src::lax::lax;
use crate::_src::literals::{TypedComplex, TypedFloat, TypedInt};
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
    // Source `promote_shapes` relies on lax's own broadcast rule unless both operands are
    // non-scalar with different ranks: equal ranks, or a rank-0 operand, reach the
    // primitive unchanged and lowering inserts the elementwise `broadcast_in_dim`.
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
    if !x_shape.is_empty() && !y_shape.is_empty() && x_shape.len() != y_shape.len() {
        let result_rank = broadcast_shapes(&[x_shape.as_slice(), y_shape.as_slice()])?.len();
        let x = broadcast_to_rank(x, result_rank)?;
        let y = broadcast_to_rank(y, result_rank)?;
        return apply(primitive, &[x, y], JaxprParams::default());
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

pub(crate) fn is_tracing() -> bool {
    current_active_dynamic_trace().is_some()
}

/// Transfer a host `ndarray` view onto the default PJRT device and return its
/// native [`NativeArray`] handle as a [`CoreIrValue`] (never the public facade).
pub(crate) fn device_put_core<T: PjrtElement>(
    view: ndarray::ArrayViewD<'_, T>,
) -> Result<CoreIrValue, CoreIrError> {
    let array = crate::device_put_default(view)?;
    let native = array.as_native().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            "device_put_default returned a non-concrete array",
        ))
    })?;
    Ok(std::sync::Arc::new(native.clone()) as CoreIrValue)
}

/// Copy a concrete PJRT-backed [`CoreIrValue`] back to host storage as an
/// [`ndarray::ArrayD<T>`].
pub(crate) fn device_to_ndarray<T: PjrtElement>(
    value: &CoreIrValue,
) -> Result<ndarray::ArrayD<T>, CoreIrError> {
    if is_dynamic_tracer(value) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ConcretizationTypeError,
            "Abstract tracer value encountered where concrete value is expected",
        )));
    }
    let array = (&**value as &dyn std::any::Any)
        .downcast_ref::<NativeArray>()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "expected a concrete PJRT-backed Array operand",
            ))
        })?;
    array.to_host::<T>()
}

/// Construct a 0-D scalar [`CoreIrValue`]: uses the existing typed scalar
/// constant when tracing, or transfers directly to PJRT when eager.
pub(crate) fn scalar_const<T: PjrtElement>(
    value: T,
    typed: impl FnOnce() -> CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    if is_tracing() {
        Ok(typed())
    } else {
        device_put_core(ndarray::arr0(value).into_dyn().view())
    }
}

pub(crate) fn host_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    let any = &**value as &dyn std::any::Any;
    if let Some(array) = any.downcast_ref::<NativeArray>() {
        return Ok(array.shape().to_vec());
    }
    if let Some(tracer) = any.downcast_ref::<DynamicJaxprTracer>() {
        return aval_shape(&tracer.aval());
    }
    if any.downcast_ref::<TypedInt>().is_some()
        || any.downcast_ref::<TypedFloat>().is_some()
        || any.downcast_ref::<TypedComplex>().is_some()
        || any.downcast_ref::<bool>().is_some()
    {
        return Ok(Vec::new());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "numpy operations require an array or traced operand",
    )))
}

pub(crate) fn value_dtype(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    let any = &**value as &dyn std::any::Any;
    if let Some(array) = any.downcast_ref::<NativeArray>() {
        return Ok(array.dtype());
    }
    if let Some(tracer) = any.downcast_ref::<DynamicJaxprTracer>() {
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
    if let Some(v) = any.downcast_ref::<TypedInt>() {
        return Ok(v.dtype());
    }
    if let Some(v) = any.downcast_ref::<TypedFloat>() {
        return Ok(v.dtype());
    }
    if let Some(v) = any.downcast_ref::<TypedComplex>() {
        return Ok(v.dtype());
    }
    if any.downcast_ref::<bool>().is_some() {
        return Ok(DType::Bool);
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "numpy operations require an array or traced operand",
    )))
}

pub(crate) fn promotion_dtype_and_weak(value: &CoreIrValue) -> Result<(DType, bool), CoreIrError> {
    if let Some(array) = value.downcast_ref::<NativeArray>() {
        return Ok((array.dtype(), false));
    }
    if let Some(tracer) = value.downcast_ref::<DynamicJaxprTracer>() {
        return tracer.aval().comparison()
            .map(|cmp| (cmp.dtype, cmp.weak_type))
            .ok_or_else(|| crate::_src::core::type_error("numpy operations require a shaped abstract value"));
    }
    crate::_src::dtypes::dtype_and_weaktype(value).map_err(CoreIrError::Source)
}

fn scalar_i32(value: i32) -> Result<CoreIrValue, CoreIrError> {
    scalar_i32_val(value)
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

/// `lax.broadcast_to_rank`: prepend singleton dimensions only; equal rank is
/// the identity (`jax/_src/lax/lax.py:3178-3185`).
pub(crate) fn broadcast_to_rank(
    x: &CoreIrValue,
    rank: usize,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.len() == rank {
        return Ok(CoreIrValue::clone(x));
    }
    if shape.len() > rank {
        return Err(shape_error(format!(
            "cannot broadcast array with shape {shape:?} to rank {rank}"
        )));
    }
    let mut padded = vec![1usize; rank - shape.len()];
    padded.extend_from_slice(&shape);
    broadcast_to(x, &padded)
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
    let ps = host_shape(predicate)?;
    let xs = host_shape(x)?;
    let ys = host_shape(y)?;
    let (p, xv, yv) = if ps == xs && xs == ys {
        (predicate.clone(), x.clone(), y.clone())
    } else {
        let target = super::util::broadcast_shapes(&[ps.as_slice(), xs.as_slice(), ys.as_slice()])?;
        let pb = if ps == target {
            predicate.clone()
        } else {
            broadcast_to(predicate, &target)?
        };
        let xb = if xs == target {
            x.clone()
        } else {
            broadcast_to(x, &target)?
        };
        let yb = if ys == target {
            y.clone()
        } else {
            broadcast_to(y, &target)?
        };
        (pb, xb, yb)
    };
    apply(
        lax::select_p(),
        &[p, yv, xv],
        JaxprParams::default(),
    )
}

pub fn clip(
    x: &CoreIrValue,
    min: Option<&CoreIrValue>,
    max: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    let mut clipped = if let Some(minimum) = min {
        super::ufuncs::maximum(minimum, x)?
    } else {
        x.clone()
    };
    if let Some(maximum) = max {
        clipped = super::ufuncs::minimum(maximum, &clipped)?;
    }
    Ok(clipped)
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
            current = zeros(&zero_shape, value_dtype(&current)?)?;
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


mod array_ops;
mod extras_into;

pub use self::array_ops::*;
pub use self::extras_into::*;
