//! Elementwise and shape operations from `jax/_src/numpy/lax_numpy.py`.
//!
//! The translated functions call the same `lax` primitives as the source and
//! execute them through the host-array evaluation seam
//! ([`eval_primitive_host`]) so eager results match the jaxpr evaluator. This
//! is the reference execution path until PJRT/XLA lowering is available.

use num_bigint::BigInt;

use crate::_src::abstract_arrays::dtype_config;
use crate::_src::core::{
    CoreIrError, CoreIrValue, JaxprParams, PrimitiveRef, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::{self, ArrayDType, DType, DTypeInput};
use crate::_src::host_array::{HostArray, HostArrayError, HostScalar};
use crate::_src::lax::eval::eval_primitive_host;
use crate::_src::lax::lax;
use crate::_src::tree_util::{PyTreeTuple, PyTreeValue};

fn shape_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn parameter(name: &str, value: CoreIrValue) -> (String, CoreIrValue) {
    (name.to_owned(), value)
}

fn int_tuple(values: &[usize]) -> CoreIrValue {
    std::sync::Arc::new(PyTreeTuple(
        values
            .iter()
            .map(|value| std::sync::Arc::new(BigInt::from(*value)) as PyTreeValue)
            .collect(),
    ))
}

fn isize_tuple(values: &[isize]) -> CoreIrValue {
    std::sync::Arc::new(PyTreeTuple(
        values
            .iter()
            .map(|value| std::sync::Arc::new(BigInt::from(*value)) as PyTreeValue)
            .collect(),
    ))
}

fn params(entries: Vec<(String, CoreIrValue)>) -> JaxprParams {
    std::sync::Arc::new(std::sync::RwLock::new(entries.into_iter().collect()))
}

fn apply(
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

fn unary(primitive: &PrimitiveRef, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    apply(primitive, std::slice::from_ref(x), JaxprParams::default())
}

fn binary(
    primitive: &PrimitiveRef,
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    apply(primitive, &[x.clone(), y.clone()], JaxprParams::default())
}

macro_rules! unary_op {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                unary(lax::$prim(), x)
            }
        )*
    };
}

macro_rules! binary_op {
    ($($name:ident => $prim:ident),* $(,)?) => {
        $(
            pub fn $name(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
                binary(lax::$prim(), x, y)
            }
        )*
    };
}

unary_op!(
    negative => neg_p,
    abs => abs_p,
    sin => sin_p,
    cos => cos_p,
    tan => tan_p,
    arcsin => asin_p,
    arccos => acos_p,
    arctan => atan_p,
    sinh => sinh_p,
    cosh => cosh_p,
    tanh => tanh_p,
    exp => exp_p,
    exp2 => exp2_p,
    expm1 => expm1_p,
    log => log_p,
    log1p => log1p_p,
    log2 => log2_p,
    sqrt => sqrt_p,
    cbrt => cbrt_p,
    floor => floor_p,
    ceil => ceil_p,
    sign => sign_p,
    reciprocal => reciprocal_p,
    logical_not => not_p,
);

binary_op!(
    add => add_p,
    subtract => sub_p,
    multiply => mul_p,
    divide => div_p,
    remainder => rem_p,
    true_divide => div_p,
    power => pow_p,
    maximum => max_p,
    minimum => min_p,
    equal => eq_p,
    not_equal => ne_p,
    less => lt_p,
    less_equal => le_p,
    greater => gt_p,
    greater_equal => ge_p,
    logical_and => and_p,
    logical_or => or_p,
);

/// `jnp.logaddexp` over the host reference seam.
pub fn logaddexp(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let left = host_array(x)?;
    let right = host_array(y)?;
    let inputs = [
        DTypeInput::Array(ArrayDType::strong(left.dtype())),
        DTypeInput::Array(ArrayDType::strong(right.dtype())),
    ];
    let config = dtype_config();
    let (dtype, _) = dtypes::lattice_builtin_result_type(&config, &inputs)
        .map_err(|error| type_error(error.to_string()))?;
    let dtype = dtypes::canonicalize_dtype(&config, dtypes::to_inexact_dtype(dtype));
    let left = left
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?;
    let right = right
        .cast(dtype)
        .map_err(|error| shape_error(error.to_string()))?;
    let result = crate::_src::lax_reference::logaddexp(&left, &right)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(result) as CoreIrValue)
}

/// `jnp.square`: `lax.square` is the multiply-based reference rule.
pub fn square(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(lax::square_p(), x)
}

/// `jnp.positive`: identity for numeric arrays in the source.
pub fn positive(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    Ok(x.clone())
}

fn canonicalize_axis(axis: isize, rank: usize) -> Result<usize, CoreIrError> {
    let rank_i = rank as isize;
    let axis = if axis < 0 { axis + rank_i } else { axis };
    if axis < 0 || axis >= rank_i {
        return Err(shape_error(format!(
            "axis {axis} is out of bounds for array of dimension {rank}"
        )));
    }
    Ok(axis as usize)
}

/// `jnp.reshape`.
pub fn reshape(x: &CoreIrValue, new_shape: &[isize]) -> Result<CoreIrValue, CoreIrError> {
    apply(
        lax::reshape_p(),
        std::slice::from_ref(x),
        params(vec![parameter("new_sizes", isize_tuple(new_shape))]),
    )
}

/// `jnp.transpose` (`axes=None` reverses the dimensions).
pub fn transpose(x: &CoreIrValue, axes: Option<&[isize]>) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let permutation: Vec<usize> = match axes {
        None => (0..shape.len()).rev().collect(),
        Some(axes) => {
            if axes.len() != shape.len() {
                return Err(shape_error(format!(
                    "transpose axes length {} does not match rank {}",
                    axes.len(),
                    shape.len()
                )));
            }
            let mut permutation = Vec::with_capacity(axes.len());
            for axis in axes {
                permutation.push(canonicalize_axis(*axis, shape.len())?);
            }
            permutation
        }
    };
    apply(
        lax::transpose_p(),
        std::slice::from_ref(x),
        params(vec![parameter("permutation", int_tuple(&permutation))]),
    )
}

/// `jnp.squeeze` (`axis=None` drops every size-1 dimension).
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
            for value in axes {
                let axis = canonicalize_axis(*value, shape.len())?;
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

/// `jnp.expand_dims`.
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

/// `jnp.broadcast_to`.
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

/// `jnp.concatenate`.
pub fn concatenate(arrays: &[CoreIrValue], axis: isize) -> Result<CoreIrValue, CoreIrError> {
    if arrays.is_empty() {
        return Err(shape_error(
            "concatenate requires a non-empty sequence of arrays",
        ));
    }
    let shape = host_shape(&arrays[0])?;
    let axis = canonicalize_axis(axis, shape.len())?;
    apply(
        lax::concatenate_p(),
        arrays,
        params(vec![parameter(
            "dimension",
            std::sync::Arc::new(BigInt::from(axis)) as CoreIrValue,
        )]),
    )
}

/// `jnp.stack`.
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

/// `jnp.astype` / `lax.convert_element_type`.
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

fn host_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .map(|array| array.shape().to_vec())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "numpy host operations require a host array operand",
            ))
        })
}

// ---------------------------------------------------------------------------
// Array creation and reductions
//
// The source routes reductions through `lax.reduce` with a reducer jaxpr;
// until a host lowering for that higher-order primitive exists, the eager seam
// applies the equivalent `HostArray` kernels, which define the same
// sum/prod/max/min/any/all/mean values for the supported dtypes.
// ---------------------------------------------------------------------------

fn host_array(value: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "numpy host operations require a host array operand",
            ))
        })
}

type HostReduceFn = fn(&HostArray, Option<&[isize]>, bool) -> Result<HostArray, HostArrayError>;

fn reduce_with(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
    reduce: HostReduceFn,
) -> Result<CoreIrValue, CoreIrError> {
    let array =
        reduce(host_array(x)?, axis, keepdims).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.sum`.
pub fn sum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::sum)
}

/// `jnp.prod`.
pub fn prod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::prod)
}

/// `jnp.max`.
pub fn max(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::max)
}

/// `jnp.min`.
pub fn min(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::min)
}

/// `jnp.mean`.
pub fn mean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::mean)
}

/// `jnp.any`.
pub fn any(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::any)
}

/// `jnp.all`.
pub fn all(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::all)
}

/// `jnp.zeros`.
pub fn zeros(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array =
        HostArray::zeros(shape.to_vec(), dtype).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.select`: chained two-case `where` over the condition list.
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

/// `jnp.ones`.
pub fn ones(shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array =
        HostArray::ones(shape.to_vec(), dtype).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.full`.
pub fn full(shape: &[usize], value: HostScalar) -> Result<CoreIrValue, CoreIrError> {
    let array =
        HostArray::full(shape.to_vec(), value).map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.array` for a flat `f32` literal buffer.
pub fn array(values: Vec<f32>) -> CoreIrValue {
    std::sync::Arc::new(HostArray::from_vec_f32(values)) as CoreIrValue
}

/// `jnp.arange` over `f32` values with the source's half-open range semantics.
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

/// `jnp.where` for the two-case (predicate, x, y) form.
///
/// The source lowers this to `lax.select`, whose predicate is a boolean array
/// and whose cases must share a dtype; the host seam enforces the same rules.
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

fn bound_scalar(dtype: DType, lower: bool) -> Result<CoreIrValue, CoreIrError> {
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

/// `jnp.clip` with optional bounds (`None` selects the dtype's limit).
pub fn clip(
    x: &CoreIrValue,
    min: Option<&CoreIrValue>,
    max: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    if min.is_none() && max.is_none() {
        return Err(shape_error("clip requires at least one of a_min or a_max"));
    }
    let dtype = host_array(x)?.dtype();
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

/// `jnp.isfinite`.
pub fn isfinite(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary(lax::is_finite_p(), x)
}

fn host_predicate(
    x: &CoreIrValue,
    op: crate::_src::host_array::UnOp,
) -> Result<CoreIrValue, CoreIrError> {
    let array = host_array(x)?
        .unary(op)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.isnan`.
pub fn isnan(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    host_predicate(x, crate::_src::host_array::UnOp::IsNan)
}

/// `jnp.isinf`.
pub fn isinf(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    host_predicate(x, crate::_src::host_array::UnOp::IsInf)
}

/// `jnp.dot` for 1-D and 2-D operands.
///
/// N-D `np.dot`/`matmul` batching semantics are not translated yet; those ranks
/// report an explicit error instead of computing a different contraction.
pub fn dot(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
    let dims = match (x_shape.len(), y_shape.len()) {
        (1, 1) => ((vec![0], vec![0]), (vec![], vec![])),
        (1, 2) => ((vec![0], vec![0]), (vec![], vec![])),
        (2, 1) => ((vec![1], vec![0]), (vec![], vec![])),
        (2, 2) => ((vec![1], vec![0]), (vec![], vec![])),
        _ => {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!(
                    "jnp.dot with operand ranks {x_shape:?} and {y_shape:?} requires the \
                     untranslated N-D contraction path"
                ),
            )));
        }
    };
    crate::_src::lax::lax::dot_general(x, y, &dims)
}

/// `jnp.matmul` for rank-2 operands (batched matmul stays untranslated).
pub fn matmul(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
    if x_shape.len() != 2 || y_shape.len() != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!(
                "jnp.matmul with operand ranks {x_shape:?} and {y_shape:?} requires the \
                 untranslated batched matmul path"
            ),
        )));
    }
    crate::_src::lax::lax::dot_general(x, y, &((vec![1], vec![0]), (vec![], vec![])))
}

/// `jnp.pad` with the constant mode (other modes stay untranslated).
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

/// `jnp.eye`.
pub fn eye(size: usize, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let rows = crate::_src::lax::lax::iota(DType::Int32, &[size, size], 0)?;
    let columns = crate::_src::lax::lax::iota(DType::Int32, &[size, size], 1)?;
    let equal = crate::_src::lax::lax::eq(&rows, &columns)?;
    astype(&equal, dtype)
}

/// `jnp.ravel`.
pub fn ravel(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    reshape(x, &[-1])
}

/// `jnp.swapaxes`.
pub fn swapaxes(x: &CoreIrValue, axis1: isize, axis2: isize) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    let rank = shape.len();
    let first = canonicalize_axis(axis1, rank)?;
    let second = canonicalize_axis(axis2, rank)?;
    let mut permutation: Vec<isize> = (0..rank as isize).collect();
    permutation.swap(first, second);
    transpose(x, Some(&permutation))
}

/// `jnp.moveaxis` for a single source/destination axis.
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

/// `jnp.take` with constant indices along `axis` (`axis=None` flattens first).
///
/// Array-valued indices and the `mode` argument belong to the untranslated
/// gather lowering; this binding covers constant index lists.
pub fn take(
    x: &CoreIrValue,
    indices: &[i64],
    axis: Option<isize>,
) -> Result<CoreIrValue, CoreIrError> {
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let rank = host_shape(&source)?.len();
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let array = host_array(&source)?
        .take(indices, axis)
        .map_err(|error| shape_error(error.to_string()))?;
    Ok(std::sync::Arc::new(array) as CoreIrValue)
}

/// `jnp.repeat` for a scalar repeat count along `axis` (`axis=None` flattens).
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

/// `jnp.tile`.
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

/// `jnp.argmax` (`axis=None` flattens first).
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

/// `jnp.argmin` (`axis=None` flattens first).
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

fn cumulative(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
    op: crate::_src::host_array::CumulativeOp,
) -> Result<CoreIrValue, CoreIrError> {
    let source = match axis {
        Some(_) => x.clone(),
        None => ravel(x)?,
    };
    let rank = host_shape(&source)?.len();
    let axis = match axis {
        Some(axis) => canonicalize_axis(axis, rank)?,
        None => 0,
    };
    let array = host_array(&source)?
        .cumulative(op, axis)
        .map_err(|error| shape_error(error.to_string()))?;
    let result: CoreIrValue = std::sync::Arc::new(array);
    match dtype {
        Some(dtype) if dtype != host_array(&result)?.dtype() => astype(&result, dtype),
        _ => Ok(result),
    }
}

/// `jnp.cumsum`.
pub fn cumsum(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::host_array::CumulativeOp::Sum)
}

/// `jnp.cumprod`.
pub fn cumprod(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::host_array::CumulativeOp::Prod)
}

/// `jnp.atleast_1d`.
pub fn atleast_1d(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if host_shape(x)?.is_empty() {
        reshape(x, &[1])
    } else {
        Ok(x.clone())
    }
}

/// `jnp.atleast_2d`.
pub fn atleast_2d(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    match shape.len() {
        0 => reshape(x, &[1, 1]),
        1 => reshape(x, &[1, shape[0] as isize]),
        _ => Ok(x.clone()),
    }
}

/// `jnp.atleast_3d`.
pub fn atleast_3d(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    match shape.len() {
        0 => reshape(x, &[1, 1, 1]),
        1 => reshape(x, &[1, shape[0] as isize, 1]),
        2 => reshape(x, &[shape[0] as isize, shape[1] as isize, 1]),
        _ => Ok(x.clone()),
    }
}

/// `jnp.hstack`: 1-D inputs concatenate along 0, higher ranks along 1.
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

/// `jnp.vstack`: promote to 2-D and concatenate along axis 0.
pub fn vstack(arrays: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
    if arrays.is_empty() {
        return Err(shape_error(
            "vstack requires a non-empty sequence of arrays",
        ));
    }
    let promoted: Vec<CoreIrValue> = arrays.iter().map(atleast_2d).collect::<Result<_, _>>()?;
    concatenate(&promoted, 0)
}

/// `jnp.linspace` for scalar endpoints and an explicit result dtype.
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

/// `jnp.logspace` for scalar exponents and an explicit result dtype.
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

// ---------------------------------------------------------------------------
// Diagonal and triangle helpers
// ---------------------------------------------------------------------------

fn scalar_i32(value: i32) -> Result<CoreIrValue, CoreIrError> {
    full(&[], HostScalar::I64(value as i64))
}

fn iota_2d(rows: usize, columns: usize, dimension: usize) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::lax::lax::iota(DType::Int32, &[rows, columns], dimension)
}

/// Row-major index grid `rows[i, j] = i` and `columns[i, j] = j`.
fn index_grids(rows: usize, columns: usize) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    Ok((iota_2d(rows, columns, 0)?, iota_2d(rows, columns, 1)?))
}

fn zeros_like_array(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    zeros(&shape, host_array(x)?.dtype())
}

/// `jnp.triu`.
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

/// `jnp.tril`.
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

/// `jnp.trace` (2-D input, summed along the main diagonal).
pub fn trace(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let shape = host_shape(x)?;
    if shape.len() != 2 {
        return Err(shape_error("trace requires a 2-D array"));
    }
    let diagonal = diag(x, 0)?;
    sum(&diagonal, None, false)
}

/// `jnp.outer`.
pub fn outer(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
    if a_shape.len() != 1 || b_shape.len() != 1 {
        return Err(shape_error("outer requires 1-D operands"));
    }
    let column = reshape(a, &[a_shape[0] as isize, 1])?;
    let row = reshape(b, &[1, b_shape[0] as isize])?;
    multiply(&column, &row)
}

/// `jnp.diag`: builds a matrix from a 1-D vector (`k` offsets the diagonal) or
/// extracts the main diagonal of a 2-D matrix.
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
