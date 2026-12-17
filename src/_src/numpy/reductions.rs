//! Reduction helpers from jax/_src/numpy/reductions.py.

use super::lax_numpy::{astype, canonicalize_axis, host_array, host_shape, ravel, shape_error};
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostArrayError};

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

pub fn sum(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::sum)
}

pub fn prod(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::prod)
}

pub fn max(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::max)
}

pub fn min(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::min)
}

pub fn mean(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::mean)
}

pub fn any(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::any)
}

pub fn all(
    x: &CoreIrValue,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<CoreIrValue, CoreIrError> {
    reduce_with(x, axis, keepdims, HostArray::all)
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

pub fn cumsum(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::host_array::CumulativeOp::Sum)
}

pub fn cumprod(
    x: &CoreIrValue,
    axis: Option<isize>,
    dtype: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    cumulative(x, axis, dtype, crate::_src::host_array::CumulativeOp::Prod)
}
