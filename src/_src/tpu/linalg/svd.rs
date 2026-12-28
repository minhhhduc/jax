//! Front-end contract for `jax/_src/tpu/linalg/svd.py`.

use std::any::Any;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::NdArrayValue;
use crate::scipy::linalg;

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn host(value: &CoreIrValue) -> Result<&NdArrayValue, CoreIrError> {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .ok_or_else(|| source_error(SourceErrorClass::TypeError, "expected a host array"))
}

fn slice(value: CoreIrValue, ranges: &[(usize, usize)]) -> Result<CoreIrValue, CoreIrError> {
    let array = host(&value)?;
    let array = array
        .slice_ranges(ranges)
        .map_err(|error| source_error(SourceErrorClass::ValueError, error.to_string()))?;
    Ok(Arc::new(array) as CoreIrValue)
}

/// Static arguments accepted by TPU `svd`.
#[derive(Clone, Debug)]
pub struct SvdOptions {
    pub full_matrices: bool,
    pub compute_uv: bool,
    pub hermitian: bool,
    pub max_iterations: usize,
    pub subset_by_index: Option<(isize, isize)>,
}

impl Default for SvdOptions {
    fn default() -> Self {
        Self {
            full_matrices: false,
            compute_uv: true,
            hermitian: false,
            max_iterations: 10,
            subset_by_index: None,
        }
    }
}

/// `jax._src.tpu.linalg.svd.svd`, delegating dense work to faer.
pub fn svd(
    a: &CoreIrValue,
    options: SvdOptions,
) -> Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let shape = host(a)?.shape().to_vec();
    if shape.len() != 2 {
        return Err(source_error(
            SourceErrorClass::ValueError,
            "svd supports 2-dimensional inputs",
        ));
    }
    let rank = shape[0].min(shape[1]) as isize;
    let subset = options.subset_by_index;
    if let Some((start, end)) = subset {
        if start >= end {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "Got empty index range in subset_by_index.",
            ));
        }
        if start < 0 {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "Indices in subset_by_index must be non-negative.",
            ));
        }
        if end > rank {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "Index in subset_by_index[1] exceeds matrix size.",
            ));
        }
        if options.full_matrices && (start, end) != (0, rank) {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "full_matrices and subset_by_index cannot be both be set.",
            ));
        }
    }
    if options.full_matrices {
        return Err(source_error(
            SourceErrorClass::NotImplementedError,
            "The TPU full_matrices SVD lowering is native and not translated",
        ));
    }
    if options.hermitian {
        return Err(source_error(
            SourceErrorClass::NotImplementedError,
            "The TPU hermitian SVD lowering is native and not translated",
        ));
    }

    let (mut u, mut values, mut vh) = linalg::svd(a, false, options.compute_uv)?;
    let Some((start, end)) = subset else {
        return Ok((u, values, vh));
    };
    let start = start as usize;
    let end = end as usize;
    values = slice(values, &[(start, end)])?;
    if options.compute_uv {
        let u_value = u.take().ok_or_else(|| {
            source_error(
                SourceErrorClass::RuntimeError,
                "svd backend did not return U",
            )
        })?;
        let vh_value = vh.take().ok_or_else(|| {
            source_error(
                SourceErrorClass::RuntimeError,
                "svd backend did not return Vh",
            )
        })?;
        let rows = host(&u_value)?.shape()[0];
        let cols = host(&vh_value)?.shape()[1];
        u = Some(slice(u_value, &[(0, rows), (start, end)])?);
        vh = Some(slice(vh_value, &[(start, end), (0, cols)])?);
    }
    Ok((u, values, vh))
}
