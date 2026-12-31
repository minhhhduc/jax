//! Front-end contract for `jax/_src/tpu/linalg/eigh.py`.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::lax::lax::slice;
use crate::_src::numpy::lax_numpy;
use crate::_src::lax::lax::{Precision, PrecisionLike};
use crate::scipy::linalg;

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

/// Static arguments accepted by TPU `eigh`.
#[derive(Clone, Debug)]
pub struct EighOptions {
    pub precision: PrecisionLike,
    pub termination_size: usize,
    pub n: Option<usize>,
    pub sort_eigenvalues: bool,
    pub subset_by_index: Option<(isize, isize)>,
}

impl Default for EighOptions {
    fn default() -> Self {
        Self {
            precision: PrecisionLike::Single(Precision::Highest),
            termination_size: 256,
            n: None,
            sort_eigenvalues: true,
            subset_by_index: None,
        }
    }
}

/// `jax._src.tpu.linalg.eigh.eigh`, with dense work delegated to faer.
pub fn eigh(
    h: &CoreIrValue,
    options: EighOptions,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let shape = lax_numpy::shape(h)?;
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(source_error(
            SourceErrorClass::TypeError,
            format!("Input H of shape {shape:?} must be square."),
        ));
    }
    if options.termination_size == 0 {
        return Err(source_error(
            SourceErrorClass::ValueError,
            "termination_size must be positive",
        ));
    }
    let size = shape[0];
    if options.n.is_some_and(|n| n > size) {
        return Err(source_error(
            SourceErrorClass::ValueError,
            "Static size must be greater or equal to dynamic size.",
        ));
    }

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
        let range_max = options.n.unwrap_or(size) as isize;
        if end > range_max {
            return Err(source_error(
                SourceErrorClass::ValueError,
                "Index in subset_by_index[1] exceeds matrix size.",
            ));
        }
    }

    // The TPU QDWH/Jacobi lowering is native work; delegate dense eigensolving
    // to the existing linear algebra provider.
    let operand = if let Some(n) = options.n {
        slice(h, &[0, 0], &[n, n], None)?
    } else {
        Arc::clone(h)
    };
    let (values, vectors) = linalg::eigh(&operand, None, true, false)?;
    let vectors = vectors.ok_or_else(|| {
        source_error(
            SourceErrorClass::RuntimeError,
            "eigh backend did not return eigenvectors",
        )
    })?;

    let Some((start, end)) = subset else {
        return Ok((values, vectors));
    };
    let start = start as usize;
    let end = end as usize;
    let values = slice(&values, &[start], &[end], None)?;
    let vector_shape = lax_numpy::shape(&vectors)?;
    let vectors = slice(&vectors, &[0, start], &[vector_shape[0], end], None)?;
    Ok((values, vectors))
}
