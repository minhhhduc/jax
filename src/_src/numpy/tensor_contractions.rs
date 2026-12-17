//! Tensor contractions from jax/_src/numpy/tensor_contractions.py.

use super::lax_numpy::{host_shape, reshape, shape_error};
use super::ufuncs::multiply;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};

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
