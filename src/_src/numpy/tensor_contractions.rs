//! Tensor contractions from jax/_src/numpy/tensor_contractions.py.

use std::sync::Arc;

use super::lax_numpy::{
    apply, host_shape, int_tuple, is_dynamic_tracer, parameter, params, reshape, shape_error,
};
use super::ufuncs::multiply;
use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::lax::lax::{self, DotDimensionNumbers};
use crate::_src::tree_util::RustTreeTuple;

fn bind_dot_general(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    dims: &DotDimensionNumbers,
) -> Result<CoreIrValue, CoreIrError> {
    if !is_dynamic_tracer(lhs) && !is_dynamic_tracer(rhs) {
        return lax::dot_general(lhs, rhs, dims);
    }
    let pair = |a: &[usize], b: &[usize]| -> CoreIrValue {
        Arc::new(RustTreeTuple(vec![int_tuple(a), int_tuple(b)])) as CoreIrValue
    };
    let dim_nums = Arc::new(RustTreeTuple(vec![
        pair(&dims.0.0, &dims.0.1),
        pair(&dims.1.0, &dims.1.1),
    ])) as CoreIrValue;
    apply(
        lax::dot_general_p(),
        &[lhs.clone(), rhs.clone()],
        params(vec![parameter("dimension_numbers", dim_nums)]),
    )
}

pub fn validate_tensordot_axes(
    a_shape: &[usize],
    b_shape: &[usize],
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<(), CoreIrError> {
    if axes_a.len() != axes_b.len() {
        return Err(shape_error("tensordot axes lists must have equal length"));
    }
    let mut seen_a = vec![false; a_shape.len()];
    let mut seen_b = vec![false; b_shape.len()];
    for (&axis_a, &axis_b) in axes_a.iter().zip(axes_b) {
        if axis_a >= a_shape.len() || axis_b >= b_shape.len() {
            return Err(shape_error("tensordot axis is out of bounds"));
        }
        if seen_a[axis_a] || seen_b[axis_b] {
            return Err(shape_error("tensordot axes must be unique"));
        }
        seen_a[axis_a] = true;
        seen_b[axis_b] = true;
        if a_shape[axis_a] != b_shape[axis_b] {
            return Err(shape_error(format!(
                "tensordot contracted dimensions do not match: {} != {}",
                a_shape[axis_a], b_shape[axis_b]
            )));
        }
    }
    Ok(())
}

pub fn validate_matmul_shapes(a_shape: &[usize], b_shape: &[usize]) -> Result<(), CoreIrError> {
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "jnp.matmul with batched operands requires the untranslated N-D contraction path",
        )));
    }
    if a_shape[1] != b_shape[0] {
        return Err(shape_error(format!(
            "matmul core dimensions do not match: {} != {}",
            a_shape[1], b_shape[0]
        )));
    }
    Ok(())
}

pub fn dot(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
    let dims = match (x_shape.len(), y_shape.len()) {
        (1, 1) => {
            validate_tensordot_axes(&x_shape, &y_shape, &[0], &[0])?;
            ((vec![0], vec![0]), (vec![], vec![]))
        }
        (1, 2) => {
            validate_tensordot_axes(&x_shape, &y_shape, &[0], &[0])?;
            ((vec![0], vec![0]), (vec![], vec![]))
        }
        (2, 1) => {
            validate_tensordot_axes(&x_shape, &y_shape, &[1], &[0])?;
            ((vec![1], vec![0]), (vec![], vec![]))
        }
        (2, 2) => {
            validate_tensordot_axes(&x_shape, &y_shape, &[1], &[0])?;
            ((vec![1], vec![0]), (vec![], vec![]))
        }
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
    bind_dot_general(x, y, &dims)
}

pub fn matmul(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
    validate_matmul_shapes(&x_shape, &y_shape)?;
    bind_dot_general(x, y, &((vec![1], vec![0]), (vec![], vec![])))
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

/// `jnp.vdot`: dot product of two flattened vectors.
pub fn vdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let af = super::lax_numpy::ravel(a)?;
    let bf = super::lax_numpy::ravel(b)?;
    dot(&af, &bf)
}

/// `jnp.inner`: inner product along the last axes of `a` and `b`.
pub fn inner(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
    if a_shape.is_empty() || b_shape.is_empty() {
        return multiply(a, b);
    }
    let a_last = a_shape.len() - 1;
    let b_last = b_shape.len() - 1;
    validate_tensordot_axes(&a_shape, &b_shape, &[a_last], &[b_last])?;
    bind_dot_general(a, b, &((vec![a_last], vec![b_last]), (vec![], vec![])))
}

/// `jnp.kron`: Kronecker product of two 1-D or 2-D arrays.
pub fn kron(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
    match (a_shape.len(), b_shape.len()) {
        (1, 1) => {
            let out = outer(a, b)?;
            reshape(&out, &[(a_shape[0] * b_shape[0]) as isize])
        }
        (2, 2) => {
            let (m, n) = (a_shape[0], a_shape[1]);
            let (p, q) = (b_shape[0], b_shape[1]);
            let a_exp = reshape(a, &[m as isize, 1, n as isize, 1])?;
            let b_exp = reshape(b, &[1, p as isize, 1, q as isize])?;
            let prod = multiply(&a_exp, &b_exp)?;
            reshape(&prod, &[(m * p) as isize, (n * q) as isize])
        }
        _ => Err(shape_error("kron currently supports 1-D or 2-D operands")),
    }
}

/// `jnp.tensordot`: compute tensor dot product along specified axes.
pub fn tensordot(
    a: &CoreIrValue,
    b: &CoreIrValue,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
    validate_tensordot_axes(&a_shape, &b_shape, axes_a, axes_b)?;
    bind_dot_general(
        a,
        b,
        &((axes_a.to_vec(), axes_b.to_vec()), (vec![], vec![])),
    )
}

/// `jnp.vecdot`: vector dot product along the last axes of `a` and `b`.
pub fn vecdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    inner(a, b)
}
