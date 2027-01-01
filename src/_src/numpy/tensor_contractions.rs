//! Tensor contractions from jax/_src/numpy/tensor_contractions.py.

use crate::_src::core::{type_error};
use std::sync::Arc;

use super::lax_numpy::{
    apply, int_tuple, parameter, params, reshape, shape, shape_error,
};
use super::ufuncs::multiply;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::lax::lax::{self, DotDimensionNumbers};
use crate::_src::tree_util::RustTreeTuple;

fn bind_dot_general(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    dims: &DotDimensionNumbers,
) -> Result<CoreIrValue, CoreIrError> {
    bind_dot_general_precise(lhs, rhs, dims, None)
}

fn bind_dot_general_precise(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    dims: &DotDimensionNumbers,
    precision: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    let pair = |a: &[usize], b: &[usize]| -> CoreIrValue {
        Arc::new(RustTreeTuple(vec![int_tuple(a), int_tuple(b)])) as CoreIrValue
    };
    let dim_nums = Arc::new(RustTreeTuple(vec![
        pair(&dims.0.0, &dims.0.1),
        pair(&dims.1.0, &dims.1.1),
    ])) as CoreIrValue;
    let mut entries = vec![parameter("dimension_numbers", dim_nums)];
    if let Some(precision) = precision {
        entries.push(parameter("precision", Arc::new(precision.to_owned()) as CoreIrValue));
    }
    apply(
        lax::dot_general_p(),
        &[lhs.clone(), rhs.clone()],
        params(entries),
    )
}

fn py_shape(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", shape[0]),
        _ => {
            let joined: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", joined.join(", "))
        }
    }
}


pub fn validate_tensordot_axes(
    a_shape: &[usize],
    b_shape: &[usize],
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<(), CoreIrError> {
    if axes_a.len() != axes_b.len() {
        return Err(type_error(
            "tensordot requires axes lists to have equal length",
        ));
    }
    for (side, axes, shape) in [("lhs", axes_a, a_shape), ("rhs", axes_b, b_shape)] {
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= shape.len() {
                return Err(shape_error(format!(
                    "axis {axis} is out of bounds for array of dimension {}", shape.len()
                )));
            }
            if axes[..i].contains(&axis) {
                return Err(type_error(format!(
                    "dot_general requires {side} contracting dimensions to be distinct, got {side}_contracting {}.",
                    py_shape(axes)
                )));
            }
        }
    }
    if axes_a.iter().zip(axes_b).any(|(&i, &j)| a_shape[i] != b_shape[j]) {
        let dims = |shape: &[usize], axes: &[usize]| {
            py_shape(&axes.iter().map(|&i| shape[i]).collect::<Vec<_>>())
        };
        return Err(type_error(format!(
            "dot_general requires contracting dimensions to have the same shape, got {} and {}.",
            dims(a_shape, axes_a), dims(b_shape, axes_b)
        )));
    }
    Ok(())
}

pub fn validate_matmul_shapes(a_shape: &[usize], b_shape: &[usize]) -> Result<(), CoreIrError> {
    if a_shape.is_empty() {
        return Err(shape_error(
            "matmul input operand 0 must have ndim at least 1, but it has ndim 0",
        ));
    }
    if b_shape.is_empty() {
        return Err(shape_error(
            "matmul input operand 1 must have ndim at least 1, but it has ndim 0",
        ));
    }
    validate_tensordot_axes(a_shape, b_shape, &[a_shape.len() - 1], &[b_shape.len().saturating_sub(2)])?;
    if a_shape.len() > 2 || b_shape.len() > 2 {
        let a_batch = if a_shape.len() > 2 {
            &a_shape[..a_shape.len() - 2]
        } else {
            &[]
        };
        let b_batch = if b_shape.len() > 2 {
            &b_shape[..b_shape.len() - 2]
        } else {
            &[]
        };
        super::lax_numpy::broadcast_shapes(&[a_batch, b_batch])?;
    }
    Ok(())
}

pub fn dot(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let x_shape = shape(x)?;
    let y_shape = shape(y)?;
    if x_shape.is_empty() || y_shape.is_empty() {
        return multiply(x, y);
    }
    let a_axis = x_shape.len() - 1;
    let b_axis = if y_shape.len() == 1 {
        0
    } else {
        y_shape.len() - 2
    };
    validate_tensordot_axes(&x_shape, &y_shape, &[a_axis], &[b_axis])?;
    bind_dot_general(x, y, &((vec![a_axis], vec![b_axis]), (vec![], vec![])))
}

pub fn matmul(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    matmul_with_precision(x, y, None)
}

pub(crate) fn matmul_precise(
    x: &CoreIrValue,
    y: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    matmul_with_precision(x, y, Some("HIGHEST"))
}

fn matmul_with_precision(
    x: &CoreIrValue,
    y: &CoreIrValue,
    precision: Option<&str>,
) -> Result<CoreIrValue, CoreIrError> {
    let x_shape = shape(x)?;
    let y_shape = shape(y)?;
    validate_matmul_shapes(&x_shape, &y_shape)?;
    let x_is_1d = x_shape.len() == 1;
    let y_is_1d = y_shape.len() == 1;
    let mut x_promoted = x_shape.clone();
    let mut y_promoted = y_shape.clone();
    if x_is_1d {
        x_promoted.insert(0, 1);
    }
    if y_is_1d {
        y_promoted.push(1);
    }
    let x_rank = x_promoted.len();
    let y_rank = y_promoted.len();
    let batch_shape =
        super::lax_numpy::broadcast_shapes(&[&x_promoted[..x_rank - 2], &y_promoted[..y_rank - 2]])?;
    let m = x_promoted[x_rank - 2];
    let k = x_promoted[x_rank - 1];
    let n = y_promoted[y_rank - 1];
    let mut x_target = batch_shape.clone();
    x_target.extend_from_slice(&[m, k]);
    let mut y_target = batch_shape.clone();
    y_target.extend_from_slice(&[k, n]);
    let mut final_shape = batch_shape.clone();
    if !x_is_1d {
        final_shape.push(m);
    }
    if !y_is_1d {
        final_shape.push(n);
    }
    let x_r = if x_is_1d {
        let s: Vec<isize> = x_promoted.iter().map(|&d| d as isize).collect();
        reshape(x, &s)?
    } else {
        x.clone()
    };
    let y_r = if y_is_1d {
        let s: Vec<isize> = y_promoted.iter().map(|&d| d as isize).collect();
        reshape(y, &s)?
    } else {
        y.clone()
    };
    let x_b = if x_promoted == x_target {
        x_r
    } else {
        super::lax_numpy::broadcast_to(&x_r, &x_target)?
    };
    let y_b = if y_promoted == y_target {
        y_r
    } else {
        super::lax_numpy::broadcast_to(&y_r, &y_target)?
    };
    let b_rank = batch_shape.len();
    let batch_dims: Vec<usize> = (0..b_rank).collect();
    let out = bind_dot_general_precise(
        &x_b,
        &y_b,
        &(
            (vec![b_rank + 1], vec![b_rank]),
            (batch_dims.clone(), batch_dims),
        ),
        precision,
    )?;
    if x_is_1d || y_is_1d {
        let s: Vec<isize> = final_shape.iter().map(|&d| d as isize).collect();
        reshape(&out, &s)
    } else {
        Ok(out)
    }
}

pub fn outer(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let af = super::lax_numpy::ravel(a)?;
    let bf = super::lax_numpy::ravel(b)?;
    let a_len = shape(&af)?[0];
    let b_len = shape(&bf)?[0];
    let column = reshape(&af, &[a_len as isize, 1])?;
    let row = reshape(&bf, &[1, b_len as isize])?;
    multiply(&column, &row)
}

/// `jnp.vdot`: dot product of two flattened vectors, conjugating `a`.
pub fn vdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let af = super::lax_numpy::ravel(a)?;
    let af = super::ufuncs::conj(&af)?;
    let bf = super::lax_numpy::ravel(b)?;
    dot(&af, &bf)
}

/// `jnp.inner`: inner product along the last axes of `a` and `b`.
pub fn inner(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = shape(a)?;
    let b_shape = shape(b)?;
    if a_shape.is_empty() || b_shape.is_empty() {
        return multiply(a, b);
    }
    let a_last = a_shape.len() - 1;
    let b_last = b_shape.len() - 1;
    validate_tensordot_axes(&a_shape, &b_shape, &[a_last], &[b_last])?;
    bind_dot_general(a, b, &((vec![a_last], vec![b_last]), (vec![], vec![])))
}

/// `jnp.kron`: Kronecker product of two arrays (prepending missing dims, scalar scales).
pub fn kron(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = shape(a)?;
    let b_shape = shape(b)?;
    if a_shape.is_empty() || b_shape.is_empty() {
        return multiply(a, b);
    }
    let rank = a_shape.len().max(b_shape.len());
    let mut ap = vec![1usize; rank - a_shape.len()];
    ap.extend_from_slice(&a_shape);
    let mut bp = vec![1usize; rank - b_shape.len()];
    bp.extend_from_slice(&b_shape);
    let mut a_exp = Vec::with_capacity(rank * 2);
    let mut b_exp = Vec::with_capacity(rank * 2);
    let mut out_shape = Vec::with_capacity(rank);
    for i in 0..rank {
        a_exp.push(ap[i] as isize);
        a_exp.push(1);
        b_exp.push(1);
        b_exp.push(bp[i] as isize);
        out_shape.push((ap[i] * bp[i]) as isize);
    }
    let a_r = reshape(a, &a_exp)?;
    let b_r = reshape(b, &b_exp)?;
    let prod = multiply(&a_r, &b_r)?;
    reshape(&prod, &out_shape)
}

/// `jnp.tensordot`: compute tensor dot product along specified axes.
pub fn tensordot(
    a: &CoreIrValue,
    b: &CoreIrValue,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = shape(a)?;
    let b_shape = shape(b)?;
    validate_tensordot_axes(&a_shape, &b_shape, axes_a, axes_b)?;
    bind_dot_general(
        a,
        b,
        &((axes_a.to_vec(), axes_b.to_vec()), (vec![], vec![])),
    )
}

/// `jnp.vecdot`: vector dot product along the last axes of `a` and `b`,
/// conjugating `a` and broadcasting leading batch dimensions.
pub fn vecdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a = super::ufuncs::conj(a)?;
    let a_shape = shape(&a)?;
    let b_shape = shape(b)?;
    if a_shape.is_empty() || b_shape.is_empty() {
        return multiply(&a, b);
    }
    if a_shape.len() == 1 && b_shape.len() == 1 && a_shape[0] != b_shape[0] {
        return Err(shape_error(format!(
            "axes must match; got shapes {} and {} with axis=-1",
            py_shape(&a_shape),
            py_shape(&b_shape)
        )));
    }
    let a_last = a_shape.len() - 1;
    let b_last = b_shape.len() - 1;
    if a_shape[a_last] != b_shape[b_last] {
        return Err(shape_error(format!(
            "axes must match; got shapes {} and {} with axis=-1",
            py_shape(&a_shape),
            py_shape(&b_shape)
        )));
    }
    let batch_shape =
        super::lax_numpy::broadcast_shapes(&[&a_shape[..a_last], &b_shape[..b_last]])?;
    let batch_rank = batch_shape.len();
    let mut a_target = batch_shape.clone();
    a_target.push(a_shape[a_last]);
    let mut b_target = batch_shape;
    b_target.push(b_shape[b_last]);
    let a_b = if a_shape == a_target {
        a
    } else {
        super::lax_numpy::broadcast_to(&a, &a_target)?
    };
    let b_b = if b_shape == b_target {
        b.clone()
    } else {
        super::lax_numpy::broadcast_to(b, &b_target)?
    };
    let batch_dims: Vec<usize> = (0..batch_rank).collect();
    bind_dot_general(
        &a_b,
        &b_b,
        &(
            (vec![batch_rank], vec![batch_rank]),
            (batch_dims.clone(), batch_dims),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::array::PjrtElement;
    use crate::_src::numpy::lax_numpy::asarray;
    use crate::Array;
    use ndarray::{ArrayD, IxDyn};
    use num_complex::Complex32;

    /// Upload a host vector as a `Complex64` operand through the normal
    /// `asarray` transfer boundary.
    fn c64(shape: &[usize], values: Vec<Complex32>) -> CoreIrValue {
        asarray(ArrayD::from_shape_vec(IxDyn(shape), values).unwrap()).unwrap()
    }

    fn host<T: PjrtElement>(value: &CoreIrValue) -> Vec<T> {
        Array::from_core(value.clone())
            .unwrap()
            .to_host::<T>()
            .unwrap()
            .into_iter()
            .collect()
    }

    #[test]
    fn vdot_and_vecdot_conjugate_lhs_and_broadcast_batch() {
        let c = c64(&[1], vec![Complex32::new(1.0, 2.0)]);
        let out = vdot(&c, &c).unwrap();
        assert_eq!(host::<Complex32>(&out), vec![Complex32::new(5.0, 0.0)]);

        let a = c64(
            &[2, 2],
            vec![
                Complex32::new(1.0, 1.0),
                Complex32::new(0.0, 2.0),
                Complex32::new(1.0, 2.0),
                Complex32::new(3.0, 0.0),
            ],
        );
        let b = c64(
            &[2],
            vec![Complex32::new(1.0, 1.0), Complex32::new(0.0, 2.0)],
        );
        let vo = vecdot(&a, &b).unwrap();
        // Metadata only: no transfer for the shape check.
        assert_eq!(shape(&vo).unwrap(), vec![2]);
        assert_eq!(
            host::<Complex32>(&vo),
            vec![Complex32::new(6.0, 0.0), Complex32::new(3.0, 5.0)]
        );
    }
}
