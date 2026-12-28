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

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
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
    let k_a = a_shape[a_shape.len() - 1];
    let k_b = if b_shape.len() == 1 {
        b_shape[0]
    } else {
        b_shape[b_shape.len() - 2]
    };
    if k_a != k_b {
        return Err(shape_error(format!(
            "matmul core dimensions do not match: {k_a} != {k_b}"
        )));
    }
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
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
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
    let x_shape = host_shape(x)?;
    let y_shape = host_shape(y)?;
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
    if k == 0 && !is_dynamic_tracer(x) && !is_dynamic_tracer(y) {
        let cfg = crate::_src::abstract_arrays::dtype_config();
        let inputs = [
            crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(
                super::lax_numpy::value_dtype(x)?,
            )),
            crate::_src::dtypes::DTypeInput::Array(crate::_src::dtypes::ArrayDType::strong(
                super::lax_numpy::value_dtype(y)?,
            )),
        ];
        let (dt, _) = crate::_src::dtypes::lattice_builtin_result_type(&cfg, &inputs)
            .map_err(|e| type_error(e.to_string()))?;
        let dt = crate::_src::dtypes::canonicalize_dtype(&cfg, dt);
        return super::array_creation::zeros(&final_shape, dt);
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
    let a_len = host_shape(&af)?[0];
    let b_len = host_shape(&bf)?[0];
    let column = reshape(&af, &[a_len as isize, 1])?;
    let row = reshape(&bf, &[1, b_len as isize])?;
    multiply(&column, &row)
}

/// `jnp.vdot`: dot product of two flattened vectors, conjugating `a`.
pub fn vdot(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let af = super::lax_numpy::ravel(a)?;
    let af = super::ufuncs::conj(&af)?;
    let bf = super::lax_numpy::ravel(b)?;
    if !is_dynamic_tracer(&af) && !is_dynamic_tracer(&bf) {
        let dtype_a = super::lax_numpy::value_dtype(&af)?;
        let dtype_b = super::lax_numpy::value_dtype(&bf)?;
        if matches!(
            dtype_a,
            crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128
        ) || matches!(
            dtype_b,
            crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128
        ) {
            let prod = multiply(&af, &bf)?;
            return super::reductions::sum(&prod, None, false);
        }
    }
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

/// `jnp.kron`: Kronecker product of two arrays (prepending missing dims, scalar scales).
pub fn kron(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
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
    let a_shape = host_shape(a)?;
    let b_shape = host_shape(b)?;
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
    let a_shape = host_shape(&a)?;
    let b_shape = host_shape(b)?;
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
    if !is_dynamic_tracer(&a_b) && !is_dynamic_tracer(&b_b) {
        let dtype_a = super::lax_numpy::value_dtype(&a_b)?;
        let dtype_b = super::lax_numpy::value_dtype(&b_b)?;
        if matches!(
            dtype_a,
            crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128
        ) || matches!(
            dtype_b,
            crate::_src::dtypes::DType::Complex64 | crate::_src::dtypes::DType::Complex128
        ) {
            let prod = multiply(&a_b, &b_b)?;
            return super::reductions::sum(&prod, Some(&[-1]), false);
        }
    }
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
    use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
    use num_complex::Complex32;

    #[test]
    fn vdot_and_vecdot_conjugate_lhs_and_broadcast_batch() {
        let c = Arc::new(
            NdArrayValue::from_storage(vec![1], NdArrayStorage::C64(vec![Complex32::new(1.0, 2.0)]))
                .unwrap(),
        ) as CoreIrValue;
        let out = vdot(&c, &c).unwrap();
        let h = super::super::lax_numpy::ndarray_host(&out).unwrap();
        let NdArrayStorage::C64(v) = h.storage() else {
            panic!("expected c64");
        };
        assert_eq!(v, &[Complex32::new(5.0, 0.0)]);

        let a = Arc::new(
            NdArrayValue::from_storage(
                vec![2, 2],
                NdArrayStorage::C64(vec![
                    Complex32::new(1.0, 1.0),
                    Complex32::new(0.0, 2.0),
                    Complex32::new(1.0, 2.0),
                    Complex32::new(3.0, 0.0),
                ]),
            )
            .unwrap(),
        ) as CoreIrValue;
        let b = Arc::new(
            NdArrayValue::from_storage(
                vec![2],
                NdArrayStorage::C64(vec![Complex32::new(1.0, 1.0), Complex32::new(0.0, 2.0)]),
            )
            .unwrap(),
        ) as CoreIrValue;
        let vo = vecdot(&a, &b).unwrap();
        let vh = super::super::lax_numpy::ndarray_host(&vo).unwrap();
        assert_eq!(vh.shape(), &[2]);
        let NdArrayStorage::C64(vv) = vh.storage() else {
            panic!("expected c64");
        };
        assert_eq!(vv, &[Complex32::new(6.0, 0.0), Complex32::new(3.0, 5.0)]);
    }
}
