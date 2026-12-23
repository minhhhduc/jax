//! Port of `jax/_src/numpy/einsum.py` backed by `ndarray-einsum`.

use ndarray::{ArrayD, IxDyn};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Evaluate an Einstein summation over `f64` arrays using `ndarray-einsum`.
pub fn einsum(
    subscripts: &str,
    operands: &[(&[usize], &[f64])],
) -> Result<(Vec<usize>, Vec<f64>), CoreIrError> {
    if subscripts.trim().is_empty() {
        return Err(value_error("einsum subscripts must not be empty"));
    }
    if operands.is_empty() {
        return Err(value_error("einsum requires at least one operand"));
    }
    let mut arrays: Vec<ArrayD<f64>> = Vec::with_capacity(operands.len());
    for &(shape, data) in operands {
        let arr = ArrayD::from_shape_vec(IxDyn(shape), data.to_vec())
            .map_err(|e| value_error(format!("invalid operand shape {shape:?}: {e}")))?;
        arrays.push(arr);
    }
    let refs: Vec<&dyn ndarray_einsum::ArrayLike<f64>> = arrays
        .iter()
        .map(|a| a as &dyn ndarray_einsum::ArrayLike<f64>)
        .collect();
    let result = ndarray_einsum::einsum(subscripts, &refs)
        .map_err(|e| value_error(format!("einsum failed for {subscripts:?}: {e}")))?;
    let out_shape = result.shape().to_vec();
    let out_data = result.into_raw_vec_and_offset().0;
    Ok((out_shape, out_data))
}
