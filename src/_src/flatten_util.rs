//! Port of `jax/_src/flatten_util.py` (`ravel_list` / `unravel_list`).
//!
//! Leaves are JAX operands ([`CoreIrValue`]). Ravel and unravel compose the
//! translated `lax` primitives (`reshape`, `convert_element_type`,
//! `concatenate`, `split`) and read only shape/dtype metadata from operands;
//! no buffer is transferred to the host.

use std::sync::Arc;

use num_bigint::BigInt;

use crate::_src::core::{
    type_error, value_error, AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, ShapedArray,
};
use crate::_src::dtypes::{ArrayDType, DType, DTypeInput};
use crate::_src::lax::lax;
use crate::_src::numpy::array_creation;
use crate::_src::numpy::lax_numpy::{self, apply_multi, shape, value_dtype};

/// Captured structure enabling [`UnravelList::unravel`] to reconstruct a list
/// of leaves from a flat 1-D operand.
#[derive(Clone, Debug)]
pub struct UnravelList {
    sizes: Vec<usize>,
    shapes: Vec<Vec<usize>>,
    from_dtypes: Option<Vec<DType>>,
    to_dtype: Option<DType>,
}

impl UnravelList {
    /// Reconstruct the original leaf list from a flat 1-D operand.
    ///
    /// Mirrors `jax._src.flatten_util._unravel_list_single_dtype` and
    /// `_unravel_list`; the dtype check and the split shape rule are the
    /// source's own validations.
    pub fn unravel(&self, flat: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        if self.sizes.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(expected_dtype) = self.to_dtype {
            let dtype = value_dtype(flat)?;
            if dtype != expected_dtype {
                return Err(type_error(format!(
                    "unravel function given array of dtype {dtype}, but expected dtype \
                     {expected_dtype}"
                )));
            }
        }
        let chunks = lax_split(flat, &self.sizes)?;
        let mut out = Vec::with_capacity(chunks.len());
        for (index, (chunk, leaf_shape)) in chunks.iter().zip(&self.shapes).enumerate() {
            let reshaped = lax_numpy::reshape(chunk, &isize_shape(leaf_shape))?;
            let dtype = value_dtype(&reshaped)?;
            let leaf = match self.from_dtypes.as_ref().map(|from| from[index]) {
                // Source `_convert_element_type` returns an operand whose dtype
                // already matches the requested one unchanged.
                Some(from_dtype) if from_dtype != dtype => {
                    lax::convert_element_type(&reshaped, from_dtype)?
                }
                _ => reshaped,
            };
            out.push(leaf);
        }
        Ok(out)
    }
}

/// Flatten a slice of leaves into a single 1-D operand (promoting dtypes if
/// needed) and return the matching [`UnravelList`] handle.
///
/// Mirrors `jax._src.flatten_util._ravel_list`, returning an empty `float32`
/// vector when `leaves` is empty.
pub fn ravel_list(leaves: &[CoreIrValue]) -> Result<(CoreIrValue, UnravelList), CoreIrError> {
    if leaves.is_empty() {
        // Source: `lax.full([0], 0, "float32")`.
        let raveled = array_creation::zeros(&[0], DType::Float32)?;
        return Ok((
            raveled,
            UnravelList {
                sizes: Vec::new(),
                shapes: Vec::new(),
                from_dtypes: None,
                to_dtype: None,
            },
        ));
    }

    let from_dtypes = leaves
        .iter()
        .map(value_dtype)
        .collect::<Result<Vec<_>, _>>()?;
    let to_dtype = result_type(&from_dtypes)?;

    let mut sizes = Vec::with_capacity(leaves.len());
    let mut shapes = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let leaf_shape = shape(leaf)?;
        sizes.push(leaf_shape.iter().product::<usize>());
        shapes.push(leaf_shape);
    }

    let mut chunks = Vec::with_capacity(leaves.len());
    for ((leaf, &size), &from_dtype) in leaves.iter().zip(&sizes).zip(&from_dtypes) {
        let operand = if from_dtype == to_dtype {
            leaf.clone()
        } else {
            lax::convert_element_type(leaf, to_dtype)?
        };
        chunks.push(lax::reshape(&operand, &[size as isize])?);
    }
    let raveled = match chunks.as_slice() {
        // Source `lax.concatenate` returns a concrete single operand unchanged.
        [single] if is_concrete_operand(single) => single.clone(),
        _ => lax::concatenate(&chunks, 0)?,
    };

    let all_same_dtype = from_dtypes.iter().all(|&dtype| dtype == to_dtype);
    let unravel = if all_same_dtype {
        UnravelList {
            sizes,
            shapes,
            from_dtypes: None,
            to_dtype: None,
        }
    } else {
        UnravelList {
            sizes,
            shapes,
            from_dtypes: Some(from_dtypes),
            to_dtype: Some(to_dtype),
        }
    };
    Ok((raveled, unravel))
}

/// Source `dtypes.result_type(*from_dtypes)`: promotion of leaf dtypes, which
/// are strong dtype arguments and therefore not re-canonicalized.
fn result_type(dtypes: &[DType]) -> Result<DType, CoreIrError> {
    let config = crate::_src::abstract_arrays::dtype_config();
    let inputs: Vec<DTypeInput> = dtypes
        .iter()
        .map(|&dtype| DTypeInput::Array(ArrayDType::strong(dtype)))
        .collect();
    crate::_src::dtypes::lattice_builtin_result_type(&config, &inputs)
        .map(|(dtype, _)| dtype)
        .map_err(|error| value_error(error.to_string()))
}

/// Source `lax.split(operand, sizes)` with the default `axis=0`.
fn lax_split(operand: &CoreIrValue, sizes: &[usize]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let operand_shape = shape(operand)?;
    let axis = lax_numpy::canonicalize_axis(0, operand_shape.len())?;
    let params = split_params(sizes, axis);
    // Source `lax.split`: a single size runs only the shape rule and returns
    // the operand itself.
    if sizes.len() == 1 {
        let aval = AbstractValueRef::new(ShapedArray::new(
            operand_shape.into_iter().map(BigInt::from).collect(),
            value_dtype(operand)?,
            false,
        ));
        lax::split_abstract_eval(&[&aval], &params).map_err(CoreIrError::Source)?;
        return Ok(vec![operand.clone()]);
    }
    apply_multi(lax::split_p(), std::slice::from_ref(operand), params)
}

fn split_params(sizes: &[usize], axis: usize) -> JaxprParams {
    lax::host_params(vec![
        ("sizes", lax::usizes(sizes)),
        ("axis", Arc::new(BigInt::from(axis)) as CoreIrValue),
    ])
}

fn isize_shape(shape: &[usize]) -> Vec<isize> {
    shape.iter().map(|&dim| dim as isize).collect()
}

fn is_concrete_operand(value: &CoreIrValue) -> bool {
    (&**value as &dyn std::any::Any)
        .downcast_ref::<crate::_src::array::Array>()
        .is_some()
}
