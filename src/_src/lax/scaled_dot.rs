//! Port of `jax/_src/lax/scaled_dot.py`: the scaled dot-product primitive, its
//! input validation, abstract evaluation, host implementation, batching rule
//! and the `scaled_dot` entry point.
//!
//! Provider boundary: `scaled_dot` has no native lowering in this port; the
//! host implementation composes `lax.convert_element_type`, `lax.mul` and
//! `lax.dot_general` exactly like the source `_scaled_dot_impl`.

use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveRef, ShapedArray,
    SourceError, SourceErrorClass,
};
use crate::_src::dtypes::{self, DType, DtypeConfig, DynDType};
use crate::_src::ndarray_host::NdArrayValue;
use crate::_src::interpreters::batching::{self, BatchDim};
use crate::_src::numpy::lax_numpy as jnp;

use super::eval::value_as_ndarray_host;
use super::lax::{self, DotDimensionNumbers};

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn source_shape(value: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    value_as_ndarray_host(value).map(|array| array.shape().to_vec())
}

/// Source `_validate_operand_scale`.
pub fn validate_operand_scale(
    side: &str,
    operand_shape: &[usize],
    scale_shape: &[usize],
    contracting_dims: &[usize],
) -> Result<(), CoreIrError> {
    for (i, &size) in operand_shape.iter().enumerate() {
        if contracting_dims.contains(&i) {
            let scale_dim = scale_shape[i];
            if !size.is_multiple_of(scale_dim.max(1)) {
                return Err(type_error(format!(
                    "{side} contracting dim {i} of size {size} must be divisible by its scale's \
                     dim size {scale_dim}."
                )));
            }
            let ratio = if scale_dim == 0 { 0 } else { size / scale_dim };
            if ratio < 2 {
                return Err(type_error(format!(
                    "The ratio of {side} contracting dim {i} to its scale's dim size ({ratio}) \
                     must be at least 2."
                )));
            }
        } else if scale_shape[i] != size {
            return Err(type_error(format!(
                "{side} dim {i} of size {size} does not match scale dim size {}.",
                scale_shape[i]
            )));
        }
    }
    Ok(())
}

/// Source `_scaled_dot_validate_inputs`.
pub fn scaled_dot_validate_inputs(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    lhs_scale_shape: Option<&[usize]>,
    rhs_scale_shape: Option<&[usize]>,
    dimension_numbers: &DotDimensionNumbers,
) -> Result<(), CoreIrError> {
    let ((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch)) = dimension_numbers;
    let mut ndims = vec![lhs_shape.len(), rhs_shape.len()];
    if let Some(shape) = lhs_scale_shape {
        ndims.push(shape.len());
    }
    if let Some(shape) = rhs_scale_shape {
        ndims.push(shape.len());
    }
    let max_rank = *ndims.iter().max().expect("at least two operand ranks");
    let min_rank = *ndims.iter().min().expect("at least two operand ranks");
    if max_rank != min_rank {
        let rank_of = |shape: Option<&[usize]>| match shape {
            Some(shape) => shape.len().to_string(),
            None => "N/A".to_owned(),
        };
        return Err(type_error(format!(
            "All input tensors must have the same rank. Got lhs rank: {} rhs rank: {} lhs_scale \
             rank: {} rhs_scale rank: {}.",
            lhs_shape.len(),
            rhs_shape.len(),
            rank_of(lhs_scale_shape),
            rank_of(rhs_scale_shape)
        )));
    }
    if lhs_batch.len() != rhs_batch.len() {
        return Err(type_error(format!(
            "LHS and RHS must have the same number of batch dimensions, got {} and {}.",
            lhs_batch.len(),
            rhs_batch.len()
        )));
    }
    if lhs_contracting.len() != rhs_contracting.len() {
        return Err(type_error(format!(
            "LHS and RHS must have the same number of contracting dimensions, got {} and {}.",
            lhs_contracting.len(),
            rhs_contracting.len()
        )));
    }
    for (&i_lhs, &i_rhs) in lhs_batch.iter().zip(rhs_batch.iter()) {
        let mut sizes = vec![lhs_shape[i_lhs], rhs_shape[i_rhs]];
        if let Some(shape) = lhs_scale_shape {
            sizes.push(shape[i_lhs]);
        }
        if let Some(shape) = rhs_scale_shape {
            sizes.push(shape[i_rhs]);
        }
        let max = *sizes.iter().max().expect("non-empty size list");
        let min = *sizes.iter().min().expect("non-empty size list");
        if max != min {
            return Err(type_error(format!(
                "All input tensors must have the same batch dimension size for batch dims \
                 ({i_lhs}, {i_rhs})."
            )));
        }
    }
    for (&i, &j) in lhs_contracting.iter().zip(rhs_contracting.iter()) {
        if lhs_shape[i] != rhs_shape[j] {
            return Err(type_error(format!(
                "LHS contracting dim {i} of size {} does not match RHS contracting dim {j} of \
                 size {}.",
                lhs_shape[i], rhs_shape[j]
            )));
        }
    }
    if let Some(shape) = lhs_scale_shape {
        validate_operand_scale("LHS", lhs_shape, shape, lhs_contracting)?;
    }
    if let Some(shape) = rhs_scale_shape {
        validate_operand_scale("RHS", rhs_shape, shape, rhs_contracting)?;
    }
    Ok(())
}

fn comparison_shape(aval: &AbstractValueRef) -> Result<Vec<usize>, SourceError> {
    aval.comparison()
        .map(|comparison| {
            comparison
                .shape
                .iter()
                .map(|dim| dim.to_string().parse::<usize>().unwrap_or(0))
                .collect()
        })
        .ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "expected a shaped aval")
        })
}

/// Source `_scaled_dot_abstract_eval`.
pub fn scaled_dot_abstract_eval(
    avals: &[&AbstractValueRef],
    params: &JaxprParams,
) -> Result<AbstractValueRef, SourceError> {
    if avals.len() != 4 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "scaled_dot requires lhs, rhs, lhs_scale and rhs_scale",
        ));
    }
    let dimension_numbers = lax::param_dimension_numbers(params)?;
    let lhs_shape = comparison_shape(avals[0])?;
    let rhs_shape = comparison_shape(avals[1])?;
    let lhs_scale_shape = comparison_shape(avals[2])?;
    let rhs_scale_shape = comparison_shape(avals[3])?;
    scaled_dot_validate_inputs(
        &lhs_shape,
        &rhs_shape,
        Some(&lhs_scale_shape),
        Some(&rhs_scale_shape),
        &dimension_numbers,
    )
    .map_err(|error| match error {
        CoreIrError::Source(error) => error,
        other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
    })?;
    let ((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch)) = &dimension_numbers;
    let batch_dims_shape: Vec<BigInt> = lhs_batch
        .iter()
        .map(|&axis| BigInt::from(lhs_shape[axis]))
        .collect();
    let lhs_kept: Vec<usize> = (0..lhs_shape.len())
        .filter(|axis| !lhs_contracting.contains(axis) && !lhs_batch.contains(axis))
        .collect();
    let rhs_kept: Vec<usize> = (0..rhs_shape.len())
        .filter(|axis| !rhs_contracting.contains(axis) && !rhs_batch.contains(axis))
        .collect();
    let mut output_shape = batch_dims_shape;
    output_shape.extend(lhs_kept.iter().map(|&axis| BigInt::from(lhs_shape[axis])));
    output_shape.extend(rhs_kept.iter().map(|&axis| BigInt::from(rhs_shape[axis])));
    let output_dtype = lax::param_dtype(params, "preferred_element_type")?
        .unwrap_or(DType::Bfloat16);
    Ok(AbstractValueRef::new(ShapedArray::new(
        output_shape,
        output_dtype,
        false,
    )))
}

/// Source `_scale_broadcast`: repeat each scale value across its contracting
/// sub-channel block.
pub fn scale_broadcast(
    scale: &CoreIrValue,
    operand_shape: &[usize],
    contracting_dims: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let mut scale = scale.clone();
    for &axis in contracting_dims {
        let scale_shape = source_shape(&scale)?;
        if scale_shape[axis] != operand_shape[axis] {
            let multiplier = operand_shape[axis] / scale_shape[axis];
            let mut new_broadcast_shape = scale_shape.clone();
            new_broadcast_shape.insert(axis + 1, multiplier);
            scale = jnp::expand_dims(&scale, (axis + 1) as isize)?;
            scale = jnp::broadcast_to(&scale, &new_broadcast_shape)?;
            let mut new_reshape_shape = new_broadcast_shape;
            new_reshape_shape[axis] =
                new_reshape_shape[axis] * new_reshape_shape[axis + 1];
            new_reshape_shape.remove(axis + 1);
            let sizes: Vec<isize> = new_reshape_shape
                .iter()
                .map(|&dim| dim as isize)
                .collect();
            scale = lax::reshape(&scale, &sizes)?;
        }
    }
    Ok(scale)
}

/// Source `_scaled_dot_impl`: scale both operands in `bfloat16` and contract.
pub fn scaled_dot_impl(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    lhs_scale: &CoreIrValue,
    rhs_scale: &CoreIrValue,
    dimension_numbers: &DotDimensionNumbers,
    preferred_element_type: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    let ((lhs_contracting, rhs_contracting), _) = dimension_numbers;
    let lhs_shape = source_shape(lhs)?;
    let rhs_shape = source_shape(rhs)?;
    let lhs_scale = scale_broadcast(lhs_scale, &lhs_shape, lhs_contracting)?;
    let lhs = lax::convert_element_type(lhs, DType::Bfloat16)?;
    let lhs_scale = lax::convert_element_type(&lhs_scale, DType::Bfloat16)?;
    let lhs_scaled = lax::mul(&lhs, &lhs_scale)?;

    let rhs_scale = scale_broadcast(rhs_scale, &rhs_shape, rhs_contracting)?;
    let rhs = lax::convert_element_type(rhs, DType::Bfloat16)?;
    let rhs_scale = lax::convert_element_type(&rhs_scale, DType::Bfloat16)?;
    let rhs_scaled = lax::mul(&rhs, &rhs_scale)?;

    let result = lax::dot_general(&lhs_scaled, &rhs_scaled, dimension_numbers)?;
    match preferred_element_type {
        None => Ok(result),
        Some(dtype) => {
            if value_as_ndarray_host(&result)?.dtype() == dtype {
                Ok(result)
            } else {
                lax::convert_element_type(&result, dtype)
            }
        }
    }
}

/// Source `_create_dummy_scale`: an all-ones `float8_e8m0fnu` scale with a
/// unit contracting dimension.
pub fn create_dummy_scale(
    operand: &CoreIrValue,
    contracting_dims: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    let mut shape = source_shape(operand)?;
    for &axis in contracting_dims {
        shape[axis] = 1;
    }
    let ones = NdArrayValue::ones(shape, DType::Bfloat16).map_err(|error| {
        CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, error.to_string()))
    })?;
    let ones = Arc::new(ones) as CoreIrValue;
    lax::convert_element_type(&ones, DType::Float8E8M0Fnu)
}

fn dimension_numbers_value(dimension_numbers: &DotDimensionNumbers) -> CoreIrValue {
    let pair = |lhs: &[usize], rhs: &[usize]| {
        Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
            lax::usizes(lhs),
            lax::usizes(rhs),
        ])) as CoreIrValue
    };
    Arc::new(crate::_src::tree_util::RustTreeTuple(vec![
        pair(&dimension_numbers.0.0, &dimension_numbers.0.1),
        pair(&dimension_numbers.1.0, &dimension_numbers.1.1),
    ])) as CoreIrValue
}

/// Source `scaled_dot_p`.
pub fn scaled_dot_p() -> &'static PrimitiveRef {
    static SCALED_DOT_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
        let primitive = Primitive::new("scaled_dot");
        lax::register_param_abstract_eval(&primitive, scaled_dot_abstract_eval);
        // Source `batching.primitive_batchers[scaled_dot_p] = ...`.
        batching::register_primitive_batcher(&primitive, Arc::new(scaled_dot_batching_rule));
        PrimitiveRef::new(primitive)
    });
    &SCALED_DOT_P
}

fn bdim_size(
    values: &[CoreIrValue],
    dims: &[BatchDim],
) -> Result<usize, CoreIrError> {
    for (value, dim) in values.iter().zip(dims.iter()) {
        if let BatchDim::Axis(axis) = dim {
            let shape = source_shape(value)?;
            return Ok(shape[*axis]);
        }
    }
    Err(type_error("scaled_dot batching found no mapped batch dimension"))
}

/// Source `_scaled_dot_batching_rule`.
fn scaled_dot_batching_rule(
    parent: Option<&CoreIrValue>,
    values: &[CoreIrValue],
    dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn batching::BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    if values.len() != 4 || dims.len() != 4 {
        return Err(type_error(
            "scaled_dot batching requires lhs, rhs, lhs_scale and rhs_scale",
        ));
    }
    let size = bdim_size(values, dims)?;
    let mut front = Vec::with_capacity(4);
    for (value, dim) in values.iter().zip(dims.iter()) {
        front.push(batching::bdim_at_front(
            parent,
            value.clone(),
            dim,
            size,
            None,
            provider,
        )?);
    }
    let dimension_numbers =
        lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
    let ((mut lhs_contract, mut rhs_contract), (mut lhs_batch, mut rhs_batch)) =
        dimension_numbers;
    for axis in lhs_contract.iter_mut().chain(rhs_contract.iter_mut()) {
        *axis += 1;
    }
    for axis in lhs_batch.iter_mut().chain(rhs_batch.iter_mut()) {
        *axis += 1;
    }
    let mut new_lhs_batch = vec![0];
    new_lhs_batch.extend(lhs_batch);
    let mut new_rhs_batch = vec![0];
    new_rhs_batch.extend(rhs_batch);
    let batched_numbers = (
        (lhs_contract, rhs_contract),
        (new_lhs_batch, new_rhs_batch),
    );
    let preferred = lax::param_dtype(params, "preferred_element_type")
        .map_err(CoreIrError::Source)?;
    let params = bind_params(&batched_numbers, preferred);
    let out =
        batching::bind_batch_primitive_with_parent(parent, scaled_dot_p(), &front, &params, provider)?;
    Ok((out, vec![BatchDim::Axis(0)]))
}

/// Build the primitive parameters for a `scaled_dot` bind.
fn bind_params(
    dimension_numbers: &DotDimensionNumbers,
    preferred_element_type: Option<DType>,
) -> JaxprParams {
    use std::sync::RwLock;
    let mut entries = vec![(
        "dimension_numbers".to_owned(),
        dimension_numbers_value(dimension_numbers),
    )];
    if let Some(dtype) = preferred_element_type {
        entries.push(("preferred_element_type".to_owned(), Arc::new(dtype) as CoreIrValue));
    }
    Arc::new(RwLock::new(entries.into_iter().collect()))
}

/// `jax.lax.scaled_dot`: `(lhs * lhs_scale) @ (rhs * rhs_scale)` with
/// `lax.dot_general` semantics.
pub fn scaled_dot(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    lhs_scale: Option<&CoreIrValue>,
    rhs_scale: Option<&CoreIrValue>,
    dimension_numbers: Option<&DotDimensionNumbers>,
    preferred_element_type: Option<DType>,
) -> Result<CoreIrValue, CoreIrError> {
    let lhs_ndim = source_shape(lhs)?.len();
    let dimension_numbers = match dimension_numbers {
        Some(numbers) => numbers.clone(),
        None => {
            if lhs_ndim == 0 || lhs_ndim == 1 {
                return Err(type_error(
                    "scaled_dot does not support 0-rank and 1-rank operands.",
                ));
            }
            let n = lhs_ndim;
            (
                (vec![n - 1], vec![n - 2]),
                ((0..n - 2).collect(), (0..n - 2).collect()),
            )
        }
    };
    let (lhs_contracting, rhs_contracting) = dimension_numbers.0.clone();
    let lhs_scale = match lhs_scale {
        Some(scale) => scale.clone(),
        None => create_dummy_scale(lhs, &lhs_contracting)?,
    };
    let rhs_scale = match rhs_scale {
        Some(scale) => scale.clone(),
        None => create_dummy_scale(rhs, &rhs_contracting)?,
    };
    let element_type = match preferred_element_type {
        Some(dtype) => dtype,
        None => DType::Bfloat16,
    };
    let canonical = dtypes::check_and_canonicalize_user_dtype(
        &DtypeConfig::default(),
        Some(&DynDType::Builtin(element_type)),
        Some("scaled_dot"),
    )
    .map_err(CoreIrError::Source)?;
    let element_type = match canonical {
        DynDType::Builtin(dtype) => dtype,
        DynDType::Extended(_) => element_type,
    };
    let params = bind_params(&dimension_numbers, Some(element_type));
    super::eval::eval_primitive_host(
        scaled_dot_p(),
        &[lhs.clone(), rhs.clone(), lhs_scale, rhs_scale],
        params,
    )?
    .into_iter()
    .next()
    .ok_or_else(|| type_error("scaled_dot produced no result"))
}
