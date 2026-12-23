//! Source translation of `jax/_src/pallas/mosaic/sc_primitives.py` (the
//! abstract-evaluation checks of the SparseCore primitives).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::pallas::mosaic::core::MemorySpace;

pub const LOAD_PRIMITIVE_NAME: &str = "load";

/// Source `sc_primitives.bitcast` shape contract.
///
/// The deprecated SparseCore facade always delegates to the TPU bitcast along
/// the minormost dimension; value lowering remains owned by that provider.
pub fn bitcast_shape(
    x_shape: &[usize],
    x_dtype: DType,
    target_dtype: DType,
) -> Result<Vec<usize>, CoreIrError> {
    let dim = super::primitives::canonicalize_bitcast_dim(x_shape.len(), -1)?;
    super::primitives::bitcast_abstract_eval(x_shape, x_dtype, target_dtype, dim)
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Renders a shape like the source's Python tuple repr.
fn py_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_owned(),
        [only] => format!("({only},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn validate_mask(
    expected_shape: &[usize],
    mask_shape: &[usize],
    mask_dtype: DType,
) -> Result<(), CoreIrError> {
    if mask_dtype != DType::Bool {
        return Err(type_error(format!(
            "Mask must be a boolean array, got {mask_dtype}"
        )));
    }
    if mask_shape != expected_shape {
        return Err(value_error(format!(
            "Mask must have shape {}, got {}",
            py_shape(expected_shape),
            py_shape(mask_shape)
        )));
    }
    Ok(())
}

/// Validates a SparseCore masked load's `mask` dtype and shape against `ref_shape`.
pub fn validate_load_mask(
    ref_shape: &[usize],
    mask_shape: &[usize],
    mask_dtype: DType,
) -> Result<(), CoreIrError> {
    validate_mask(ref_shape, mask_shape, mask_dtype)
}

/// Source `_swap_abstract_eval` value/mask checks.
pub fn validate_swap(
    ref_dtype: DType,
    ref_shape: &[usize],
    value_dtype: DType,
    value_shape: &[usize],
    mask: Option<(DType, &[usize])>,
) -> Result<(), CoreIrError> {
    if let Some((mask_dtype, mask_shape)) = mask {
        validate_mask(ref_shape, mask_shape, mask_dtype)?;
    }
    if ref_dtype != value_dtype {
        return Err(type_error(format!(
            "Ref and value must have the same dtype, got {ref_dtype} and {value_dtype}"
        )));
    }
    if value_shape != ref_shape {
        return Err(value_error(format!(
            "Value must have shape {}, got {}",
            py_shape(ref_shape),
            py_shape(value_shape)
        )));
    }
    Ok(())
}

/// Source `_indexed_shape`: every index is a 1-D array of the same length.
pub fn indexed_shape(
    ref_ndim: usize,
    index_ndims: &[usize],
    index_sizes: &[usize],
) -> Result<Vec<usize>, CoreIrError> {
    if index_ndims.len() != ref_ndim {
        return Err(value_error(format!(
            "The number of indices does not match ref.ndim={ref_ndim}"
        )));
    }
    if index_sizes.len() != index_ndims.len() {
        return Err(value_error(format!(
            "The number of indices does not match ref.ndim={ref_ndim}"
        )));
    }
    let mut size = None;
    for (ndim, index_size) in index_ndims.iter().zip(index_sizes) {
        if *ndim != 1 {
            return Err(value_error(format!(
                "Indices must be a 1-D array, got an index with shape {}",
                py_shape(&[*ndim])
            )));
        }
        if let Some(previous) = size
            && *index_size != previous
        {
            return Err(value_error(format!(
                "Indices must have the same size, got {previous} and {index_size}"
            )));
        }
        size = Some(*index_size);
    }
    size.map(|size| vec![size])
        .ok_or_else(|| CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, "")))
}

/// Source `_gather_abstract_eval` ref/mask checks.
pub fn validate_gather(
    ref_dtype: DType,
    buffer_shape: &[usize],
    mask: Option<(DType, &[usize])>,
) -> Result<(), CoreIrError> {
    if !matches!(ref_dtype, DType::Int32 | DType::Float32) {
        return Err(type_error(format!(
            "ref.dtype={ref_dtype} must be int32 or float32"
        )));
    }
    if let Some((mask_dtype, mask_shape)) = mask {
        if mask_shape != buffer_shape {
            return Err(value_error(format!(
                "mask.shape={} does not match the expected shape {}",
                py_shape(mask_shape),
                py_shape(buffer_shape)
            )));
        }
        if mask_dtype != DType::Bool {
            return Err(type_error(format!(
                "Mask must be a boolean array, got {mask_dtype}"
            )));
        }
    }
    Ok(())
}

/// Source `_scatter_abstract_eval` checks.
pub fn validate_scatter(
    ref_dtype: DType,
    expected_shape: &[usize],
    value_dtype: DType,
    value_shape: &[usize],
    mask: Option<(DType, &[usize])>,
) -> Result<(), CoreIrError> {
    if !matches!(ref_dtype, DType::Int32 | DType::Float32) {
        return Err(type_error(format!(
            "ref.dtype={ref_dtype} must be int32 or float32"
        )));
    }
    if value_shape != expected_shape {
        return Err(value_error(format!(
            "x.shape={} does not match expected shape {}",
            py_shape(value_shape),
            py_shape(expected_shape)
        )));
    }
    if value_dtype != ref_dtype {
        return Err(type_error(format!(
            "val.dtype={value_dtype} != ref.dtype={ref_dtype}"
        )));
    }
    if let Some((mask_dtype, mask_shape)) = mask {
        if mask_shape != expected_shape {
            return Err(value_error(format!(
                "mask.shape={} does not match expected shape {}",
                py_shape(mask_shape),
                py_shape(expected_shape)
            )));
        }
        if mask_dtype != DType::Bool {
            return Err(type_error(format!(
                "Mask must be a boolean array, got {mask_dtype}"
            )));
        }
    }
    Ok(())
}

fn check_x_and_mask(
    x_dtype: DType,
    mask_dtype: DType,
    x_shape: &[usize],
    mask_shape: &[usize],
) -> Result<(), CoreIrError> {
    if !matches!(x_dtype, DType::Uint32 | DType::Int32 | DType::Float32) {
        return Err(not_implemented(format!(
            "x.dtype={x_dtype} must be uint32, int32 or float32"
        )));
    }
    if mask_dtype != DType::Bool {
        return Err(type_error(format!(
            "mask.dtype={mask_dtype} is not a boolean dtype"
        )));
    }
    if x_shape != mask_shape {
        return Err(value_error(format!(
            "x.shape={} != mask.shape={}",
            py_shape(x_shape),
            py_shape(mask_shape)
        )));
    }
    Ok(())
}

/// Source `_scan_count_abstract_eval` checks.
pub fn scan_count_checks(
    x_dtype: DType,
    mask_dtype: DType,
    x_shape: &[usize],
    mask_shape: &[usize],
) -> Result<(), CoreIrError> {
    check_x_and_mask(x_dtype, mask_dtype, x_shape, mask_shape)
}

/// Source `_masked_cummax_abstract_eval` checks.
pub fn masked_cummax_checks(
    x_dtype: DType,
    mask_dtype: DType,
    x_shape: &[usize],
    mask_shape: &[usize],
) -> Result<(), CoreIrError> {
    check_x_and_mask(x_dtype, mask_dtype, x_shape, mask_shape)
}

/// Source `_masked_sort_abstract_eval` checks; `num_lanes` is the SparseCore
/// lane count that defines the only supported shape.
pub fn masked_sort_checks(
    keys_dtype: DType,
    keys_shape: &[usize],
    values_dtype: DType,
    values_shape: &[usize],
    mask: Option<(DType, &[usize])>,
    num_lanes: usize,
) -> Result<(), CoreIrError> {
    let supported_shape = [num_lanes];
    if !matches!(keys_dtype, DType::Uint32 | DType::Int32 | DType::Float32) {
        return Err(not_implemented(format!(
            "sort_key_val: keys dtype {keys_dtype} should be uint32, int32 or float32"
        )));
    }
    if keys_shape != supported_shape {
        return Err(value_error(format!(
            "keys shape {} must be {}",
            py_shape(keys_shape),
            py_shape(&supported_shape)
        )));
    }
    let bits = crate::_src::dtypes::itemsize_bits(values_dtype)
        .map_err(|error| type_error(error.to_string()))?;
    if bits != 32 {
        return Err(not_implemented(format!(
            "sort_key_val: values dtype {values_dtype} should be 32 bits"
        )));
    }
    if values_shape != supported_shape {
        return Err(value_error(format!(
            "values shape {} must be {}",
            py_shape(values_shape),
            py_shape(&supported_shape)
        )));
    }
    if let Some((mask_dtype, mask_shape)) = mask {
        if mask_dtype != DType::Bool {
            return Err(type_error(format!(
                "mask dtype {mask_dtype} is not boolean"
            )));
        }
        if mask_shape != supported_shape {
            return Err(value_error(format!(
                "mask shape {} must be {}",
                py_shape(mask_shape),
                py_shape(&supported_shape)
            )));
        }
    }
    Ok(())
}

/// Source `_mask_all_reduce_abstract_eval`: validates a 1-D boolean mask and
/// returns the reduced output shape. The reduction itself remains native.
pub fn validate_mask_all_reduce(
    x_dtype: DType,
    x_shape: &[usize],
    reduce: usize,
) -> Result<Vec<usize>, CoreIrError> {
    if x_dtype != DType::Bool {
        return Err(type_error(format!(
            "Mask all-reduce only supports bool arrays, got {x_dtype}"
        )));
    }
    if reduce < 1 {
        return Err(value_error(format!("reduce must be >=1, got {reduce}")));
    }
    let [minor_dim] = x_shape else {
        return Err(value_error("Mask all-reduce only supports 1D arrays"));
    };
    if minor_dim % reduce != 0 {
        return Err(value_error(format!(
            "reduce={reduce} must divide the dimension size {minor_dim}"
        )));
    }
    Ok(vec![minor_dim / reduce])
}

/// Source `_fetch_and_add_abstract_eval` contract.
pub fn validate_fetch_and_add(
    ref_dtype: DType,
    ref_memory_space: MemorySpace,
    ref_shape: &[usize],
    value_dtype: DType,
    value_shape: &[usize],
    index_dtypes: &[DType],
    index_shapes: &[&[usize]],
    subcore_id_dtype: DType,
    subcore_id_shape: &[usize],
) -> Result<(), CoreIrError> {
    if ref_shape.iter().product::<usize>() != 1 {
        return Err(value_error(format!(
            "Expected a scalar ref, but got x_ref.shape={ref_shape:?}."
        )));
    }
    if ref_dtype != DType::Int32 {
        return Err(not_implemented(format!(
            "Only int32 refs are supported, but got {ref_dtype}"
        )));
    }
    if ref_memory_space != MemorySpace::Smem {
        return Err(value_error(format!(
            "Only refs in SMEM memory space are supported, but got {ref_memory_space}"
        )));
    }
    if value_dtype != ref_dtype || !value_shape.is_empty() {
        return Err(value_error(format!(
            "The value must be a scalar of the same type as the ref ({ref_dtype}), but got {value_dtype} {value_shape:?}."
        )));
    }
    if index_dtypes.len() != index_shapes.len()
        || index_dtypes
            .iter()
            .zip(index_shapes)
            .any(|(dtype, shape)| *dtype != DType::Int32 || !shape.is_empty())
    {
        return Err(value_error("All indices must be scalars of type int32."));
    }
    if subcore_id_dtype != DType::Int32 || !subcore_id_shape.is_empty() {
        return Err(value_error(
            "subcore_id= must be a scalar of type int32, but got invalid value.",
        ));
    }
    Ok(())
}

/// Native SparseCore primitive lowering remains a provider boundary.
pub fn primitive_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
