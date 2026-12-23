//! Port checks for the SparseCore primitive checks in
//! `jax/_src/pallas/mosaic/sc_primitives.py`.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::sc_primitives::{
    indexed_shape, masked_cummax_checks, masked_sort_checks, scan_count_checks, validate_gather,
    validate_load_mask, validate_scatter, validate_swap,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn load_and_swap_validate_masks_and_values() {
    assert!(validate_load_mask(&[8], &[8], DType::Bool).is_ok());
    assert!(source_error(validate_load_mask(&[8], &[8], DType::Int32).unwrap_err())
        .message()
        .contains("Mask must be a boolean array, got int32"));
    assert!(source_error(validate_load_mask(&[8], &[4], DType::Bool).unwrap_err())
        .message()
        .contains("Mask must have shape (8,), got (4,)"));

    assert!(validate_swap(DType::Float32, &[8], DType::Float32, &[8], None).is_ok());
    assert!(source_error(validate_swap(
        DType::Float32,
        &[8],
        DType::Float32,
        &[8],
        Some((DType::Bool, &[4]))
    )
    .unwrap_err())
    .message()
    .contains("Mask must have shape (8,), got (4,)"));
    assert!(source_error(validate_swap(DType::Float32, &[8], DType::Int32, &[8], None).unwrap_err())
        .message()
        .contains("Ref and value must have the same dtype, got float32 and int32"));
    assert!(source_error(validate_swap(DType::Float32, &[8], DType::Float32, &[4], None).unwrap_err())
        .message()
        .contains("Value must have shape (8,), got (4,)"));
}

#[test]
fn indexed_shape_requires_matching_index_vectors() {
    assert_eq!(indexed_shape(2, &[1, 1], &[4, 4]).unwrap(), vec![4]);
    assert!(source_error(indexed_shape(2, &[1], &[4]).unwrap_err())
        .message()
        .contains("The number of indices does not match ref.ndim=2"));
    assert!(source_error(indexed_shape(1, &[2], &[4]).unwrap_err())
        .message()
        .contains("Indices must be a 1-D array, got an index with shape (2,)"));
    assert!(source_error(indexed_shape(2, &[1, 1], &[4, 5]).unwrap_err())
        .message()
        .contains("Indices must have the same size, got 4 and 5"));
    assert!(source_error(indexed_shape(2, &[1, 1], &[4]).unwrap_err())
        .message()
        .contains("The number of indices does not match ref.ndim=2"));
    let empty = source_error(indexed_shape(0, &[], &[]).unwrap_err());
    assert_eq!(empty.class(), jax::_src::core::SourceErrorClass::AssertionError);
    assert!(empty.message().is_empty());
}

#[test]
fn gather_and_scatter_validate_dtypes_and_masks() {
    assert!(validate_gather(DType::Int32, &[4], None).is_ok());
    assert!(validate_gather(DType::Float32, &[4], Some((DType::Bool, &[4]))).is_ok());
    assert!(source_error(validate_gather(DType::Int64, &[4], None).unwrap_err())
        .message()
        .contains("ref.dtype=int64 must be int32 or float32"));
    assert!(source_error(validate_gather(
        DType::Int32,
        &[4],
        Some((DType::Bool, &[5]))
    )
    .unwrap_err())
    .message()
    .contains("mask.shape=(5,) does not match the expected shape (4,)"));
    assert!(source_error(validate_gather(
        DType::Int32,
        &[4],
        Some((DType::Int32, &[4]))
    )
    .unwrap_err())
    .message()
    .contains("Mask must be a boolean array, got int32"));

    assert!(validate_scatter(DType::Float32, &[4], DType::Float32, &[4], None).is_ok());
    assert!(source_error(validate_scatter(DType::Float32, &[4], DType::Float32, &[5], None).unwrap_err())
        .message()
        .contains("x.shape=(5,) does not match expected shape (4,)"));
    assert!(source_error(validate_scatter(DType::Float32, &[4], DType::Int32, &[4], None).unwrap_err())
        .message()
        .contains("val.dtype=int32 != ref.dtype=float32"));
}

#[test]
fn scan_and_sort_checks_match_the_source() {
    assert!(scan_count_checks(DType::Uint32, DType::Bool, &[8], &[8]).is_ok());
    assert!(source_error(scan_count_checks(DType::Int64, DType::Bool, &[8], &[8]).unwrap_err())
        .message()
        .contains("x.dtype=int64 must be uint32, int32 or float32"));
    assert!(source_error(scan_count_checks(DType::Int32, DType::Int32, &[8], &[8]).unwrap_err())
        .message()
        .contains("mask.dtype=int32 is not a boolean dtype"));
    assert!(source_error(scan_count_checks(DType::Int32, DType::Bool, &[8], &[4]).unwrap_err())
        .message()
        .contains("x.shape=(8,) != mask.shape=(4,)"));
    assert!(masked_cummax_checks(DType::Float32, DType::Bool, &[8], &[8]).is_ok());

    assert!(masked_sort_checks(DType::Float32, &[8], DType::Int32, &[8], None, 8).is_ok());
    assert!(masked_sort_checks(
        DType::Int32,
        &[8],
        DType::Float32,
        &[8],
        Some((DType::Bool, &[8])),
        8
    )
    .is_ok());
    assert!(source_error(
        masked_sort_checks(DType::Int64, &[8], DType::Int32, &[8], None, 8).unwrap_err()
    )
    .message()
    .contains("sort_key_val: keys dtype int64 should be uint32, int32 or float32"));
    assert!(source_error(
        masked_sort_checks(DType::Int32, &[4], DType::Int32, &[4], None, 8).unwrap_err()
    )
    .message()
    .contains("keys shape (4,) must be (8,)"));
    assert!(source_error(
        masked_sort_checks(DType::Int32, &[8], DType::Int64, &[8], None, 8).unwrap_err()
    )
    .message()
    .contains("sort_key_val: values dtype int64 should be 32 bits"));
    assert!(source_error(masked_sort_checks(
        DType::Int32,
        &[8],
        DType::Int32,
        &[8],
        Some((DType::Bool, &[4])),
        8
    )
    .unwrap_err())
    .message()
    .contains("mask shape (4,) must be (8,)"));
}
