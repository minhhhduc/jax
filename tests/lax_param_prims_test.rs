//! Tests for parameter-driven lax primitives (`convert_element_type`,
//! `bitcast_convert_type`, `reshape`, `broadcast_in_dim`, `transpose`, `rev`).

use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, CoreIrValue, JaxprParams, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::lax::lax::{
    bitcast_convert_type_abstract_eval, bitcast_convert_type_p, broadcast_in_dim_abstract_eval,
    broadcast_in_dim_p, convert_element_type_abstract_eval, convert_element_type_p,
    reshape_abstract_eval, reshape_p, rev_abstract_eval, rev_p, transpose_abstract_eval,
    transpose_p,
};
use jax::_src::tree_util::RustTreeTuple;

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn aval(shape: &[i64], dtype: DType, weak_type: bool) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, weak_type))
}

fn params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let mut map = IndexMap::new();
    for (key, value) in entries {
        map.insert(key.to_owned(), value);
    }
    Arc::new(RwLock::new(map))
}

fn dtype_param(dtype: DType) -> CoreIrValue {
    Arc::new(dtype) as CoreIrValue
}

fn bool_param(flag: bool) -> CoreIrValue {
    Arc::new(flag) as CoreIrValue
}

fn ints_param(values: &[i64]) -> CoreIrValue {
    Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

#[test]
fn convert_element_type_sets_dtype_and_weakness() {
    let operand = aval(&[2, 3], DType::Float32, false);
    let out = convert_element_type_abstract_eval(
        &[&operand],
        &params(vec![
            ("new_dtype", dtype_param(DType::Int32)),
            ("weak_type", bool_param(true)),
        ]),
    )
    .unwrap();
    let comparison = out.comparison().unwrap();
    assert_eq!(comparison.shape, dims(&[2, 3]));
    assert_eq!(comparison.dtype, DType::Int32);
    assert!(comparison.weak_type);

    let missing = convert_element_type_abstract_eval(&[&operand], &params(vec![])).unwrap_err();
    assert_eq!(missing.class(), SourceErrorClass::TypeError);
    assert_eq!(
        convert_element_type_p().name().unwrap(),
        "convert_element_type"
    );
}

#[test]
fn bitcast_convert_type_rules_match_the_source() {
    let same_bits = bitcast_convert_type_abstract_eval(
        &[&aval(&[2, 3], DType::Float32, false)],
        &params(vec![("new_dtype", dtype_param(DType::Int32))]),
    )
    .unwrap();
    assert_eq!(same_bits.comparison().unwrap().shape, dims(&[2, 3]));
    assert_eq!(same_bits.comparison().unwrap().dtype, DType::Int32);

    let widening = bitcast_convert_type_abstract_eval(
        &[&aval(&[4], DType::Float32, false)],
        &params(vec![("new_dtype", dtype_param(DType::Int8))]),
    )
    .unwrap();
    assert_eq!(widening.comparison().unwrap().shape, dims(&[4, 4]));

    let narrowing = bitcast_convert_type_abstract_eval(
        &[&aval(&[2, 2], DType::Int8, false)],
        &params(vec![("new_dtype", dtype_param(DType::Int16))]),
    )
    .unwrap();
    assert_eq!(narrowing.comparison().unwrap().shape, dims(&[2]));

    let mismatch = bitcast_convert_type_abstract_eval(
        &[&aval(&[3], DType::Int8, false)],
        &params(vec![("new_dtype", dtype_param(DType::Int16))]),
    )
    .unwrap_err();
    assert_eq!(mismatch.class(), SourceErrorClass::ValueError);
    assert!(
        mismatch
            .message()
            .contains("from int8 of size 8 bits to int16 of size 16, bits but 3 * 8 != 16")
    );

    let bool_mismatch = bitcast_convert_type_abstract_eval(
        &[&aval(&[2], DType::Bool, false)],
        &params(vec![("new_dtype", dtype_param(DType::Int8))]),
    )
    .unwrap_err();
    assert!(
        bool_mismatch
            .message()
            .starts_with("lax.bitcast_convert_type does not support bool or complex values")
    );
    assert_eq!(
        bitcast_convert_type_p().name().unwrap(),
        "bitcast_convert_type"
    );
}

#[test]
fn reshape_rules_validate_sizes_and_dimensions() {
    let operand = aval(&[2, 3], DType::Float32, true);
    let out =
        reshape_abstract_eval(&[&operand], &params(vec![("new_sizes", ints_param(&[6]))])).unwrap();
    assert_eq!(out.comparison().unwrap().shape, dims(&[6]));
    assert!(out.comparison().unwrap().weak_type);

    let bad_dimensions = reshape_abstract_eval(
        &[&operand],
        &params(vec![
            ("new_sizes", ints_param(&[6])),
            ("dimensions", ints_param(&[0, 0])),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        bad_dimensions.message(),
        "reshape dimensions must be a permutation of operand dimensions, got dimensions (0, 0) \
         for shape (2, 3)."
    );

    let negative =
        reshape_abstract_eval(&[&operand], &params(vec![("new_sizes", ints_param(&[-1]))]))
            .unwrap_err();
    assert_eq!(
        negative.message(),
        "reshape new_sizes must all be positive, got (-1,)."
    );
    assert_eq!(reshape_p().name().unwrap(), "reshape");
}

#[test]
fn broadcast_in_dim_rules_match_messages() {
    let operand = aval(&[2, 1], DType::Float32, false);
    let out = broadcast_in_dim_abstract_eval(
        &[&operand],
        &params(vec![
            ("shape", ints_param(&[3, 2, 4])),
            ("broadcast_dimensions", ints_param(&[1, 2])),
        ]),
    )
    .unwrap();
    assert_eq!(out.comparison().unwrap().shape, dims(&[3, 2, 4]));

    let length_mismatch = broadcast_in_dim_abstract_eval(
        &[&operand],
        &params(vec![
            ("shape", ints_param(&[3, 2, 4])),
            ("broadcast_dimensions", ints_param(&[1])),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        length_mismatch.message(),
        "broadcast_in_dim broadcast_dimensions must have length equal to operand ndim; got \
         broadcast_dimensions (1,) for operand ndim 2."
    );

    let low_rank = broadcast_in_dim_abstract_eval(
        &[&operand],
        &params(vec![
            ("shape", ints_param(&[4])),
            ("broadcast_dimensions", ints_param(&[0, 1])),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        low_rank.message(),
        "broadcast_in_dim target broadcast shape must have equal or higher rank to the operand \
         shape; got operand ndim 2 and target broadcast ndim 1."
    );

    let unit_operand = aval(&[1, 1], DType::Float32, false);
    let duplicates = broadcast_in_dim_abstract_eval(
        &[&unit_operand],
        &params(vec![
            ("shape", ints_param(&[2, 4])),
            ("broadcast_dimensions", ints_param(&[1, 1])),
        ]),
    )
    .unwrap_err();
    assert!(
        duplicates
            .message()
            .starts_with("broadcast_in_dim broadcast_dimensions must not contain duplicates")
    );

    let shape_error = broadcast_in_dim_abstract_eval(
        &[&operand],
        &params(vec![
            ("shape", ints_param(&[3, 5, 4])),
            ("broadcast_dimensions", ints_param(&[1, 2])),
        ]),
    )
    .unwrap_err();
    assert!(
        shape_error
            .message()
            .starts_with("broadcast_in_dim operand dimension sizes must either be 1")
    );
    assert_eq!(broadcast_in_dim_p().name().unwrap(), "broadcast_in_dim");
}

#[test]
fn transpose_and_rev_rules_match_the_source() {
    let operand = aval(&[2, 3], DType::Float32, false);
    let transposed = transpose_abstract_eval(
        &[&operand],
        &params(vec![("permutation", ints_param(&[1, 0]))]),
    )
    .unwrap();
    assert_eq!(transposed.comparison().unwrap().shape, dims(&[3, 2]));

    let bad_permutation = transpose_abstract_eval(
        &[&operand],
        &params(vec![("permutation", ints_param(&[0, 0]))]),
    )
    .unwrap_err();
    assert_eq!(
        bad_permutation.message(),
        "transpose permutation isn't a permutation of operand dimensions, got permutation \
         (0, 0) for operand shape (2, 3)."
    );
    assert_eq!(transpose_p().name().unwrap(), "transpose");

    let reversed =
        rev_abstract_eval(&[&operand], &params(vec![("dimensions", ints_param(&[0]))])).unwrap();
    assert_eq!(reversed.comparison().unwrap().shape, dims(&[2, 3]));

    let duplicate = rev_abstract_eval(
        &[&operand],
        &params(vec![("dimensions", ints_param(&[0, 0]))]),
    )
    .unwrap_err();
    assert_eq!(
        duplicate.message(),
        "rev dimensions must be unique, got (0, 0)."
    );

    let out_of_range =
        rev_abstract_eval(&[&operand], &params(vec![("dimensions", ints_param(&[2]))]))
            .unwrap_err();
    assert_eq!(
        out_of_range.message(),
        "rev dimensions must all be less than operand ndim, got dimensions (2,) for operand \
         ndim 2."
    );
    assert_eq!(rev_p().name().unwrap(), "rev");
}
