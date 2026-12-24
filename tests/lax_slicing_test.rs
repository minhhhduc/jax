//! Tests for lax slicing/pad/concatenate/squeeze/reduce rules.

use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, CoreIrValue, JaxprParams, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::lax::lax::{
    clamp_abstract_eval, clamp_p, concatenate_abstract_eval, concatenate_p,
    dynamic_slice_abstract_eval, dynamic_slice_p, dynamic_update_slice_abstract_eval,
    iota_abstract_eval, iota_p, pad_abstract_eval, pad_p, reduce_abstract_eval, reduce_p,
    slice_abstract_eval, slice_p, split_abstract_eval, split_p, squeeze_abstract_eval, squeeze_p,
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

fn ints_param(values: &[i64]) -> CoreIrValue {
    Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

fn int_param(value: i64) -> CoreIrValue {
    Arc::new(BigInt::from(value)) as CoreIrValue
}

fn config_param(values: &[(i64, i64, i64)]) -> CoreIrValue {
    let items: Vec<CoreIrValue> = values
        .iter()
        .map(|(low, high, interior)| {
            Arc::new(RustTreeTuple(vec![
                Arc::new(BigInt::from(*low)) as CoreIrValue,
                Arc::new(BigInt::from(*high)) as CoreIrValue,
                Arc::new(BigInt::from(*interior)) as CoreIrValue,
            ])) as CoreIrValue
        })
        .collect();
    Arc::new(RustTreeTuple(items)) as CoreIrValue
}

#[test]
fn concatenate_rules_match_the_source() {
    let a = aval(&[2, 3], DType::Float32, false);
    let b = aval(&[4, 3], DType::Float32, true);
    let out =
        concatenate_abstract_eval(&[&a, &b], &params(vec![("dimension", int_param(0))])).unwrap();
    assert_eq!(out.comparison().unwrap().shape, dims(&[6, 3]));
    assert!(!out.comparison().unwrap().weak_type);

    let empty =
        concatenate_abstract_eval(&[], &params(vec![("dimension", int_param(0))])).unwrap_err();
    assert_eq!(
        empty.message(),
        "concatenate expects at least one operand, got 0."
    );

    let different_dims = concatenate_abstract_eval(
        &[&a, &aval(&[3], DType::Float32, false)],
        &params(vec![("dimension", int_param(0))]),
    )
    .unwrap_err();
    assert_eq!(
        different_dims.message(),
        "Cannot concatenate arrays with different numbers of dimensions: got (2, 3), (3,)."
    );

    let out_of_bounds =
        concatenate_abstract_eval(&[&a, &b], &params(vec![("dimension", int_param(2))]))
            .unwrap_err();
    assert_eq!(
        out_of_bounds.message(),
        "concatenate dimension out of bounds: dimension 2 for shapes (2, 3), (4, 3)."
    );

    let shape_mismatch = concatenate_abstract_eval(
        &[&a, &aval(&[4, 2], DType::Float32, false)],
        &params(vec![("dimension", int_param(0))]),
    )
    .unwrap_err();
    assert!(
        shape_mismatch
            .message()
            .starts_with("Cannot concatenate arrays with shapes that differ in dimensions other")
    );
    assert_eq!(concatenate_p().name().unwrap(), "concatenate");
}

#[test]
fn pad_rules_match_the_source() {
    let operand = aval(&[2, 3], DType::Float32, false);
    let value = aval(&[], DType::Float32, false);
    let out = pad_abstract_eval(
        &[&operand, &value],
        &params(vec![(
            "padding_config",
            config_param(&[(1, 1, 0), (0, 2, 1)]),
        )]),
    )
    .unwrap();
    // (2 + 1 + 1, 3 + 0 + 2 + interior*(3-1)) = (4, 5 + 2)
    assert_eq!(out.comparison().unwrap().shape, dims(&[4, 7]));

    let non_scalar_value = pad_abstract_eval(
        &[&operand, &aval(&[1], DType::Float32, false)],
        &params(vec![(
            "padding_config",
            config_param(&[(0, 0, 0), (0, 0, 0)]),
        )]),
    )
    .unwrap_err();
    assert_eq!(non_scalar_value.class(), SourceErrorClass::ValueError);
    assert!(
        non_scalar_value
            .message()
            .starts_with("padding_value must be a scalar")
    );

    let dtype_mismatch = pad_abstract_eval(
        &[&operand, &aval(&[], DType::Int32, false)],
        &params(vec![(
            "padding_config",
            config_param(&[(0, 0, 0), (0, 0, 0)]),
        )]),
    )
    .unwrap_err();
    assert_eq!(
        dtype_mismatch.message(),
        "pad operand and padding_value must be same dtype: got float32 and int32."
    );

    let negative_interior = pad_abstract_eval(
        &[&operand, &value],
        &params(vec![(
            "padding_config",
            config_param(&[(0, 0, 0), (0, 0, -1)]),
        )]),
    )
    .unwrap_err();
    assert_eq!(
        negative_interior.message(),
        "interior padding in padding_config must be nonnegative, got padding_config \
         [(0, 0, 0), (0, 0, -1)]"
    );
    assert_eq!(pad_p().name().unwrap(), "pad");
}

#[test]
fn squeeze_rules_validate_dimensions() {
    let operand = aval(&[1, 2, 1], DType::Float32, true);
    let out = squeeze_abstract_eval(
        &[&operand],
        &params(vec![("dimensions", ints_param(&[0, 2]))]),
    )
    .unwrap();
    assert_eq!(out.comparison().unwrap().shape, dims(&[2]));
    assert!(out.comparison().unwrap().weak_type);

    let duplicate = squeeze_abstract_eval(
        &[&operand],
        &params(vec![("dimensions", ints_param(&[0, 0]))]),
    )
    .unwrap_err();
    assert_eq!(duplicate.message(), "dimensions are not unique: (0, 0)");

    let wrong_size =
        squeeze_abstract_eval(&[&operand], &params(vec![("dimensions", ints_param(&[1]))]))
            .unwrap_err();
    assert!(
        wrong_size
            .message()
            .starts_with("cannot select an axis to squeeze out which has size not equal to one")
    );
    assert_eq!(squeeze_p().name().unwrap(), "squeeze");
}

#[test]
fn slice_rules_validate_bounds_and_strides() {
    let operand = aval(&[4, 5], DType::Float32, false);
    let out = slice_abstract_eval(
        &[&operand],
        &params(vec![
            ("start_indices", ints_param(&[1, 0])),
            ("limit_indices", ints_param(&[4, 5])),
            ("strides", ints_param(&[2, 1])),
        ]),
    )
    .unwrap();
    assert_eq!(out.comparison().unwrap().shape, dims(&[2, 5]));

    let length_mismatch = slice_abstract_eval(
        &[&operand],
        &params(vec![
            ("start_indices", ints_param(&[1])),
            ("limit_indices", ints_param(&[4])),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        length_mismatch.message(),
        "slice start_indices must have length equal to the number of dimensions of the \
         operand, got indices (1,) for operand shape (4, 5)."
    );

    let limit_too_large = slice_abstract_eval(
        &[&operand],
        &params(vec![
            ("start_indices", ints_param(&[0, 0])),
            ("limit_indices", ints_param(&[4, 6])),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        limit_too_large.message(),
        "slice limit_indices must be less than or equal to operand shape, got limit_indices \
         (4, 6) for operand shape (4, 5)."
    );

    let bad_stride = slice_abstract_eval(
        &[&operand],
        &params(vec![
            ("start_indices", ints_param(&[0, 0])),
            ("limit_indices", ints_param(&[4, 5])),
            ("strides", ints_param(&[-1, 1])),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        bad_stride.message(),
        "slice strides must be positive, got (-1, 1)"
    );
    assert_eq!(slice_p().name().unwrap(), "slice");
}

#[test]
fn dynamic_slice_and_update_rules_match_the_source() {
    let operand = aval(&[5], DType::Float32, false);
    let index = aval(&[], DType::Int32, false);
    let section = dynamic_slice_abstract_eval(
        &[&operand, &index],
        &params(vec![("slice_sizes", ints_param(&[3]))]),
    )
    .unwrap();
    assert_eq!(section.comparison().unwrap().shape, dims(&[3]));

    let oversized = dynamic_slice_abstract_eval(
        &[&operand, &index],
        &params(vec![("slice_sizes", ints_param(&[6]))]),
    )
    .unwrap_err();
    assert_eq!(
        oversized.message(),
        "slice slice_sizes must be less than or equal to operand shape, got slice_sizes (6,) \
         for operand shape (5,)."
    );

    let non_scalar_index = dynamic_slice_abstract_eval(
        &[&operand, &aval(&[1], DType::Int32, false)],
        &params(vec![("slice_sizes", ints_param(&[3]))]),
    )
    .unwrap_err();
    assert!(
        non_scalar_index
            .message()
            .starts_with("start_indices arguments to dynamic_slice must be scalars")
    );
    assert_eq!(dynamic_slice_p().name().unwrap(), "dynamic_slice");

    let update = aval(&[2], DType::Float32, false);
    let updated =
        dynamic_update_slice_abstract_eval(&[&operand, &update, &index], &params(vec![])).unwrap();
    assert_eq!(updated.comparison().unwrap().shape, dims(&[5]));

    let rank_mismatch = dynamic_update_slice_abstract_eval(
        &[&operand, &aval(&[1, 1], DType::Float32, false), &index],
        &params(vec![]),
    )
    .unwrap_err();
    assert_eq!(
        rank_mismatch.message(),
        "dynamic_update_slice update must have the same rank as operand, got update shape \
         (1, 1) for operand shape (5,)."
    );

    let too_large = dynamic_update_slice_abstract_eval(
        &[&operand, &aval(&[6], DType::Float32, false), &index],
        &params(vec![]),
    )
    .unwrap_err();
    assert_eq!(
        too_large.message(),
        "dynamic_update_slice update shape must be smaller than operand shape, got update \
         shape (6,) for operand shape (5,)."
    );
}

#[test]
fn reduce_rules_validate_initial_values_and_dtypes() {
    let operand = aval(&[2, 3], DType::Float32, false);
    let init = aval(&[], DType::Float32, false);
    let outs = reduce_abstract_eval(
        &[&operand, &init],
        &params(vec![("dimensions", ints_param(&[1]))]),
    )
    .unwrap();
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].comparison().unwrap().shape, dims(&[2]));

    let non_scalar_init = reduce_abstract_eval(
        &[&operand, &aval(&[1], DType::Float32, false)],
        &params(vec![("dimensions", ints_param(&[1]))]),
    )
    .unwrap_err();
    assert_eq!(non_scalar_init.class(), SourceErrorClass::ValueError);
    assert_eq!(
        non_scalar_init.message(),
        "reduce found non-scalar initial value: [(1,)]"
    );

    let dtype_mismatch = reduce_abstract_eval(
        &[&operand, &aval(&[], DType::Int32, false)],
        &params(vec![("dimensions", ints_param(&[1]))]),
    )
    .unwrap_err();
    assert!(
        dtype_mismatch
            .message()
            .starts_with("reduce operand dtypes should match corresponding initial value dtypes")
    );
    assert_eq!(reduce_p().name().unwrap(), "reduce");
}

#[test]
fn clamp_rules_match_the_source() {
    let operand = aval(&[2], DType::Float32, false);
    let scalar = aval(&[], DType::Float32, false);
    let out = clamp_abstract_eval(&[&scalar, &operand, &scalar]).unwrap();
    assert_eq!(out.comparison().unwrap().shape, dims(&[2]));

    let shape_error =
        clamp_abstract_eval(&[&aval(&[3], DType::Float32, false), &operand, &scalar]).unwrap_err();
    assert_eq!(
        shape_error.message(),
        "clamp requires min.shape == operand.shape or min.shape == (), got min.shape=(3,), \
         operand.shape=(2,)."
    );

    let max_shape_error =
        clamp_abstract_eval(&[&scalar, &operand, &aval(&[3], DType::Float32, false)]).unwrap_err();
    assert_eq!(
        max_shape_error.message(),
        "clamp requires max.shape == operand.shape or max.shape == (), got max.shape=(3,), \
         operand.shape=(2,)."
    );
    assert_eq!(clamp_p().name().unwrap(), "clamp");
}

#[test]
fn split_rules_produce_source_shapes() {
    let operand = aval(&[2, 3], DType::Float32, true);
    let outs = split_abstract_eval(
        &[&operand],
        &params(vec![("sizes", ints_param(&[1, 1])), ("axis", int_param(0))]),
    )
    .unwrap();
    assert_eq!(outs.len(), 2);
    assert_eq!(outs[0].comparison().unwrap().shape, dims(&[1, 3]));
    assert_eq!(outs[1].comparison().unwrap().shape, dims(&[1, 3]));
    assert!(outs[1].comparison().unwrap().weak_type);

    let negative = split_abstract_eval(
        &[&operand],
        &params(vec![
            ("sizes", ints_param(&[-1, 3])),
            ("axis", int_param(0)),
        ]),
    )
    .unwrap_err();
    assert_eq!(
        negative.message(),
        "Sizes passed to split must be nonnegative, got [-1, 3]"
    );

    let sum_mismatch = split_abstract_eval(
        &[&operand],
        &params(vec![("sizes", ints_param(&[2, 2])), ("axis", int_param(1))]),
    )
    .unwrap_err();
    assert_eq!(
        sum_mismatch.message(),
        "Sum of sizes 4 must be equal to dimension 1 of the operand shape [2, 3]"
    );
    assert_eq!(split_p().name().unwrap(), "split");
}

#[test]
fn iota_rules_match_the_source() {
    let out = iota_abstract_eval(&params(vec![
        ("shape", ints_param(&[3])),
        ("dtype", Arc::new(DType::Int32) as CoreIrValue),
        ("dimension", int_param(0)),
    ]))
    .unwrap();
    let comparison = out.comparison().unwrap();
    assert_eq!(comparison.shape, dims(&[3]));
    assert_eq!(comparison.dtype, DType::Int32);

    let complex = iota_abstract_eval(&params(vec![
        ("shape", ints_param(&[2])),
        ("dtype", Arc::new(DType::Complex64) as CoreIrValue),
        ("dimension", int_param(0)),
    ]))
    .unwrap();
    assert_eq!(complex.comparison().unwrap().dtype, DType::Complex64);

    let bad_dtype = iota_abstract_eval(&params(vec![
        ("shape", ints_param(&[3])),
        ("dtype", Arc::new(DType::Bool) as CoreIrValue),
        ("dimension", int_param(0)),
    ]))
    .unwrap_err();
    assert_eq!(
        bad_dtype.message(),
        "iota does not accept dtype bool. Accepted dtypes are subtypes of signedinteger, \
         unsignedinteger, floating, complexfloating."
    );

    let bad_dimension = iota_abstract_eval(&params(vec![
        ("shape", ints_param(&[3])),
        ("dtype", Arc::new(DType::Int32) as CoreIrValue),
        ("dimension", int_param(1)),
    ]))
    .unwrap_err();
    assert_eq!(
        bad_dimension.message(),
        "iota dimension must be between 0 and len(shape), got dimension=1 for shape=(3,)"
    );
    assert_eq!(iota_p().name().unwrap(), "iota");
}
