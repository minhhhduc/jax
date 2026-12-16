//! Tests for the lax primitive rule core (`src/_src/lax`).

use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::lax::lax::{
    BINARY_ANY, BINARY_NUM, abs_p, add_p, and_p, binary_abstract_eval, comparison_result_dtype,
    eq_p, not_p, select_abstract_eval, select_p,
};
use jax::_src::lax::utils;

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn aval(shape: &[i64], dtype: DType, weak_type: bool) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, weak_type))
}

#[test]
fn broadcasting_rules_match_the_source() {
    let a = aval(&[2, 1], DType::Float32, false);
    let b = aval(&[1, 3], DType::Float32, false);
    let out = binary_abstract_eval("add", BINARY_NUM, false, &[&a, &b]).unwrap();
    let comparison = out.comparison().unwrap();
    assert_eq!(comparison.shape, dims(&[2, 3]));
    assert_eq!(comparison.dtype, DType::Float32);
    assert!(!comparison.weak_type);

    let rank_mismatch = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[&a, &aval(&[3], DType::Float32, false)],
    )
    .unwrap_err();
    assert_eq!(rank_mismatch.class(), SourceErrorClass::TypeError);
    assert_eq!(
        rank_mismatch.message(),
        "add: arrays must have the same number of dimensions, got {1, 2}"
    );

    let incompatible = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[
            &aval(&[2, 1], DType::Float32, false),
            &aval(&[3, 1], DType::Float32, false),
        ],
    )
    .unwrap_err();
    assert_eq!(
        incompatible.message(),
        "add got incompatible shapes for broadcasting: (2, 1), (3, 1)."
    );

    let no_shapes = utils::try_broadcast_shapes(&[], "add").unwrap_err();
    assert_eq!(no_shapes.message(), "add: At least one shape is required.");
}

#[test]
fn dtype_acceptance_matches_the_source() {
    let mismatch = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[
            &aval(&[2], DType::Float32, false),
            &aval(&[2], DType::Int32, false),
        ],
    )
    .unwrap_err();
    assert_eq!(
        mismatch.message(),
        "lax.add requires arguments to have the same dtypes, got float32, int32."
    );

    let float0 = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[
            &aval(&[2], DType::Float32, false),
            &aval(&[2], DType::Float0, false),
        ],
    )
    .unwrap_err();
    assert!(
        float0
            .message()
            .starts_with("Called add with a float0 at position 1.")
    );

    let boolean = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[
            &aval(&[2], DType::Bool, false),
            &aval(&[2], DType::Bool, false),
        ],
    )
    .unwrap_err();
    assert!(
        boolean
            .message()
            .contains("add does not accept dtype bool at position 0")
    );
    assert!(
        boolean
            .message()
            .contains("Accepted dtypes at position 0 are subtypes of SignedInteger")
    );

    // `eq` accepts any dtype but still requires matching case dtypes.
    let eq_mismatch = binary_abstract_eval(
        "eq",
        BINARY_ANY,
        true,
        &[
            &aval(&[2], DType::Float32, false),
            &aval(&[2], DType::Int32, false),
        ],
    )
    .unwrap_err();
    assert!(
        eq_mismatch
            .message()
            .starts_with("lax.eq requires arguments to have the same dtypes")
    );

    let eq_out = binary_abstract_eval(
        "eq",
        BINARY_ANY,
        true,
        &[
            &aval(&[2], DType::Int32, false),
            &aval(&[2], DType::Int32, false),
        ],
    )
    .unwrap();
    assert_eq!(eq_out.comparison().unwrap().dtype, DType::Bool);
    assert_eq!(comparison_result_dtype(), DType::Bool);
}

#[test]
fn weak_types_and_complex_abs_follow_the_source() {
    let weak_out = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[
            &aval(&[2], DType::Float32, true),
            &aval(&[2], DType::Float32, true),
        ],
    )
    .unwrap();
    assert!(weak_out.comparison().unwrap().weak_type);
    let strong_out = binary_abstract_eval(
        "add",
        BINARY_NUM,
        false,
        &[
            &aval(&[2], DType::Float32, true),
            &aval(&[2], DType::Float32, false),
        ],
    )
    .unwrap();
    assert!(!strong_out.comparison().unwrap().weak_type);

    for (dtype, expected) in [
        (DType::Complex64, DType::Float32),
        (DType::Complex128, DType::Float64),
        (DType::Float32, DType::Float32),
    ] {
        let input = aval(&[2], dtype, false);
        let out = jax::_src::lax::lax::abs_abstract_eval(&[&input]).unwrap();
        assert_eq!(out.comparison().unwrap().dtype, expected);
    }
}

#[test]
fn select_broadcasts_and_takes_the_case_dtype() {
    let pred = aval(&[2, 1], DType::Bool, false);
    let on_true = aval(&[1, 3], DType::Float32, false);
    let on_false = aval(&[1, 3], DType::Float32, false);
    let out = select_abstract_eval(&[&pred, &on_true, &on_false]).unwrap();
    let comparison = out.comparison().unwrap();
    assert_eq!(comparison.shape, dims(&[2, 3]));
    assert_eq!(comparison.dtype, DType::Float32);

    let non_bool = select_abstract_eval(&[
        &aval(&[2], DType::Int32, false),
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
    ])
    .unwrap_err();
    assert_eq!(
        non_bool.message(),
        "select does not accept dtype int32 at position 0."
    );

    let case_mismatch = select_abstract_eval(&[
        &aval(&[2], DType::Bool, false),
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Int32, false),
    ])
    .unwrap_err();
    assert!(
        case_mismatch
            .message()
            .starts_with("lax.select requires arguments to have the same dtypes")
    );
}

#[test]
fn primitive_bindings_carry_source_names() {
    assert_eq!(add_p().name().unwrap(), "add");
    assert_eq!(eq_p().name().unwrap(), "eq");
    assert_eq!(and_p().name().unwrap(), "and");
    assert_eq!(not_p().name().unwrap(), "not");
    assert_eq!(abs_p().name().unwrap(), "abs");
    assert_eq!(select_p().name().unwrap(), "select");
}
