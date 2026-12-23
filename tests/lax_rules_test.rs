//! Tests for the lax primitive rule core (`src/_src/lax`).

use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::lax::lax::{
    BINARY_ANY, BINARY_NUM, AccuracyMode, DotAlgorithm, DotAlgorithmPreset, RandomAlgorithm,
    RaggedDotDimensionNumbers, RaggedDotMode, RoundingMethod, Tolerance, abs_p, add_p, and_p,
    binary_abstract_eval, eq_p, not_p, select_abstract_eval, select_p,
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
fn lax_contract_metadata_matches_source_validation() {
    assert_eq!(RoundingMethod::from_i32(1).unwrap(), RoundingMethod::ToNearestEven);
    assert!(RoundingMethod::from_i32(7).is_err());
    assert!(Tolerance::new(0.0, 0.0, 0).is_err());
    assert!(Tolerance::new(-1.0, 0.0, 1).is_err());
    assert_eq!(Tolerance::new(0.25, 0.0, 0).unwrap().atol, 0.25);
    assert_eq!(AccuracyMode::Highest as u8, 1);
    assert_eq!(RandomAlgorithm::from_i32(2).unwrap(), RandomAlgorithm::Philox);

    let algorithm = DotAlgorithm::new(
        DType::Float16,
        DType::Float16,
        DType::Float32,
        1,
        1,
        1,
        false,
    )
    .unwrap();
    assert_eq!(algorithm.accumulation_type, DType::Float32);
    assert!(DotAlgorithm::new(DType::Float16, DType::Float16, DType::Float32, 0, 1, 1, false).is_err());
    assert_eq!(
        DotAlgorithmPreset::parse("bf16_bf16_f32_x3").unwrap(),
        DotAlgorithmPreset::Bf16Bf16F32X3
    );
    assert!(DotAlgorithmPreset::parse("unknown").is_err());

    let ragged = RaggedDotDimensionNumbers::new(
        ((vec![1], vec![1]), (vec![], vec![])),
        vec![0],
        vec![0],
    );
    assert_eq!(ragged.mode(3).unwrap(), (RaggedDotMode::RaggedNoncontracting, 0));
}

#[test]
fn select_rules_match_the_source() {
    let scalar_pred = aval(&[], DType::Bool, false);
    let on_true = aval(&[2], DType::Float32, true);
    let on_false = aval(&[2], DType::Float32, false);
    let out = select_abstract_eval(&[&scalar_pred, &on_true, &on_false]).unwrap();
    let comparison = out.comparison().unwrap();
    assert_eq!(comparison.shape, dims(&[2]));
    assert_eq!(comparison.dtype, DType::Float32);
    // Weakness is decided by the cases only.
    assert!(!comparison.weak_type);
    let both_weak = select_abstract_eval(&[
        &scalar_pred,
        &aval(&[2], DType::Float32, true),
        &aval(&[2], DType::Float32, true),
    ])
    .unwrap();
    assert!(both_weak.comparison().unwrap().weak_type);

    let shape_mismatch = select_abstract_eval(&[
        &scalar_pred,
        &aval(&[2], DType::Float32, false),
        &aval(&[3], DType::Float32, false),
    ])
    .unwrap_err();
    assert_eq!(
        shape_mismatch.message(),
        "select cases must have the same shapes, got [(2,), (3,)]."
    );

    let pred_mismatch = select_abstract_eval(&[
        &aval(&[3], DType::Bool, false),
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
    ])
    .unwrap_err();
    assert_eq!(
        pred_mismatch.message(),
        "select `which` must be scalar or have the same shape as cases, got `which` shape (3,) \
         but case shape (2,)."
    );

    // Integer predicates are accepted; float predicates are not.
    let integer_pred = select_abstract_eval(&[
        &aval(&[2], DType::Int32, false),
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
    ])
    .unwrap();
    assert_eq!(integer_pred.comparison().unwrap().dtype, DType::Float32);

    let non_bool = select_abstract_eval(&[
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
    ])
    .unwrap_err();
    assert_eq!(
        non_bool.message(),
        "select `which` must be boolean or integer type, got float32."
    );

    let bool_too_many = select_abstract_eval(&[
        &scalar_pred,
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Float32, false),
    ])
    .unwrap_err();
    assert_eq!(
        bool_too_many.message(),
        "select with boolean `which` cannot have > 2 cases."
    );

    let mixed_cases = select_abstract_eval(&[
        &scalar_pred,
        &aval(&[2], DType::Float32, false),
        &aval(&[2], DType::Int32, false),
    ])
    .unwrap_err();
    assert!(
        mixed_cases
            .message()
            .starts_with("lax.select requires arguments to have the same dtypes")
    );
}

#[test]
fn unary_dtype_classes_and_result_kinds_match_the_source() {
    use jax::_src::lax::lax::{conj_p, floor_p, is_finite_p, population_count_p, real_p};

    let ints = aval(&[2], DType::Int32, false);
    let floats = aval(&[2], DType::Float32, false);
    let complex = aval(&[2], DType::Complex64, false);

    let floor_ints = jax::_src::lax::lax::naryop_abstract_eval(
        "floor",
        &[jax::_src::lax::lax::NUM],
        jax::_src::lax::lax::ResultKind::Input,
        &[&ints],
    );
    assert!(floor_ints.is_ok());
    assert_eq!(floor_p().name().unwrap(), "floor");

    let finite = jax::_src::lax::lax::naryop_abstract_eval(
        "is_finite",
        &[jax::_src::lax::lax::NUM],
        jax::_src::lax::lax::ResultKind::Bool,
        &[&floats],
    )
    .unwrap();
    assert_eq!(finite.comparison().unwrap().dtype, DType::Bool);
    assert_eq!(is_finite_p().name().unwrap(), "is_finite");

    let conj_int = jax::_src::lax::lax::naryop_abstract_eval(
        "conj",
        &[jax::_src::lax::lax::NUM],
        jax::_src::lax::lax::ResultKind::ComplexDtype,
        &[&ints],
    )
    .unwrap();
    assert_eq!(conj_int.comparison().unwrap().dtype, DType::Complex64);
    let conj_complex = jax::_src::lax::lax::naryop_abstract_eval(
        "conj",
        &[jax::_src::lax::lax::NUM],
        jax::_src::lax::lax::ResultKind::ComplexDtype,
        &[&complex],
    )
    .unwrap();
    assert_eq!(conj_complex.comparison().unwrap().dtype, DType::Complex64);
    assert_eq!(conj_p().name().unwrap(), "conj");

    let real_complex = jax::_src::lax::lax::naryop_abstract_eval(
        "real",
        &[jax::_src::lax::lax::COMPLEX],
        jax::_src::lax::lax::ResultKind::ComplexBase,
        &[&complex],
    )
    .unwrap();
    assert_eq!(real_complex.comparison().unwrap().dtype, DType::Float32);
    let real_float = jax::_src::lax::lax::naryop_abstract_eval(
        "real",
        &[jax::_src::lax::lax::COMPLEX],
        jax::_src::lax::lax::ResultKind::ComplexBase,
        &[&floats],
    )
    .unwrap_err();
    assert!(
        real_float
            .message()
            .contains("real does not accept dtype float32")
    );
    assert_eq!(real_p().name().unwrap(), "real");

    let popcount = jax::_src::lax::lax::naryop_abstract_eval(
        "population_count",
        &[jax::_src::lax::lax::INT],
        jax::_src::lax::lax::ResultKind::Input,
        &[&ints],
    )
    .unwrap();
    assert_eq!(popcount.comparison().unwrap().dtype, DType::Int32);
    let popcount_float = jax::_src::lax::lax::naryop_abstract_eval(
        "population_count",
        &[jax::_src::lax::lax::INT],
        jax::_src::lax::lax::ResultKind::Input,
        &[&floats],
    )
    .unwrap_err();
    assert!(
        popcount_float
            .message()
            .contains("population_count does not accept dtype float32")
    );
    assert_eq!(population_count_p().name().unwrap(), "population_count");
}

#[test]
fn pow_and_shifts_follow_source_rules() {
    use jax::_src::lax::lax::{pow_dtype_rule, pow_p, shift_left_p};

    let floats = aval(&[2], DType::Float32, false);
    let doubles = aval(&[2], DType::Float64, false);
    let ints = aval(&[2], DType::Int32, false);

    assert_eq!(pow_dtype_rule(&[&floats, &ints]).unwrap(), DType::Float32);
    assert_eq!(pow_dtype_rule(&[&floats, &floats]).unwrap(), DType::Float32);
    let mixed = pow_dtype_rule(&[&floats, &doubles]).unwrap_err();
    assert_eq!(
        mixed.message(),
        "the first argument to pow must have an inexact dtype (float or complex), and the second \
         argument must have an inexact or integer dtype, and two inexact dtypes must match, but \
         got float32 and float64 respectively."
    );
    // Equal dtypes are accepted even for integers (source `x.dtype == y.dtype`).
    assert_eq!(pow_dtype_rule(&[&ints, &ints]).unwrap(), DType::Int32);
    let integer_mixed = pow_dtype_rule(&[&ints, &doubles]).unwrap_err();
    assert!(
        integer_mixed
            .message()
            .starts_with("the first argument to pow must have an inexact dtype")
    );
    assert_eq!(pow_p().name().unwrap(), "pow");

    let shifted = jax::_src::lax::lax::naryop_abstract_eval(
        "shift_left",
        &[jax::_src::lax::lax::INT, jax::_src::lax::lax::INT],
        jax::_src::lax::lax::ResultKind::Input,
        &[&ints, &ints],
    )
    .unwrap();
    assert_eq!(shifted.comparison().unwrap().dtype, DType::Int32);
    assert_eq!(shift_left_p().name().unwrap(), "shift_left");
}

#[test]
fn primitive_bindings_carry_source_names() {
    assert_eq!(add_p().name().unwrap(), "add");
    assert_eq!(eq_p().name().unwrap(), "eq");
    assert_eq!(and_p().name().unwrap(), "and");
    assert_eq!(not_p().name().unwrap(), "not");
    assert_eq!(abs_p().name().unwrap(), "abs");
    assert_eq!(select_p().name().unwrap(), "select_n");
}
