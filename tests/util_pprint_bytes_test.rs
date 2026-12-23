use std::cell::Cell;

use num_bigint::BigInt;

use jax::_src::util::{PprintBytesErrorClass, pprint_bytes};

#[test]
fn integer_prefixes_and_rounding_follow_logarithmic_source_order() {
    assert_eq!(pprint_bytes(false).unwrap(), "0.00B");
    assert_eq!(pprint_bytes(true).unwrap(), "1.00B");
    assert_eq!(pprint_bytes(0_i64).unwrap(), "0.00B");
    assert_eq!(pprint_bytes(-1_i64).unwrap(), "0.00B");
    assert_eq!(pprint_bytes(999_i64).unwrap(), "999.00B");
    assert_eq!(pprint_bytes(1_000_i64).unwrap(), "1.00KB");
    assert_eq!(pprint_bytes(1_500_i64).unwrap(), "1.50KB");
    assert_eq!(pprint_bytes(1_000_000_i64).unwrap(), "1.00MB");
    assert_eq!(pprint_bytes(1_000_000_000_i64).unwrap(), "1.00GB");
    assert_eq!(pprint_bytes(1_000_000_000_000_i64).unwrap(), "1.00TB");
    assert_eq!(
        pprint_bytes(1_000_000_000_000_000_i64).unwrap(),
        "1000.00TB"
    );
}

#[test]
fn float_negative_exponents_use_python_tuple_indexing() {
    assert_eq!(pprint_bytes(0.5_f64).unwrap(), "500.00TB");
    assert_eq!(pprint_bytes(0.0005_f64).unwrap(), "500.00GB");
    assert_eq!(pprint_bytes(1e-12_f64).unwrap(), "1.00KB");
    let error = pprint_bytes(1e-18_f64).expect_err("tuple index must underflow");
    assert_eq!(error.class(), PprintBytesErrorClass::IndexError);
    assert_eq!(error.message(), "tuple index out of range");
}

#[test]
fn float_scaling_precedes_prefix_lookup_and_reports_zero_division() {
    let error = pprint_bytes(f64::from_bits(1)).expect_err("scaling denominator underflows");
    assert_eq!(error.class(), PprintBytesErrorClass::ZeroDivisionError);
    assert_eq!(error.message(), "float division by zero");

    let error = pprint_bytes(1e-18_f64).expect_err("prefix tuple index must still underflow");
    assert_eq!(error.class(), PprintBytesErrorClass::IndexError);
    assert_eq!(error.message(), "tuple index out of range");
}

#[test]
fn float_special_values_and_signed_zero_preserve_source_errors() {
    assert_eq!(pprint_bytes(-0.0_f64).unwrap(), "0.00B");
    let nan = pprint_bytes(f64::NAN).expect_err("NaN floor conversion");
    assert_eq!(nan.class(), PprintBytesErrorClass::ValueError);
    assert_eq!(nan.message(), "cannot convert float NaN to integer");
    let infinity = pprint_bytes(f64::INFINITY).expect_err("infinity floor conversion");
    assert_eq!(infinity.class(), PprintBytesErrorClass::OverflowError);
    assert_eq!(
        infinity.message(),
        "cannot convert float infinity to integer"
    );
}

#[test]
fn huge_integer_log_is_finite_but_true_division_reports_overflow() {
    let huge = BigInt::from(1_u8) << 4000;
    let error = pprint_bytes(huge).expect_err("integer true division overflow");
    assert_eq!(error.class(), PprintBytesErrorClass::OverflowError);
    assert_eq!(
        error.message(),
        "integer division result too large for a float"
    );
}

#[test]
fn huge_integer_true_division_rounds_the_exact_rational_once() {
    let numerator =
        ((BigInt::from(1_u64) << 53) + 1_u8) * 1_000_000_000_000_u64 + 500_000_000_000_u64;
    assert_eq!(pprint_bytes(numerator).unwrap(), "9007199254740994.00TB");
}

#[test]
fn integer_true_division_keeps_the_finite_maximum_at_the_rounding_boundary() {
    let maximum: BigInt = (BigInt::from(1_u8) << 1024) - (BigInt::from(1_u8) << 971);
    let scale = BigInt::from(1_000_000_000_000_u64);
    assert!(pprint_bytes(maximum.clone() * &scale).is_ok());
    let overflow_threshold = (BigInt::from(1_u8) << 1024) - (BigInt::from(1_u8) << 970);
    assert_eq!(
        pprint_bytes(overflow_threshold * scale)
            .unwrap_err()
            .class(),
        PprintBytesErrorClass::OverflowError
    );
}

#[test]
fn function_and_macro_forms_evaluate_the_input_once() {
    let count = Cell::new(0_u8);
    let direct = pprint_bytes({
        count.set(count.get() + 1);
        1000_i64
    })
    .unwrap();
    assert_eq!(direct, "1.00KB");
    assert_eq!(count.get(), 1);

    let macro_count = Cell::new(0_u8);
    let forwarded = jax::macros::_src::util::pprint_bytes!({
        macro_count.set(macro_count.get() + 1);
        1000_i64
    })
    .unwrap();
    assert_eq!(forwarded, "1.00KB");
    assert_eq!(macro_count.get(), 1);

    assert_eq!(
        jax::macros::_src::util::pprint_bytes!(true).unwrap(),
        "1.00B"
    );
}
