use num_bigint::BigInt;

use jax::_src::core::SourceErrorClass;
use jax::_src::core::{
    AbstractValue, python_bool_aval, python_complex_aval, python_float_aval, python_int_aval,
};

#[test]
fn python_scalars_use_weak_avals() {
    assert_eq!(python_bool_aval().str_short(true, false).unwrap(), "bool[]");
    assert!(!python_bool_aval().weak_type());

    let int = python_int_aval(&BigInt::from(3), false).unwrap();
    assert_eq!(int.str_short(true, false).unwrap(), "i32[]");
    assert!(int.weak_type());
    let int = python_int_aval(&BigInt::from(3), true).unwrap();
    assert_eq!(int.str_short(true, false).unwrap(), "i64[]");

    assert_eq!(
        python_float_aval(false).str_short(true, false).unwrap(),
        "f32[]"
    );
    assert_eq!(
        python_float_aval(true).str_short(true, false).unwrap(),
        "f64[]"
    );
    assert_eq!(
        python_complex_aval(false).str_short(true, false).unwrap(),
        "c64[]"
    );
    assert_eq!(
        python_complex_aval(true).str_short(true, false).unwrap(),
        "c128[]"
    );
}

#[test]
fn python_int_bounds_follow_the_source_messages() {
    let inside = BigInt::from(i32::MAX);
    assert!(python_int_aval(&inside, false).is_ok());

    let outside = BigInt::from(i32::MAX) + BigInt::from(1);
    let error = python_int_aval(&outside, false).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::OverflowError);
    assert_eq!(
        error.message(),
        format!("Python int {outside} too large to convert to int32")
    );
    assert!(python_int_aval(&outside, true).is_ok());

    let too_big = BigInt::from(i64::MAX) + BigInt::from(1);
    let error = python_int_aval(&too_big, true).unwrap_err();
    assert_eq!(
        error.message(),
        format!("Python int {too_big} too large to convert to int64")
    );

    let too_small = BigInt::from(i64::MIN) - BigInt::from(1);
    assert!(python_int_aval(&too_small, true).is_err());
}
