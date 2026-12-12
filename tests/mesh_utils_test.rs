use std::cell::Cell;

use jax::_src::core::SourceErrorClass;
use jax::_src::mesh_utils::_get_prime_factors;
use num_bigint::BigInt;

#[test]
fn one_has_no_prime_factors() {
    assert!(
        _get_prime_factors(BigInt::from(1_u8))
            .expect("one is positive")
            .is_empty()
    );
}

#[test]
fn small_primes_are_returned_as_themselves() {
    assert_eq!(
        _get_prime_factors(BigInt::from(2_u8)).unwrap(),
        vec![BigInt::from(2_u8)]
    );
    assert_eq!(
        _get_prime_factors(BigInt::from(97_u8)).unwrap(),
        vec![BigInt::from(97_u8)]
    );
}

#[test]
fn composite_factors_are_sorted_and_retain_multiplicity() {
    assert_eq!(
        _get_prime_factors(BigInt::from(750_u32)).unwrap(),
        vec![
            BigInt::from(2_u8),
            BigInt::from(3_u8),
            BigInt::from(5_u8),
            BigInt::from(5_u8),
            BigInt::from(5_u8),
        ]
    );
}

#[test]
fn zero_negative_and_huge_negative_values_raise_blank_assertion_error() {
    for value in [
        BigInt::from(0_u8),
        BigInt::from(-1_i8),
        -(BigInt::from(1_u8) << 300_usize),
    ] {
        let error = _get_prime_factors(value).unwrap_err();
        assert_eq!(error.class, SourceErrorClass::AssertionError);
        assert!(error.message.is_empty());
    }
}

#[test]
fn large_power_of_two_does_not_narrow_and_retains_all_factors() {
    let exponent = 300_usize;
    let value = BigInt::from(1_u8) << exponent;
    let factors = _get_prime_factors(value).unwrap();
    assert_eq!(factors.len(), exponent);
    assert!(factors.iter().all(|factor| factor == &BigInt::from(2_u8)));
}

#[test]
fn function_and_macro_forms_share_core_and_evaluate_input_once() {
    let calls = Cell::new(0_u8);
    let value = || {
        calls.set(calls.get() + 1);
        BigInt::from(2_2_5_u16)
    };
    let direct = _get_prime_factors(value()).unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(
        direct,
        vec![
            BigInt::from(3_u8),
            BigInt::from(3_u8),
            BigInt::from(5_u8),
            BigInt::from(5_u8),
        ]
    );

    calls.set(0);
    let macro_result = jax::macros::_src::mesh_utils::_get_prime_factors!(value()).unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(macro_result, direct);
}
