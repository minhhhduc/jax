//! `jax.scipy.special` wrappers over the translated reference kernels.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::scipy::gamma;
use jax::scipy::special;

fn arr(values: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(values)) as CoreIrValue
}

fn scalar(value: f32) -> CoreIrValue {
    arr(vec![value])
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn f64_data(value: &CoreIrValue) -> Vec<f64> {
    match host(value).storage() {
        NdArrayStorage::F64(values) => values.clone(),
        other => panic!("expected f64 storage, got {other:?}"),
    }
}

fn close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected} (tolerance {tolerance})"
    );
}

#[test]
fn gamma_family_matches_known_values() {
    close(
        f32_data(&special::gammaln(&scalar(5.0)).unwrap())[0],
        24.0_f32.ln(),
        1e-6,
    );
    close(
        f32_data(&special::gamma(&scalar(5.0)).unwrap())[0],
        24.0,
        1e-4,
    );
    close(
        f32_data(&special::digamma(&scalar(1.0)).unwrap())[0],
        -std::f32::consts::EULER_GAMMA,
        1e-6,
    );
    close(
        f32_data(&special::betaln(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        0.0,
        1e-6,
    );
    close(
        f32_data(&special::beta(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        1.0,
        1e-6,
    );
    close(
        f32_data(&special::betainc(&scalar(1.0), &scalar(1.0), &scalar(0.25)).unwrap())[0],
        0.25,
        1e-6,
    );
}

#[test]
fn gamma_real_preserves_reflection_sign_and_inexact_promotion() {
    let input = Arc::new(NdArrayValue::from_vec_f64(vec![0.5, -0.5, -1.0])) as CoreIrValue;
    let output = gamma::gamma_real(&input).unwrap();
    let values = f64_data(&output);
    assert!((values[0] - std::f64::consts::PI.sqrt()).abs() < 1e-12);
    assert!((values[1] + 2.0 * std::f64::consts::PI.sqrt()).abs() < 1e-12);
    assert!(values[2].is_nan());
}

#[test]
fn betaln_contract_promotes_and_broadcasts_real_inputs() {
    let lhs = Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0])) as CoreIrValue;
    let rhs = scalar(1.0);
    let output = special::betaln(&lhs, &rhs).unwrap();
    let values = f32_data(&output);
    close(values[0], 0.0, 1e-6);
    close(values[1], -2.0_f32.ln(), 1e-6);
}

#[test]
fn error_functions_and_inverse_round_trip() {
    close(f32_data(&special::erf(&scalar(0.0)).unwrap())[0], 0.0, 1e-7);
    close(
        f32_data(&special::erf(&scalar(1.0)).unwrap())[0],
        0.842_700_8,
        1e-6,
    );
    close(
        f32_data(&special::erfc(&scalar(1.0)).unwrap())[0],
        0.157_299_17,
        1e-6,
    );
    let inverse = special::erfinv(&scalar(0.5)).unwrap();
    close(f32_data(&inverse)[0], 0.476_936_3, 1e-6);
    // erfc(x) + erf(x) == 1.
    let sum = f32_data(&special::erf(&scalar(0.3)).unwrap())[0]
        + f32_data(&special::erfc(&scalar(0.3)).unwrap())[0];
    close(sum, 1.0, 1e-6);
}

#[test]
fn incomplete_gamma_and_bessel_values() {
    close(
        f32_data(&special::gammainc(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        1.0 - (-1.0_f32).exp(),
        1e-6,
    );
    close(
        f32_data(&special::gammaincc(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        (-1.0_f32).exp(),
        1e-6,
    );
    close(
        f32_data(&special::bessel_i0e(&scalar(0.0)).unwrap())[0],
        1.0,
        1e-7,
    );
    // bessel_i1e(0) == 0.
    close(
        f32_data(&special::bessel_i1e(&scalar(0.0)).unwrap())[0],
        0.0,
        1e-7,
    );
}

#[test]
fn xlogy_factorial_comb_and_entr_match_source() {
    close(
        f32_data(&special::xlogy(&scalar(0.0), &scalar(0.0)).unwrap())[0],
        0.0,
        0.0,
    );
    close(
        f32_data(&special::xlogy(&scalar(1.0), &scalar(std::f32::consts::E)).unwrap())[0],
        1.0,
        1e-6,
    );
    assert!(f32_data(&special::xlogy(&scalar(0.0), &scalar(f32::NAN)).unwrap())[0].is_nan());
    close(
        f32_data(&special::xlog1py(&scalar(0.0), &scalar(-1.0)).unwrap())[0],
        0.0,
        0.0,
    );

    close(
        f32_data(&special::factorial(&scalar(5.0), false).unwrap())[0],
        120.0,
        1e-4,
    );
    close(
        f32_data(&special::factorial(&scalar(0.0), false).unwrap())[0],
        1.0,
        1e-6,
    );
    close(
        f32_data(&special::factorial(&scalar(-1.0), false).unwrap())[0],
        0.0,
        0.0,
    );
    match special::factorial(&scalar(3.0), true) {
        Ok(_) => panic!("exact factorial must be rejected"),
        Err(err) => assert_eq!(
            err.source_class(),
            Some(jax::_src::core::SourceErrorClass::NotImplementedError)
        ),
    }

    close(
        f32_data(&special::comb(&scalar(5.0), &scalar(2.0), false).unwrap())[0],
        10.0,
        1e-4,
    );
    close(
        f32_data(&special::comb(&scalar(5.0), &scalar(6.0), false).unwrap())[0],
        0.0,
        0.0,
    );
    close(
        f32_data(&special::comb(&scalar(3.0), &scalar(2.0), true).unwrap())[0],
        6.0,
        1e-4,
    );

    close(f32_data(&special::entr(&scalar(0.0)).unwrap())[0], 0.0, 0.0);
    close(
        f32_data(&special::entr(&scalar(1.0)).unwrap())[0],
        0.0,
        1e-7,
    );
    close(
        f32_data(&special::entr(&scalar(0.5)).unwrap())[0],
        0.346_573_6,
        1e-6,
    );
    assert_eq!(
        f32_data(&special::entr(&scalar(-1.0)).unwrap())[0],
        f32::NEG_INFINITY
    );
}
