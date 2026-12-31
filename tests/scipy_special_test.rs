//! Numerical checks for `jax.scipy.special` on device arrays.

use jax::_src::core::CoreIrValue;
use jax::_src::numpy::lax_numpy::asarray;
use jax::_src::scipy::gamma;
use jax::scipy::special;

fn arr(values: Vec<f32>) -> CoreIrValue {
    asarray(ndarray::Array1::from_vec(values).into_dyn()).unwrap()
}

fn scalar(value: f32) -> CoreIrValue {
    arr(vec![value])
}

fn read<T: jax::_src::array::PjrtElement>(value: &CoreIrValue) -> Vec<T> {
    jax::Array::from_core(value.clone())
        .unwrap()
        .to_host::<T>()
        .unwrap()
        .into_iter()
        .collect()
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
        read::<f32>(&special::gammaln(&scalar(5.0)).unwrap())[0],
        24.0_f32.ln(),
        1e-6,
    );
    close(
        read::<f32>(&special::gamma(&scalar(5.0)).unwrap())[0],
        24.0,
        1e-4,
    );
    close(
        read::<f32>(&special::digamma(&scalar(1.0)).unwrap())[0],
        -std::f32::consts::EULER_GAMMA,
        1e-6,
    );
    close(
        read::<f32>(&special::betaln(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        0.0,
        1e-6,
    );
    close(
        read::<f32>(&special::beta(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        1.0,
        1e-6,
    );
    close(
        read::<f32>(&special::betainc(&scalar(1.0), &scalar(1.0), &scalar(0.25)).unwrap())[0],
        0.25,
        1e-6,
    );
}

#[test]
fn gamma_real_preserves_reflection_sign_and_inexact_promotion() {
    let input = asarray(ndarray::array![0.5_f64, -0.5, -1.0].into_dyn()).unwrap();
    let output = gamma::gamma_real(&input).unwrap();
    let values = read::<f64>(&output);
    assert!((values[0] - std::f64::consts::PI.sqrt()).abs() < 1e-12);
    assert!((values[1] + 2.0 * std::f64::consts::PI.sqrt()).abs() < 1e-12);
    assert!(values[2].is_nan());
}

#[test]
fn betaln_contract_promotes_and_broadcasts_real_inputs() {
    let lhs = arr(vec![1.0, 2.0]);
    let rhs = scalar(1.0);
    let output = special::betaln(&lhs, &rhs).unwrap();
    let values = read::<f32>(&output);
    close(values[0], 0.0, 1e-6);
    close(values[1], -2.0_f32.ln(), 1e-6);
}

#[test]
fn error_functions_and_inverse_round_trip() {
    close(
        read::<f32>(&special::erf(&scalar(0.0)).unwrap())[0],
        0.0,
        1e-7,
    );
    close(
        read::<f32>(&special::erf(&scalar(1.0)).unwrap())[0],
        0.842_700_8,
        1e-6,
    );
    close(
        read::<f32>(&special::erfc(&scalar(1.0)).unwrap())[0],
        0.157_299_17,
        1e-6,
    );
    let inverse = special::erfinv(&scalar(0.5)).unwrap();
    close(read::<f32>(&inverse)[0], 0.476_936_3, 1e-6);
    // erfc(x) + erf(x) == 1.
    let sum = read::<f32>(&special::erf(&scalar(0.3)).unwrap())[0]
        + read::<f32>(&special::erfc(&scalar(0.3)).unwrap())[0];
    close(sum, 1.0, 1e-6);
}

#[test]
fn incomplete_gamma_and_bessel_values() {
    close(
        read::<f32>(&special::gammainc(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        1.0 - (-1.0_f32).exp(),
        1e-6,
    );
    close(
        read::<f32>(&special::gammaincc(&scalar(1.0), &scalar(1.0)).unwrap())[0],
        (-1.0_f32).exp(),
        1e-6,
    );
    close(
        read::<f32>(&special::bessel_i0e(&scalar(0.0)).unwrap())[0],
        1.0,
        1e-7,
    );
    // bessel_i1e(0) == 0.
    close(
        read::<f32>(&special::bessel_i1e(&scalar(0.0)).unwrap())[0],
        0.0,
        1e-7,
    );
}

#[test]
fn xlogy_factorial_comb_and_entr_match_source() {
    close(
        read::<f32>(&special::xlogy(&scalar(0.0), &scalar(0.0)).unwrap())[0],
        0.0,
        0.0,
    );
    close(
        read::<f32>(&special::xlogy(&scalar(1.0), &scalar(std::f32::consts::E)).unwrap())[0],
        1.0,
        1e-6,
    );
    assert!(read::<f32>(&special::xlogy(&scalar(0.0), &scalar(f32::NAN)).unwrap())[0].is_nan());
    close(
        read::<f32>(&special::xlog1py(&scalar(0.0), &scalar(-1.0)).unwrap())[0],
        0.0,
        0.0,
    );

    close(
        read::<f32>(&special::factorial(&scalar(5.0), false).unwrap())[0],
        120.0,
        1e-4,
    );
    close(
        read::<f32>(&special::factorial(&scalar(0.0), false).unwrap())[0],
        1.0,
        1e-6,
    );
    close(
        read::<f32>(&special::factorial(&scalar(-1.0), false).unwrap())[0],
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
        read::<f32>(&special::comb(&scalar(5.0), &scalar(2.0), false).unwrap())[0],
        10.0,
        1e-4,
    );
    close(
        read::<f32>(&special::comb(&scalar(5.0), &scalar(6.0), false).unwrap())[0],
        0.0,
        0.0,
    );
    close(
        read::<f32>(&special::comb(&scalar(3.0), &scalar(2.0), true).unwrap())[0],
        6.0,
        1e-4,
    );

    close(
        read::<f32>(&special::entr(&scalar(0.0)).unwrap())[0],
        0.0,
        0.0,
    );
    close(
        read::<f32>(&special::entr(&scalar(1.0)).unwrap())[0],
        0.0,
        1e-7,
    );
    close(
        read::<f32>(&special::entr(&scalar(0.5)).unwrap())[0],
        0.346_573_6,
        1e-6,
    );
    assert_eq!(
        read::<f32>(&special::entr(&scalar(-1.0)).unwrap())[0],
        f32::NEG_INFINITY
    );
}
