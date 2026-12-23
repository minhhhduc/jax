//! Tests for deepened `lax::ann`, `experimental::jet`, and `experimental::ode`.

use jax::_src::lax::ann::{approx_max_k, approx_min_k};
use jax::experimental::jet::{jet_sin_cos, jet_sub};
use jax::experimental::ode::odeint_rk4_substeps;

#[test]
fn ann_approx_max_and_min_k() {
    let x = [4.0, 1.0, 7.0, 2.0, 5.0];
    let (maxv, maxi) = approx_max_k(&x, 2).unwrap();
    assert_eq!(maxv, vec![7.0, 5.0]);
    assert_eq!(maxi, vec![2, 4]);

    let (minv, mini) = approx_min_k(&x, 2).unwrap();
    assert_eq!(minv, vec![1.0, 2.0]);
    assert_eq!(mini, vec![1, 3]);
}

#[test]
fn jet_sub_and_sin_cos_match_derivatives() {
    let (d, ds) = jet_sub((5.0, &[3.0, 1.0]), (2.0, &[1.0, 4.0]));
    assert!((d - 3.0).abs() < 1e-12);
    assert_eq!(ds, vec![2.0, -3.0]);

    // At x = 0 with dx = 1, higher derivatives 0: sin -> [1, 0, -1], cos -> [0, -1, 0]
    let ((s0, ss), (c0, cs)) = jet_sin_cos((0.0, &[1.0, 0.0, 0.0]));
    assert!(s0.abs() < 1e-12);
    assert!((c0 - 1.0).abs() < 1e-12);
    assert!((ss[0] - 1.0).abs() < 1e-12);
    assert!(ss[1].abs() < 1e-12);
    assert!((ss[2] + 1.0).abs() < 1e-12);
    assert!(cs[0].abs() < 1e-12);
    assert!((cs[1] + 1.0).abs() < 1e-12);
    assert!(cs[2].abs() < 1e-12);
}

#[test]
fn odeint_rk4_substeps_solves_exponential_growth() {
    let sol = odeint_rk4_substeps(|y, _| vec![y[0]], &[1.0], &[0.0, 1.0], 20);
    assert!((sol[1][0] - 1.0_f64.exp()).abs() < 1e-6);
}
