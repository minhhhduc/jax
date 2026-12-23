//! Port of core cases from `jax/tests/ode_test.py`.
use jax::experimental::ode::{odeint_rk2, odeint_rk4};

#[test]
fn odeint_rk2_and_rk4_exponential() {
    let ts: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();
    let s4 = odeint_rk4(|y, _| vec![y[0]], &[1.0], &ts);
    let s2 = odeint_rk2(|y, _| vec![y[0]], &[1.0], &ts);
    assert!((s4.last().unwrap()[0] - std::f64::consts::E).abs() < 1e-8);
    assert!((s2.last().unwrap()[0] - std::f64::consts::E).abs() < 1e-4);
}
