//! Port of core cases from `jax/tests/polynomial_test.py`.
use jax::_src::numpy::polynomial::{chebval, hermval, lagval, legval, polyfit, polyval_slice};

#[test]
fn polynomial_fit_and_orthogonal_evaluators() {
    let xs = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    let ys: Vec<f64> = xs.iter().map(|&x| x * x - 2.0 * x + 3.0).collect();
    let coeffs = polyfit(&xs, &ys, 2).unwrap();
    for (a, b) in polyval_slice(&coeffs, &xs).iter().zip(ys.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
    assert!((chebval(0.5, &[1.0, 2.0, 3.0]) - 0.5).abs() < 1e-12);
    assert!((legval(0.5, &[0.0, 0.0, 1.0]) + 0.125).abs() < 1e-12);
    assert!((hermval(1.0, &[0.0, 0.0, 1.0]) - 2.0).abs() < 1e-12);
    assert!((lagval(2.0, &[0.0, 0.0, 1.0]) + 1.0).abs() < 1e-12);
}
