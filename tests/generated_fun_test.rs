//! Port of `jax/tests/generated_fun_test.py`.

use jax::_src::numpy::polynomial::polyval_slice;

#[test]
fn generated_polynomial_eval_matches_horner() {
    // 2x^2 + 3x + 1 at x = 4 -> 32 + 12 + 1 = 45
    let y = polyval_slice(&[2.0, 3.0, 1.0], &[4.0]);
    assert!((y[0] - 45.0).abs() < 1e-12);
}
