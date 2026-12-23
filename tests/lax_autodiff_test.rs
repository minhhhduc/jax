//! Port of `jax/tests/lax_autodiff_test.py` (jet forward-mode Taylor ops).

use jax::experimental::jet::{jet_exp, jet_mul};

#[test]
fn jet_exp_and_mul_match_taylor_coefficients() {
    let (p, s) = jet_exp((0.0, &[1.0, 0.0]));
    assert!((p - 1.0).abs() < 1e-12);
    assert!((s[0] - 1.0).abs() < 1e-12);

    let (mp, ms) = jet_mul((2.0, &[3.0]), (4.0, &[5.0]));
    assert!((mp - 8.0).abs() < 1e-12);
    assert!((ms[0] - 22.0).abs() < 1e-12);
}
