//! Port of `jax/tests/lax_scipy_spectral_dac_test.py`.

use jax::scipy::linalg::frobenius_norm;

#[test]
fn spectral_frobenius_norm_matches_pythagorean() {
    assert!((frobenius_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
}
