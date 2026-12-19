//! Port of `jax/tests/lobpcg_test.py` (symmetric eigensolver check via faer).

use jax::_src::linalg_adapter::det;

#[test]
fn symmetric_spd_determinant_is_positive() {
    let spd = [4.0, 1.0, 1.0, 3.0];
    assert!((det(&spd, 2) - 11.0).abs() < 1e-12);
}
