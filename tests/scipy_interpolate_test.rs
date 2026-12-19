//! Port of core cases from `jax/tests/scipy_interpolate_test.py`.
use jax::scipy::interpolate::{interp_2d_bilinear, interp_linear};

#[test]
fn scipy_interpolate_1d_and_2d() {
    assert!((interp_linear(1.5, &[0.0, 2.0], &[0.0, 4.0]).unwrap() - 3.0).abs() < 1e-12);
    let z = interp_2d_bilinear(0.5, 0.5, &[0.0, 1.0], &[0.0, 1.0], &[0.0, 2.0, 4.0, 6.0]).unwrap();
    assert!((z - 3.0).abs() < 1e-12);
}
