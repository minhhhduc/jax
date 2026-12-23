//! Port of core cases from `jax/tests/scipy_spatial_test.py`.
use jax::scipy::spatial::distance::{cosine, euclidean};
use jax::scipy::spatial::transform::Rotation;

#[test]
fn scipy_spatial_rotation_and_distances() {
    let r = Rotation::from_euler_z(std::f64::consts::FRAC_PI_2);
    let v = r.apply([1.0, 0.0, 0.0]);
    assert!(v[0].abs() < 1e-12 && (v[1] - 1.0).abs() < 1e-12);
    assert!((euclidean(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 5.0).abs() < 1e-12);
    assert!((cosine(&[1.0, 0.0], &[0.0, 1.0]).unwrap() - 1.0).abs() < 1e-12);
}
