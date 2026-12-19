use std::f64::consts::FRAC_1_SQRT_2;

use jax::scipy::interpolate::interp_linear;
use jax::scipy::spatial::transform::Rotation;

#[test]
fn scipy_interpolate_and_spatial_work() {
    let y = interp_linear(2.5, &[0.0, 2.0, 4.0], &[0.0, 10.0, 20.0]).unwrap();
    assert!((y - 12.5).abs() < 1e-12);
    assert_eq!(interp_linear(-1.0, &[0.0, 2.0], &[1.0, 3.0]).unwrap(), 1.0);
    assert_eq!(interp_linear(5.0, &[0.0, 2.0], &[1.0, 3.0]).unwrap(), 3.0);
    assert!(interp_linear(1.0, &[], &[]).is_err());

    let id = Rotation::identity();
    assert_eq!(id.apply([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);

    // 90 degrees about Z axis maps [1, 0, 0] -> [0, 1, 0]
    let rz90 = Rotation::from_quat([0.0, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2]).unwrap();
    let v = rz90.apply([1.0, 0.0, 0.0]);
    assert!(v[0].abs() < 1e-12);
    assert!((v[1] - 1.0).abs() < 1e-12);
    assert!(v[2].abs() < 1e-12);
    assert!(Rotation::from_quat([0.0, 0.0, 0.0, 0.0]).is_err());
}
