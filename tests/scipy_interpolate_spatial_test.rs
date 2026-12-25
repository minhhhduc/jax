use std::f64::consts::FRAC_1_SQRT_2;

use jax::scipy::interpolate::{interp_2d_bilinear, interp_linear};
use jax::scipy::spatial::transform::Rotation;

#[test]
fn scipy_interpolate_and_spatial_work() {
    let y = interp_linear(2.5, &[0.0, 2.0, 4.0], &[0.0, 10.0, 20.0]).unwrap();
    assert!((y - 12.5).abs() < 1e-12);
    assert_eq!(interp_linear(-1.0, &[0.0, 2.0], &[1.0, 3.0]).unwrap(), 1.0);
    assert_eq!(interp_linear(5.0, &[0.0, 2.0], &[1.0, 3.0]).unwrap(), 3.0);
    assert!(interp_linear(1.0, &[], &[]).is_err());

    // f(x, y) = 2x + 3y on [0, 1] x [0, 1]
    let z = interp_2d_bilinear(0.5, 0.25, &[0.0, 1.0], &[0.0, 1.0], &[0.0, 3.0, 2.0, 5.0]).unwrap();
    assert!((z - 1.75).abs() < 1e-12);

    let id = Rotation::identity();
    assert_eq!(id.apply([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);

    // 90 degrees about Z axis maps [1, 0, 0] -> [0, 1, 0]
    let rz90 = Rotation::from_quat([0.0, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2]).unwrap();
    let v = rz90.apply([1.0, 0.0, 0.0]);
    assert!(v[0].abs() < 1e-12);
    assert!((v[1] - 1.0).abs() < 1e-12);
    assert!(v[2].abs() < 1e-12);
    let zero_q = Rotation::from_quat([0.0, 0.0, 0.0, 0.0]).unwrap();
    assert!(zero_q.quat.iter().all(|v| v.is_nan()));

    let rz180 = rz90.mul(&Rotation::from_euler_z(std::f64::consts::FRAC_PI_2));
    let v2 = rz180.apply([1.0, 0.0, 0.0]);
    assert!((v2[0] + 1.0).abs() < 1e-12);
    let back = rz90.mul(&rz90.inv()).apply([1.0, 2.0, 3.0]);
    assert!((back[0] - 1.0).abs() < 1e-12);
    assert!((back[1] - 2.0).abs() < 1e-12);
    assert!((back[2] - 3.0).abs() < 1e-12);
}
