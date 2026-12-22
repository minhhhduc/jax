use jax::scipy::spatial::transform::{Rotation, Slerp};

#[test]
fn rotation_constructors_conversions_and_validation_match_source_contract() {
    let rotation = Rotation::from_euler("z", &[90.0], true).unwrap();
    let vector = rotation.apply([1.0, 0.0, 0.0]);
    assert!(vector[0].abs() < 1e-12);
    assert!((vector[1] - 1.0).abs() < 1e-12);
    assert_eq!(rotation.as_quat(true, false)[3].is_sign_negative(), false);
    assert!((rotation.magnitude() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!(rotation.as_euler("zz", false).is_err());
    assert!(Rotation::from_euler("xx", &[1.0, 2.0], false).is_err());

    let matrix = rotation.as_matrix();
    let round_trip = Rotation::from_matrix(matrix);
    let rotvec = round_trip.as_rotvec();
    assert!((rotvec[2] - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
}

#[test]
fn rotation_batch_mean_and_slerp_validate_and_interpolate() {
    let first = Rotation::identity();
    let second = Rotation::from_euler_z(std::f64::consts::PI);
    let batch = Rotation::concatenate(&[first, second]);
    assert_eq!(batch.len(), 2);
    assert!(batch.mean(Some(&[1.0])).is_err());

    let slerp = Slerp::init(&[0.0, 1.0], &batch).unwrap();
    let interpolated = slerp.interpolate(&[0.5]).unwrap();
    let halfway = interpolated.get(0).unwrap().magnitude();
    assert!((halfway - std::f64::consts::FRAC_PI_2).abs() < 1e-10);
    assert!(Slerp::init(&[0.0], &Rotation::concatenate(&[first])).is_err());
}
