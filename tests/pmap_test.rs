//! Port of core cases from `jax/tests/pmap_test.py`.
use jax::_src::pmap::PmapOptions;
use jax::_src::pjit::PjitOptions;

#[test]
fn pmap_default_axes() {
    let opts = PmapOptions::default();
    assert_eq!(opts.in_axes, Some(0));
    assert_eq!(opts.out_axes, Some(0));
}

#[test]
fn pjit_pmap_frontend_contracts_validate_donation_and_axis_size() {
    let pjit = PjitOptions {
        donate_argnums: vec![1, 1],
        ..Default::default()
    };
    assert_eq!(pjit.donation_mask(2).unwrap(), [false, true]);
    assert!(pjit.donation_mask(1).is_err());
    assert_eq!(
        pjit.donation_mask_after_static(3, &[0]).unwrap(),
        [true, false]
    );
    assert!(pjit.donation_mask_after_static(2, &[1]).is_err());

    let pmap = PmapOptions {
        static_broadcasted_argnums: vec![0],
        donate_argnums: vec![1],
        ..Default::default()
    };
    assert!(pmap.validate(2).is_ok());
    assert!(pmap.validate(1).is_err());
    assert_eq!(pmap.donation_mask(2).unwrap(), [true]);
    assert!(PmapOptions {
        static_broadcasted_argnums: vec![0],
        donate_argnums: vec![0],
        ..Default::default()
    }
    .validate(1)
    .is_err());
    assert_eq!(pmap.mapped_axis_size(4, None).unwrap(), 4);
    assert_eq!(pmap.mapped_axis_size(4, Some(8)).unwrap(), 8);
    assert!(pmap.mapped_axis_size(4, Some(0)).is_err());
    assert_eq!(pmap.global_axis_size(4, 1, None).unwrap(), 4);
    assert_eq!(pmap.global_axis_size(4, 2, None).unwrap(), 8);
    assert_eq!(pmap.global_axis_size(4, 2, Some(16)).unwrap(), 16);
    assert!(pmap.global_axis_size(4, 1, Some(8)).is_err());
    assert!(pmap.global_axis_size(usize::MAX, 2, None).is_err());
}

#[test]
fn pmap_axis_contracts_validate_broadcast_specs_against_ranks() {
    let pmap = PmapOptions {
        in_axes: Some(1),
        out_axes: Some(0),
        ..Default::default()
    };
    assert!(pmap.validate_axes(&[2, 3], &[1, 2]).is_ok());
    assert!(pmap.validate_axes(&[1, 3], &[1, 2]).is_err());
    assert!(pmap.validate_axes(&[2], &[0]).is_err());
    assert!(
        PmapOptions {
            in_axes: None,
            out_axes: None,
            ..Default::default()
        }
        .validate_axes(&[0], &[0])
        .is_ok()
    );
}
