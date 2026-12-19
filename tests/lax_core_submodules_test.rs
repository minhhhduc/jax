use jax::_src::lax::{ann, other, slicing, special};

#[test]
fn lax_core_submodules_compute_expected_results() {
    assert!((special::igamma(1.0, 1.0) + special::igammac(1.0, 1.0) - 1.0).abs() < 1e-12);
    assert!((special::betainc(1.0, 1.0, 0.35) - 0.35).abs() < 1e-12);

    assert_eq!(slicing::clamp_dynamic_slice_start(-5, 10, 3).unwrap(), 0);
    assert_eq!(slicing::clamp_dynamic_slice_start(99, 10, 3).unwrap(), 7);
    assert!(slicing::clamp_dynamic_slice_start(0, 2, 5).is_err());
    assert_eq!(
        slicing::slice_output_shape(&[10, 6], &[1, 0], &[8, 6], Some(&[2, 3])).unwrap(),
        vec![4, 2]
    );

    assert_eq!(
        other::pad_output_shape(&[3, 4], &[(1, 2, 1), (0, 1, 0)]).unwrap(),
        vec![8, 5]
    );
    assert!(other::pad_output_shape(&[3], &[(-5, 0, 0)]).is_err());

    let (vals, idxs) = ann::top_k(&[1.0, 5.0, 3.0, 5.0, 2.0], 3).unwrap();
    assert_eq!(vals, vec![5.0, 5.0, 3.0]);
    assert_eq!(idxs, vec![1, 3, 2]);
    assert!(ann::top_k(&[1.0], 2).is_err());
}
