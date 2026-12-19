use jax::_src::lax::{convolution, parallel, scaled_dot, windowed_reductions};

#[test]
fn lax_conv_window_parallel_and_attention_helpers() {
    assert_eq!(convolution::conv_output_length(5, 3, 1, 0, 0, 1, 1).unwrap(), 3);
    assert_eq!(convolution::conv_output_length(5, 3, 1, 1, 1, 1, 1).unwrap(), 5);
    assert_eq!(convolution::conv_output_length(3, 3, 1, 0, 0, 1, 2).unwrap(), 0);
    assert!(convolution::conv_output_length(5, 3, 0, 0, 0, 1, 1).is_err());

    assert_eq!(
        windowed_reductions::padtype_to_pads(&[5, 4], &[3, 2], &[1, 2], "SAME").unwrap(),
        vec![(1, 1), (0, 0)]
    );
    assert_eq!(
        windowed_reductions::padtype_to_pads(&[5], &[3], &[1], "VALID").unwrap(),
        vec![(0, 0)]
    );

    assert!(parallel::validate_axis_index_groups(4, &[vec![0, 1], vec![2, 3]]).is_ok());
    assert!(parallel::validate_axis_index_groups(4, &[vec![0, 0]]).is_err());
    assert!(parallel::validate_axis_index_groups(4, &[vec![0, 4]]).is_err());

    // Causal attention row 0 attends strictly to v[0].
    let out = scaled_dot::dot_product_attention_2d(
        &[1.0, 0.0, 0.0, 1.0],
        &[1.0, 0.0, 0.0, 1.0],
        &[10.0, 20.0, 30.0, 40.0],
        2,
        2,
        2,
        2,
        true,
    )
    .unwrap();
    assert!((out[0] - 10.0).abs() < 1e-12);
    assert!((out[1] - 20.0).abs() < 1e-12);
}
