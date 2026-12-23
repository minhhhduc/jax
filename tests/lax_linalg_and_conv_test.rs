use num_bigint::BigInt;

use jax::_src::lax::{convolution, linalg, parallel, windowed_reductions};

#[test]
fn lax_conv_window_and_parallel_helpers() {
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

    assert!(parallel::validate_reduce_axis_index_groups(None).is_ok());
    assert!(
        parallel::validate_reduce_axis_index_groups(Some(&[vec![0, 1], vec![2, 3]])).is_ok()
    );
    assert!(parallel::validate_reduce_axis_index_groups(Some(&[vec![0, 0]])).is_err());
    assert!(parallel::validate_reduce_axis_index_groups(Some(&[vec![0, 2]])).is_err());
}

#[test]
fn lax_linalg_contracts_validate_shapes_and_pivots() {
    let matrix = vec![BigInt::from(2), BigInt::from(2)];
    assert_eq!(linalg::cholesky_shape_rule(&matrix).unwrap(), matrix);
    assert!(linalg::cholesky_shape_rule(&[BigInt::from(2), BigInt::from(3)]).is_err());

    let shapes = vec![
        vec![BigInt::from(4), BigInt::from(2), BigInt::from(2)],
        vec![BigInt::from(4), BigInt::from(2), BigInt::from(5)],
    ];
    let (batch, dims) =
        linalg::validate_linalg_shapes("triangular_solve", &shapes, &[2, 2], true).unwrap();
    assert_eq!(batch, vec![BigInt::from(4)]);
    assert_eq!(dims[0], vec![BigInt::from(2), BigInt::from(2)]);
    assert_eq!(
        linalg::triangular_solve_shape_rule(&dims[0], &dims[1], true).unwrap(),
        dims[1]
    );
    assert_eq!(
        linalg::lu_pivots_to_permutation(&[2, 0], 3).unwrap(),
        vec![1, 2, 0]
    );
    assert!(linalg::lu_pivots_to_permutation_shape(&[BigInt::from(4)], 3).is_err());
    assert!(
        linalg::tridiagonal_solve_shape_rule(
            &[BigInt::from(2)],
            &[BigInt::from(3)],
            &[BigInt::from(2)],
            &[BigInt::from(2), BigInt::from(4)]
        )
        .is_err()
    );
}
