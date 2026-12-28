use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::numpy::linalg;

fn arr(shape: &[usize], data: Vec<f64>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host_of(value: &CoreIrValue) -> NdArrayValue {
    let any = &**value as &dyn Any;
    if let Some(host) = any.downcast_ref::<NdArrayValue>() {
        host.clone()
    } else if let Some(array) = any.downcast_ref::<jax::_src::array::Array>() {
        array.to_host().unwrap()
    } else {
        panic!("expected host or device array");
    }
}

fn data(value: &CoreIrValue) -> Vec<f64> {
    let host = host_of(value);
    match host.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        NdArrayStorage::F32(values) => values.iter().map(|&v| v as f64).collect(),
        other => panic!("expected float storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    host_of(value).shape().to_vec()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
}

#[test]
fn vector_and_matrix_norms() {
    let vector = arr(&[2], vec![3.0, -4.0]);
    close(
        data(&linalg::norm(&vector, None, None, false).unwrap())[0],
        5.0,
    );
    close(
        data(&linalg::norm(&vector, Some("1"), None, false).unwrap())[0],
        7.0,
    );
    close(
        data(&linalg::norm(&vector, Some("inf"), None, false).unwrap())[0],
        4.0,
    );
    close(
        data(&linalg::norm(&vector, Some("-inf"), None, false).unwrap())[0],
        3.0,
    );
    close(
        data(&linalg::norm(&vector, Some("0"), None, false).unwrap())[0],
        2.0,
    );

    // Matrix norms over the last two axes: 1 = max column sum, inf = max row sum.
    let matrix = arr(&[2, 3], vec![1.0, -2.0, 3.0, 4.0, 5.0, -6.0]);
    close(
        data(&linalg::norm(&matrix, None, Some(&[0, 1]), false).unwrap())[0],
        91f64.sqrt(),
    );
    close(
        data(&linalg::norm(&matrix, Some("1"), Some(&[0, 1]), false).unwrap())[0],
        9.0,
    );
    close(
        data(&linalg::norm(&matrix, Some("inf"), Some(&[0, 1]), false).unwrap())[0],
        15.0,
    );

    // Batched matrix norms with keepdims.
    let batch = arr(&[2, 2, 2], vec![3.0, 0.0, 0.0, 4.0, 1.0, 1.0, 1.0, 1.0]);
    let norms = linalg::norm(&batch, None, Some(&[1, 2]), false).unwrap();
    assert_eq!(shape_of(&norms), vec![2]);
    assert_eq!(data(&norms), vec![5.0, 2.0]);
    let kept = linalg::norm(&batch, None, Some(&[1, 2]), true).unwrap();
    assert_eq!(shape_of(&kept), vec![2, 1, 1]);

    // Vector norms along one axis of a matrix.
    let columns = linalg::norm(&matrix, None, Some(&[0]), false).unwrap();
    assert_eq!(shape_of(&columns), vec![3]);
    close(data(&columns)[0], 17f64.sqrt());

    // Matrix ord=2 (spectral norm) is implemented via SVD in JAX 0.12.1.
    let spec = data(&linalg::norm(&matrix, Some("2"), Some(&[0, 1]), false).unwrap())[0];
    assert!(spec > 0.0);
}

#[test]
fn det_inv_solve_and_matrix_power() {
    let a = arr(&[2, 2], vec![4.0, 1.0, 1.0, 3.0]);
    close(data(&linalg::det(&a).unwrap())[0], 11.0);
    close(data(&linalg::inv(&a).unwrap())[0], 3.0 / 11.0);

    let b = arr(&[2, 1], vec![9.0, 8.0]);
    let x = data(&linalg::solve(&a, &b).unwrap());
    close(x[0], 19.0 / 11.0);
    close(x[1], 23.0 / 11.0);

    // a^3 = a @ a @ a.
    let cubed = data(&linalg::matrix_power(&a, 3).unwrap());
    let expected = [
        17.0 * 4.0 + 7.0 * 1.0,
        17.0 * 1.0 + 7.0 * 3.0,
        7.0 * 4.0 + 10.0 * 1.0,
        7.0 * 1.0 + 10.0 * 3.0,
    ];
    for (actual, expected) in cubed.iter().zip(expected.iter()) {
        close(*actual, *expected);
    }

    // a^0 is the identity, a^-1 inverts.
    assert_eq!(
        data(&linalg::matrix_power(&a, 0).unwrap()),
        vec![1.0, 0.0, 0.0, 1.0]
    );
    let inverse = data(&linalg::matrix_power(&a, -1).unwrap());
    close(inverse[0], 3.0 / 11.0);
    close(inverse[3], 4.0 / 11.0);
}

#[test]
fn numpy_linalg_contract_axes_and_shapes_match_source() {
    use jax::_src::numpy::linalg::{canonicalize_linalg_axes, validate_square_matrix_shape};

    assert_eq!(canonicalize_linalg_axes(Some(&[-1, -2]), 3).unwrap(), vec![2, 1]);
    assert!(canonicalize_linalg_axes(Some(&[0, -3]), 3).is_err());
    assert!(canonicalize_linalg_axes(Some(&[1, -2]), 3).is_err());
    assert!(validate_square_matrix_shape(&[2, 3], "solve").is_err());
    validate_square_matrix_shape(&[4, 2, 2], "solve").unwrap();

    let rank_three = arr(&[2, 2, 2], vec![1.0; 8]);
    let flattened = linalg::norm(&rank_three, None, None, false).unwrap();
    assert_eq!(shape_of(&flattened), Vec::<usize>::new());
    close(data(&flattened)[0], 8.0_f64.sqrt());
}
