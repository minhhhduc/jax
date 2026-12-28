use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::sparse::linalg;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn cg_solves_a_positive_definite_system() {
    let a = arr(&[2, 2], vec![4.0, 1.0, 1.0, 3.0]);
    let b = arr(&[2], vec![1.0, 2.0]);
    let (x, info) = linalg::cg(&a, &b, 1e-7, 0.0, None).unwrap();
    assert!(info.is_none());
    let solution = data(&x);
    // Check the residual A x - b.
    let residual_0 = 4.0 * solution[0] + solution[1] - 1.0;
    let residual_1 = solution[0] + 3.0 * solution[1] - 2.0;
    assert!(residual_0.abs() < 1e-4, "residual {residual_0}");
    assert!(residual_1.abs() < 1e-4, "residual {residual_1}");
}

#[test]
fn cg_validates_shapes_and_honours_maxiter() {
    let a = arr(&[2, 2], vec![4.0, 1.0, 1.0, 3.0]);
    let wrong = arr(&[3], vec![1.0, 2.0, 3.0]);
    assert!(linalg::cg(&a, &wrong, 1e-5, 0.0, None).is_err());
    let non_square = arr(&[2, 3], vec![1.0; 6]);
    assert!(linalg::cg(&non_square, &arr(&[2], vec![1.0, 1.0]), 1e-5, 0.0, None).is_err());

    // With a single iteration the solution is only approximate.
    let b = arr(&[2], vec![1.0, 2.0]);
    let (partial, _) = linalg::cg(&a, &b, 1e-12, 0.0, Some(1)).unwrap();
    let full = data(&linalg::cg(&a, &b, 1e-12, 0.0, None).unwrap().0);
    assert_ne!(data(&partial), full);
}

#[test]
fn bicgstab_solves_a_nonsymmetric_system() {
    let a = arr(&[2, 2], vec![3.0, 2.0, 0.0, 1.0]);
    let b = arr(&[2], vec![7.0, 2.0]);
    let (x, info) = linalg::bicgstab(&a, &b, 1e-7, 0.0, None).unwrap();
    assert!(info.is_none());
    let solution = data(&x);
    // Exact solution is [1, 2].
    assert!((solution[0] - 1.0).abs() < 1e-4, "{solution:?}");
    assert!((solution[1] - 2.0).abs() < 1e-4, "{solution:?}");

    assert!(linalg::bicgstab(&a, &arr(&[3], vec![1.0, 2.0, 3.0]), 1e-5, 0.0, None).is_err());
}

#[test]
fn gmres_solves_a_nonsymmetric_system_and_validates_inputs() {
    let a = arr(&[3, 3], vec![3.0, 2.0, 0.0, 0.0, 4.0, -1.0, 1.0, 0.0, 2.0]);
    let b = arr(&[3], vec![7.0, 5.0, 7.0]);
    let (x, info) = linalg::gmres(&a, &b, 1e-7, 0.0, Some(3), None).unwrap();
    assert!(info.is_none());
    let solution = data(&x);
    // Exact solution is [1, 2, 3].
    assert!((solution[0] - 1.0).abs() < 1e-4, "{solution:?}");
    assert!((solution[1] - 2.0).abs() < 1e-4, "{solution:?}");
    assert!((solution[2] - 3.0).abs() < 1e-4, "{solution:?}");

    // Restarted GMRES (restart = 1) still solves or validates inputs properly.
    assert!(linalg::gmres(&a, &arr(&[2], vec![1.0, 2.0]), 1e-5, 0.0, None, None).is_err());
    assert!(linalg::gmres(&a, &b, 1e-5, 0.0, Some(0), None).is_err());
    let non_square = arr(&[2, 3], vec![1.0; 6]);
    assert!(linalg::gmres(&non_square, &arr(&[2], vec![1.0, 2.0]), 1e-5, 0.0, None, None).is_err());
}
