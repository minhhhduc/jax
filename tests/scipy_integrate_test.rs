use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::scipy::integrate;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|d| *d as isize).collect();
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
fn trapezoid_regular_and_irregular_grids() {
    let y = arr(&[7], vec![1.0, 2.0, 3.0, 2.0, 3.0, 2.0, 1.0]);
    assert_eq!(
        data(&integrate::trapezoid(&y, None, 1.0, -1).unwrap()),
        vec![13.0]
    );

    let x = arr(&[7], vec![0.0, 2.0, 5.0, 7.0, 10.0, 15.0, 20.0]);
    assert_eq!(
        data(&integrate::trapezoid(&y, Some(&x), 1.0, -1).unwrap()),
        vec![43.0]
    );

    let mat = arr(&[2, 3], vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]);
    assert_eq!(
        data(&integrate::trapezoid(&mat, None, 1.0, -1).unwrap()),
        vec![4.0, 8.0]
    );
    assert_eq!(
        data(&integrate::trapezoid(&mat, None, 2.0, 0).unwrap()),
        vec![3.0, 6.0, 9.0]
    );

    let full_rank_x = arr(&[2, 3], vec![0.0, 2.0, 5.0, 0.0, 1.0, 3.0]);
    assert_eq!(
        data(&integrate::trapezoid(&mat, Some(&full_rank_x), 1.0, -1).unwrap()),
        vec![10.5, 13.0]
    );

    assert!(integrate::trapezoid(&y, Some(&arr(&[2], vec![0.0, 1.0])), 1.0, -1).is_err());
}

#[test]
fn simpson_uniform_exact_for_quadratic() {
    // integral of x^2 from 0 to 4 is 64/3
    let y: Vec<f64> = (0..=4).map(|i| (i * i) as f64).collect();
    let got = integrate::simpson_uniform(&y, 1.0).unwrap();
    assert!((got - 64.0 / 3.0).abs() < 1e-12);
    assert!(integrate::simpson_uniform(&[], 1.0).is_err());
    assert_eq!(integrate::simpson_uniform(&[5.0], 1.0).unwrap(), 0.0);
    assert_eq!(integrate::simpson_uniform(&[2.0, 4.0], 0.5).unwrap(), 1.5);
}
