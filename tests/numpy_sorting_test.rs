use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::numpy;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(HostArray::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &HostArray {
    (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray")
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        HostStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    match host(value).storage() {
        HostStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    }
}

#[test]
fn numpy_sort_and_argsort_match_reference_values() {
    let x = arr(&[6], vec![1.0, 3.0, 5.0, 4.0, 2.0, 1.0]);
    let sorted = numpy::sort(&x, Some(-1), true, false).unwrap();
    assert_eq!(f32_data(&sorted), vec![1.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    // Docstring example from jax/_src/numpy/sorting.py.
    let indices = numpy::argsort(&x, Some(-1), true, false).unwrap();
    assert_eq!(i32_data(&indices), vec![0, 5, 4, 1, 3, 2]);

    // Descending reverses the ascending order.
    let descending = numpy::sort(&x, Some(-1), true, true).unwrap();
    assert_eq!(f32_data(&descending), vec![5.0, 4.0, 3.0, 2.0, 1.0, 1.0]);
    let descending_indices = numpy::argsort(&x, Some(-1), true, true).unwrap();
    assert_eq!(i32_data(&descending_indices), vec![2, 3, 1, 4, 0, 5]);

    // axis=None flattens before sorting.
    let grid = arr(&[2, 3], vec![4.0, 1.0, 6.0, 3.0, 5.0, 2.0]);
    let flattened = numpy::sort(&grid, None, true, false).unwrap();
    assert_eq!(host(&flattened).shape(), &[6]);
    assert_eq!(f32_data(&flattened), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // axis=0 sorts each column; axis=1 sorts each row.
    let column_sorted = numpy::sort(&grid, Some(0), true, false).unwrap();
    assert_eq!(f32_data(&column_sorted), vec![3.0, 1.0, 2.0, 4.0, 5.0, 6.0]);
    let row_sorted = numpy::sort(&grid, Some(1), true, false).unwrap();
    assert_eq!(f32_data(&row_sorted), vec![1.0, 4.0, 6.0, 2.0, 3.0, 5.0]);

    // Out-of-range axis is rejected.
    assert!(numpy::sort(&grid, Some(4), true, false).is_err());
}
