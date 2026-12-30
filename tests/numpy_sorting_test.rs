use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::numpy;

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    match host(value).storage() {
        NdArrayStorage::I32(values) => values.clone(),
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

#[test]
fn lexsort_take_along_axis_and_searchsorted() {
    // lexsort: the last key is primary.
    let secondary: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![1, 1, 2]));
    let primary: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![2, 1, 1]));
    let order = numpy::lexsort(&[secondary, primary], -1, 16).unwrap();
    assert_eq!(i32_data(&order), vec![1, 2, 0]);

    // A single key behaves like argsort (docstring example).
    let key: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![4, 2, 3, 2, 5]));
    let order = numpy::lexsort(&[key], -1, 16).unwrap();
    assert_eq!(i32_data(&order), vec![1, 3, 2, 0, 4]);
    assert!(numpy::lexsort(&[], -1, 16).is_err());
    assert!(
        numpy::lexsort(
            &[
                Arc::new(NdArrayValue::from_vec_i32(vec![1, 2])) as CoreIrValue,
                Arc::new(NdArrayValue::from_vec_i32(vec![1, 2, 3])) as CoreIrValue,
            ],
            -1,
            16
        )
        .is_err()
    );

    // take_along_axis docstring example.
    let x = arr(&[2, 3], vec![5.0, 3.0, 4.0, 2.0, 7.0, 6.0]);
    let indices = numpy::argsort(&x, Some(1), true, false).unwrap();
    let picked = numpy::take_along_axis(&x, &indices, Some(1), true, "fill", None).unwrap();
    assert_eq!(f32_data(&picked), vec![3.0, 4.0, 5.0, 2.0, 6.0, 7.0]);

    // Negative indices wrap; out-of-bounds reads fill with NaN or clip.
    let vector = arr(&[3], vec![10.0, 20.0, 30.0]);
    let wrapped = numpy::take_along_axis(
        &vector,
        &(Arc::new(NdArrayValue::from_vec_i32(vec![-1, 0])) as CoreIrValue),
        Some(0),
        true,
        "fill",
        None,
    )
    .unwrap();
    assert_eq!(f32_data(&wrapped), vec![30.0, 10.0]);
    let out_of_bounds = Arc::new(NdArrayValue::from_vec_i32(vec![5])) as CoreIrValue;
    let filled =
        numpy::take_along_axis(&vector, &out_of_bounds, Some(0), true, "fill", None).unwrap();
    assert!(f32_data(&filled)[0].is_nan());
    let clipped =
        numpy::take_along_axis(&vector, &out_of_bounds, Some(0), true, "clip", None).unwrap();
    assert_eq!(f32_data(&clipped), vec![30.0]);

    // searchsorted left/right and an explicit sorter.
    let sorted: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![1, 3, 3, 5]));
    let queries: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![0, 3, 4, 6]));
    let left = numpy::searchsorted(&sorted, &queries, "left", None).unwrap();
    assert_eq!(i32_data(&left), vec![0, 1, 3, 4]);
    let right = numpy::searchsorted(&sorted, &queries, "right", None).unwrap();
    assert_eq!(i32_data(&right), vec![0, 3, 3, 4]);

    let unsorted: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![3, 1, 5]));
    let sorter: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![1, 0, 2]));
    let via_sorter = numpy::searchsorted(
        &unsorted,
        &(Arc::new(NdArrayValue::from_vec_i32(vec![4])) as CoreIrValue),
        "left",
        Some(&sorter),
    )
    .unwrap();
    assert_eq!(i32_data(&via_sorter), vec![2]);
}

#[test]
fn searchsorted_sorter_contract_rejects_invalid_indices() {
    let sorted: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![1, 3, 5]));
    let query: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![4]));

    let wrong_shape: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![0, 1]));
    assert!(numpy::searchsorted(&sorted, &query, "left", Some(&wrong_shape)).is_err());

    // Upstream `jax/_src/numpy/lax_numpy.py:9535` computes `a = a[sorter]`: negative indices wrap.
    let wrapped_sorter: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![-3, -2, -1]));
    let wrapped = numpy::searchsorted(&sorted, &query, "left", Some(&wrapped_sorter)).unwrap();
    assert_eq!(i32_data(&wrapped), vec![2]);

    let non_integer: CoreIrValue = Arc::new(NdArrayValue::from_vec_f32(vec![0.0, 1.0, 2.0]));
    assert!(numpy::searchsorted(&sorted, &query, "left", Some(&non_integer)).is_err());
}
